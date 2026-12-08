/**
 * IoV Misbehavior Detection & Blockchain Registry Dashboard Logic.
 * Interacts with FastAPI backend endpoints:
 * - GET  /api/status
 * - POST /api/predict
 * - POST /api/blockchain/verify
 * - POST /api/blockchain/tamper-test
 * - GET  /api/experiments
 */

document.addEventListener("DOMContentLoaded", () => {
  // ---------------------------------------------------------------------------
  // Verified CAN Traffic Presets from HCRL Benchmark Dataset
  // ---------------------------------------------------------------------------
  const PRESETS = {
    normal_1: {
      can_id: "0x0316",
      dlc: 8,
      bytes: ["05", "21", "68", "09", "21", "21", "00", "6f"],
      desc: "Standard engine speed telemetry broadcast.",
    },
    normal_2: {
      can_id: "0x018f",
      dlc: 8,
      bytes: ["fe", "5b", "00", "00", "00", "3c", "00", "00"],
      desc: "Wheel velocity sensor broadcast with standard zero-padded fields.",
    },
    rpm_attack: {
      can_id: "0x0316",
      dlc: 8,
      bytes: ["45", "29", "24", "ff", "29", "24", "00", "ff"],
      desc: "High-frequency RPM spoofing payload with altered telemetric flags.",
    },
    high_attack: {
      can_id: "0x00c5",
      dlc: 8,
      bytes: ["78", "77", "f6", "de", "4e", "48", "b5", "ee"],
      desc: "Arbitrary CAN intrusion frame from attack dataset partition.",
    },
    dos_attack: {
      can_id: "0x0000",
      dlc: 8,
      bytes: ["00", "00", "00", "00", "00", "00", "00", "00"],
      desc: "Dominant zero-arbitration flood intended to starve vehicular bus.",
    },
  };

  // ---------------------------------------------------------------------------
  // DOM Elements
  // ---------------------------------------------------------------------------
  const apiStatusEl = document.getElementById("val-api-status");
  const chainIdEl = document.getElementById("val-chain-id");
  const contractAddrBadge = document.getElementById("val-contract-addr");
  const bcContractAddressEl = document.getElementById("bc-contract-address");
  const bcModelHashEl = document.getElementById("bc-model-hash");

  const inputCanId = document.getElementById("input-can-id");
  const inputDlc = document.getElementById("input-dlc");
  const byteInputs = [
    document.getElementById("byte-0"),
    document.getElementById("byte-1"),
    document.getElementById("byte-2"),
    document.getElementById("byte-3"),
    document.getElementById("byte-4"),
    document.getElementById("byte-5"),
    document.getElementById("byte-6"),
    document.getElementById("byte-7"),
  ];

  const btnPredict = document.getElementById("btn-predict");
  const btnReset = document.getElementById("btn-reset-form");
  const errorMsgEl = document.getElementById("predict-error-msg");

  const resVerdict = document.getElementById("res-verdict");
  const resLatency = document.getElementById("res-latency");
  const valProbNormal = document.getElementById("val-prob-normal");
  const barProbNormal = document.getElementById("bar-prob-normal");
  const valProbAttack = document.getElementById("val-prob-attack");
  const barProbAttack = document.getElementById("bar-prob-attack");

  const btnVerifyBc = document.getElementById("btn-verify-blockchain");
  const btnTestTamper = document.getElementById("btn-test-tamper");
  const bcResultBox = document.getElementById("blockchain-result-box");
  const bcStatusTitle = document.getElementById("bc-status-title");
  const bcStatusText = document.getElementById("bc-status-text");
  const bcDetDiskHash = document.getElementById("bc-det-disk-hash");
  const bcDetChainHash = document.getElementById("bc-det-chain-hash");
  const bcDetSubmitter = document.getElementById("bc-det-submitter");
  const bcDetTimestamp = document.getElementById("bc-det-timestamp");

  // ---------------------------------------------------------------------------
  // Load and Apply Preset
  // ---------------------------------------------------------------------------
  function applyPreset(presetKey) {
    const data = PRESETS[presetKey];
    if (!data) return;

    inputCanId.value = data.can_id;
    inputDlc.value = data.dlc;
    for (let i = 0; i < 8; i++) {
      if (byteInputs[i]) {
        byteInputs[i].value = data.bytes[i] || "00";
      }
    }

    // Highlight active button
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === presetKey);
    });

    hideError();
  }

  // Bind Preset Buttons
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
    });
  });

  // Reset form
  btnReset.addEventListener("click", () => {
    applyPreset("normal_1");
  });

  function showError(msg) {
    errorMsgEl.innerText = msg;
    errorMsgEl.style.display = "block";
  }

  function hideError() {
    errorMsgEl.innerText = "";
    errorMsgEl.style.display = "none";
  }

  // ---------------------------------------------------------------------------
  // Fetch System Status
  // ---------------------------------------------------------------------------
  async function fetchStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      apiStatusEl.innerText = "ONLINE";
      apiStatusEl.style.color = "#34d399";

      if (data.blockchain) {
        chainIdEl.innerText = `Chain ${data.blockchain.chain_id || 1337}`;
        const cAddr = data.blockchain.contract_address || "NOT_DEPLOYED";
        contractAddrBadge.innerText = cAddr.length > 10 ? `${cAddr.slice(0, 6)}...${cAddr.slice(-4)}` : cAddr;
        contractAddrBadge.title = cAddr;

        bcContractAddressEl.innerText = cAddr;
      }

      if (data.model_sha256) {
        bcModelHashEl.innerText = data.model_sha256;
      }
    } catch (err) {
      apiStatusEl.innerText = "DISCONNECTED";
      apiStatusEl.style.color = "#f87171";
      console.warn("Status fetch failed:", err);
    }
  }

  // ---------------------------------------------------------------------------
  // Run Inference / Prediction
  // ---------------------------------------------------------------------------
  async function handlePredict() {
    hideError();

    const payload = {
      can_id: inputCanId.value.trim(),
      dlc: parseInt(inputDlc.value, 10) || 8,
      data_0: byteInputs[0].value.trim(),
      data_1: byteInputs[1].value.trim(),
      data_2: byteInputs[2].value.trim(),
      data_3: byteInputs[3].value.trim(),
      data_4: byteInputs[4].value.trim(),
      data_5: byteInputs[5].value.trim(),
      data_6: byteInputs[6].value.trim(),
      data_7: byteInputs[7].value.trim(),
    };

    btnPredict.disabled = true;
    btnPredict.innerText = "Processing...";

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errorData = await res.json();
        throw new Error(errorData.detail || `Inference error: HTTP ${res.status}`);
      }

      const result = await res.json();

      // Display verdict
      if (result.is_attack) {
        resVerdict.innerText = "MISBEHAVIOR / ATTACK DETECTED";
        resVerdict.className = "result-headline attack";
      } else {
        resVerdict.innerText = "NORMAL VEHICULAR TRAFFIC";
        resVerdict.className = "result-headline";
      }

      // Latency
      resLatency.innerText = `${result.latency_ms.toFixed(2)} ms`;

      // Probabilities
      const probNorm = (result.probabilities.normal * 100).toFixed(2);
      const probAtt = (result.probabilities.attack * 100).toFixed(2);

      valProbNormal.innerText = `${probNorm}%`;
      barProbNormal.style.width = `${probNorm}%`;

      valProbAttack.innerText = `${probAtt}%`;
      barProbAttack.style.width = `${probAtt}%`;

    } catch (err) {
      showError(err.message || "Failed to execute prediction.");
    } finally {
      btnPredict.disabled = false;
      btnPredict.innerHTML = `
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <polygon points="5 3 19 12 5 21 5 3"></polygon>
        </svg>
        Run Real-Time Prediction
      `;
    }
  }

  btnPredict.addEventListener("click", handlePredict);

  // ---------------------------------------------------------------------------
  // Verify Model On-Chain
  // ---------------------------------------------------------------------------
  async function handleVerifyBlockchain() {
    btnVerifyBc.disabled = true;
    btnVerifyBc.innerText = "Querying Smart Contract...";
    bcResultBox.style.display = "none";

    try {
      const res = await fetch("/api/blockchain/verify", { method: "POST" });
      const data = await res.json();

      bcResultBox.style.display = "block";

      if (res.ok && data.verified) {
        bcStatusTitle.innerText = "On-Chain Verification: [PASSED - AUTHENTIC]";
        bcStatusTitle.style.color = "#10b981";
        bcStatusText.innerText = `Physical model artifact matches on-chain cryptographic digest bit-for-bit on smart contract ${data.contract_address}.`;

        bcDetDiskHash.innerText = data.physical_file_sha256;
        bcDetChainHash.innerText = data.on_chain_sha256;
        bcDetSubmitter.innerText = data.submitter || "Unknown";
        bcDetTimestamp.innerText = data.block_timestamp ? new Date(data.block_timestamp * 1000).toLocaleString() : "Confirmed";
      } else {
        bcStatusTitle.innerText = "On-Chain Verification: [FAILED / UNREGISTERED]";
        bcStatusTitle.style.color = "#ef4444";
        bcStatusText.innerText = data.reason || "Hash mismatch or model not found on smart contract mapping.";
        bcDetDiskHash.innerText = data.physical_file_sha256 || "-";
        bcDetChainHash.innerText = data.on_chain_sha256 || "-";
      }
    } catch (err) {
      bcResultBox.style.display = "block";
      bcStatusTitle.innerText = "Verification Request Error";
      bcStatusTitle.style.color = "#ef4444";
      bcStatusText.innerText = err.message || "Could not complete blockchain verification.";
    } finally {
      btnVerifyBc.disabled = false;
      btnVerifyBc.innerHTML = `
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
          <polyline points="22 4 12 14.01 9 11.01"></polyline>
        </svg>
        Verify Model On-Chain
      `;
    }
  }

  btnVerifyBc.addEventListener("click", handleVerifyBlockchain);

  // ---------------------------------------------------------------------------
  // Adversarial Tampering Defense Demonstration
  // ---------------------------------------------------------------------------
  async function handleTestTampering() {
    btnTestTamper.disabled = true;
    btnTestTamper.innerText = "Simulating Tampering...";
    bcResultBox.style.display = "none";

    try {
      const res = await fetch("/api/blockchain/tamper-test", { method: "POST" });
      const data = await res.json();

      bcResultBox.style.display = "block";

      if (data.tamper_detected) {
        bcStatusTitle.innerText = "Tamper Defense: [TAMPER DETECTED & ACCESS DENIED]";
        bcStatusTitle.style.color = "#f59e0b";
        bcStatusText.innerText = data.verdict;

        bcDetDiskHash.innerText = data.tampered_sha256;
        bcDetChainHash.innerText = data.original_sha256;
        bcDetSubmitter.innerText = "Modified Copy Rejected";
        bcDetTimestamp.innerText = "Tampering Denied On-Chain";
      } else {
        bcStatusTitle.innerText = "Tamper Test Error";
        bcStatusTitle.style.color = "#ef4444";
        bcStatusText.innerText = "Tamper simulation did not trigger expected rejection.";
      }
    } catch (err) {
      bcResultBox.style.display = "block";
      bcStatusTitle.innerText = "Tamper Test Request Error";
      bcStatusTitle.style.color = "#ef4444";
      bcStatusText.innerText = err.message || "Could not execute tampering simulation.";
    } finally {
      btnTestTamper.disabled = false;
      btnTestTamper.innerHTML = `
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
          <line x1="12" y1="9" x2="12" y2="13"></line>
          <line x1="12" y1="17" x2="12.01" y2="17"></line>
        </svg>
        Test Tampering Defense
      `;
    }
  }

  btnTestTamper.addEventListener("click", handleTestTampering);

  // Initialize status on load and poll every 10 seconds
  fetchStatus();
  setInterval(fetchStatus, 10000);
});

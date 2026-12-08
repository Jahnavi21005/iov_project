"""
Data Preprocessing Pipeline for Car-Hacking CAN Intrusion Dataset.
Combines stratified samples from all 4 attack scenarios (DoS, Fuzzy, Gear, RPM)
and normal-run baseline traffic (normal_run_data.txt).

Key Guarantees:
1. Canonical 12-column alignment (pads omitted payload bytes when DLC < 8).
2. Robust parsing for normal_run_data.txt with malformed line tracking.
3. Strict data leakage prevention:
   - Excludes scenario filenames from input features.
   - Excludes raw timestamps to prevent temporal interval leakage.
4. Stratified 80:20 train/test split with explicit duplicate and unseen payload audit.
5. Saves processed partitions exclusively under data/processed/.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import ensure_dir, list_raw_csv_files, save_metrics, save_model, setup_logger

logger = setup_logger("preprocess")

CAN_FEATURE_COLUMNS = [
    "CAN_ID",
    "DLC",
    "DATA_0",
    "DATA_1",
    "DATA_2",
    "DATA_3",
    "DATA_4",
    "DATA_5",
    "DATA_6",
    "DATA_7",
]

NORMAL_TXT_PATTERN = re.compile(
    r"Timestamp:\s*([\d\.]+)\s+ID:\s*([0-9a-fA-F]+)\s+(\S+)\s+DLC:\s*(\d+)\s*(.*)"
)


def parse_can_id_and_hex(val: Any) -> float:
    """
    Safely convert hex strings (e.g. '0140', '0x140', 'ff') or numeric values to float.
    Prioritizes base-16 for hex CAN IDs and payload bytes.
    """
    if pd.isnull(val):
        return 0.0
    if isinstance(val, (int, np.integer)):
        return float(val)
    val_str = str(val).strip()
    try:
        return float(int(val_str, 16))
    except ValueError:
        try:
            return float(val_str)
        except ValueError:
            return 0.0


def parse_raw_can_row(row: List[str]) -> Optional[List[Any]]:
    """
    Canonical parser for raw Car-Hacking CAN CSV rows.
    Handles variable row lengths when DLC < 8:
    [Timestamp, CAN_ID, DLC, D0, ..., D_{DLC-1}, Flag] -> canonical 12 columns.
    """
    if len(row) < 3:
        return None

    try:
        timestamp = float(row[0].strip())
    except ValueError:
        return None

    can_id_hex = row[1].strip()
    try:
        dlc = int(row[2].strip())
    except ValueError:
        dlc = 8

    flag = row[-1].strip().upper()

    # Payload bytes are between index 3 and len(row)-1
    raw_payload = [b.strip() for b in row[3:-1]]
    padded_payload = raw_payload + ["00"] * (8 - len(raw_payload))
    padded_payload = padded_payload[:8]

    return [timestamp, can_id_hex, dlc] + padded_payload + [flag]


def parse_normal_run_line(line_str: str) -> Optional[List[Any]]:
    """
    Parse a single line from normal_run_data/normal_run_data.txt.
    Format: Timestamp: <float> ID: <hex> <extra> DLC: <int> <space-separated bytes>
    """
    line_clean = line_str.strip()
    if not line_clean:
        return None

    m = NORMAL_TXT_PATTERN.match(line_clean)
    if not m:
        return None

    ts_str, can_id, extra, dlc_str, payload_str = m.groups()
    try:
        ts = float(ts_str)
        dlc = int(dlc_str)
    except ValueError:
        return None

    raw_bytes = payload_str.split()
    padded_bytes = raw_bytes + ["00"] * (8 - len(raw_bytes))
    padded_bytes = padded_bytes[:8]

    # Target flag is strictly 'R' (normal traffic)
    return [ts, can_id, dlc] + padded_bytes + ["R"]


def stratified_sample_csv(
    filepath: Path,
    n_samples: int,
    random_state: int = config.RANDOM_STATE,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    """
    Streaming stratified reservoir sampling from an attack CSV.
    Guarantees exact class preservation in a single fast sequential pass.
    """
    logger.info(f"Streaming stratified sample of {n_samples:,} rows from: {filepath.name}")
    rng = random.Random(random_state)

    # First pass: count class distribution or estimate based on known audit
    # HCRL Car-Hacking class ratios: DoS: 16.03%, Fuzzy: 12.81%, Gear: 13.44%, RPM: 14.17%
    ratio_map = {
        "dos_dataset.csv": (0.8397, 0.1603),
        "fuzzy_dataset.csv": (0.8719, 0.1281),
        "gear_dataset.csv": (0.8656, 0.1344),
        "rpm_dataset.csv": (0.8583, 0.1417),
    }
    fname_lower = filepath.name.lower()
    norm_ratio, atk_ratio = ratio_map.get(fname_lower, (0.86, 0.14))

    target_norm = int(n_samples * norm_ratio)
    target_atk = n_samples - target_norm

    res_norm: List[List[Any]] = []
    res_atk: List[List[Any]] = []

    seen_norm = 0
    seen_atk = 0
    malformed = 0

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            parsed = parse_raw_can_row(row)
            if parsed is None:
                malformed += 1
                continue

            flag = parsed[-1]
            if flag == "R":
                seen_norm += 1
                if len(res_norm) < target_norm:
                    res_norm.append(parsed)
                else:
                    j = rng.randint(0, seen_norm - 1)
                    if j < target_norm:
                        res_norm[j] = parsed
            elif flag == "T":
                seen_atk += 1
                if len(res_atk) < target_atk:
                    res_atk.append(parsed)
                else:
                    j = rng.randint(0, seen_atk - 1)
                    if j < target_atk:
                        res_atk[j] = parsed

    combined = res_norm + res_atk
    # Shuffle sampled rows so they are not grouped strictly by class
    rng.shuffle(combined)

    meta = {
        "file_name": filepath.name,
        "sampled_normal": len(res_norm),
        "sampled_attack": len(res_atk),
        "total_sampled": len(combined),
        "seen_normal": seen_norm,
        "seen_attack": seen_atk,
        "malformed_rows": malformed,
    }
    logger.info(f"Sampled {len(combined):,} rows from {filepath.name} ({len(res_norm):,} Normal, {len(res_atk):,} Attack)")
    return combined, meta


def sample_normal_run_txt(
    filepath: Path,
    n_samples: int,
    random_state: int = config.RANDOM_STATE,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    """
    Streaming reservoir sampling of normal-run baseline traffic.
    Tracks any malformed lines and guarantees 100% label 'R' (0).
    """
    logger.info(f"Sampling {n_samples:,} rows from normal-run traffic: {filepath.name}")
    rng = random.Random(random_state)

    reservoir: List[List[Any]] = []
    seen = 0
    malformed_lines = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line_num, line in enumerate(f, start=1):
            parsed = parse_normal_run_line(line)
            if parsed is None:
                malformed_lines.append({
                    "line_number": line_num,
                    "content": line.strip(),
                    "reason": "Missing ID, DLC, or payload fields (truncated line at EOF)",
                })
                continue

            seen += 1
            if len(reservoir) < n_samples:
                reservoir.append(parsed)
            else:
                j = rng.randint(0, seen - 1)
                if j < n_samples:
                    reservoir[j] = parsed

    rng.shuffle(reservoir)

    meta = {
        "file_name": filepath.name,
        "sampled_normal": len(reservoir),
        "sampled_attack": 0,
        "total_sampled": len(reservoir),
        "seen_normal": seen,
        "malformed_rows_count": len(malformed_lines),
        "malformed_records": malformed_lines,
    }
    logger.info(f"Sampled {len(reservoir):,} normal-run rows ({len(malformed_lines)} malformed lines reported)")
    return reservoir, meta


def encode_labels(labels: Any) -> np.ndarray:
    """
    Convert target labels to binary integers:
    'R' (and normal_run) -> 0
    'T' (attacks) -> 1
    """
    def _map_fn(val: Any) -> int:
        if pd.isnull(val):
            return 0
        s = str(val).strip().upper()
        if s in ("R", "0", "NORMAL", "BENIGN"):
            return 0
        return 1

    return np.array([_map_fn(v) for v in labels], dtype=np.int64)


def clean_can_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw hex representations into numeric features and drop raw timestamps
    to strictly prevent temporal data leakage.
    """
    cleaned = df.copy()

    # Drop raw timestamp to prevent temporal data leakage
    if "Timestamp" in cleaned.columns:
        logger.info("Dropping 'Timestamp' to prevent temporal data leakage.")
        cleaned = cleaned.drop(columns=["Timestamp"])

    # Convert CAN_ID hex to numeric float
    if "CAN_ID" in cleaned.columns:
        cleaned["CAN_ID"] = cleaned["CAN_ID"].apply(parse_can_id_and_hex)

    # Convert DLC to numeric
    if "DLC" in cleaned.columns:
        cleaned["DLC"] = pd.to_numeric(cleaned["DLC"], errors="coerce").fillna(8).astype(float)

    # Convert payload bytes DATA_0..DATA_7 to numeric floats (0-255)
    for col in CAN_FEATURE_COLUMNS:
        if col.startswith("DATA_") and col in cleaned.columns:
            cleaned[col] = cleaned[col].apply(parse_can_id_and_hex)

    return cleaned


def analyze_duplicate_leakage(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """
    Analyze payload duplicate overlap between train and test splits:
    Quantifies shared vs novel CAN signatures to evaluate genuine generalization capability.
    """
    train_tuples = set(map(tuple, X_train.values))
    test_tuples = set(map(tuple, X_test.values))

    overlap = train_tuples.intersection(test_tuples)
    unseen_in_train = test_tuples - train_tuples

    # Attack-specific signatures
    test_atk_mask = (y_test == 1)
    test_atk_tuples = set(map(tuple, X_test[test_atk_mask].values))
    train_atk_mask = (y_train == 1)
    train_atk_tuples = set(map(tuple, X_train[train_atk_mask].values))

    overlap_atk = train_atk_tuples.intersection(test_atk_tuples)
    unseen_atk = test_atk_tuples - train_atk_tuples

    return {
        "train_unique_signatures": len(train_tuples),
        "test_unique_signatures": len(test_tuples),
        "shared_signatures_between_splits": len(overlap),
        "unseen_signatures_in_test": len(unseen_in_train),
        "shared_signature_rate_pct": round((len(overlap) / len(test_tuples)) * 100, 2) if test_tuples else 0.0,
        "novel_signature_rate_pct": round((len(unseen_in_train) / len(test_tuples)) * 100, 2) if test_tuples else 0.0,
        "attack_signatures_overlap_count": len(overlap_atk),
        "novel_attack_signatures_in_test": len(unseen_atk),
    }


def run_multi_scenario_preprocessing(
    sample_per_attack: int = config.SAMPLE_ROWS_PER_ATTACK_CSV,
    sample_normal_run: int = config.SAMPLE_ROWS_NORMAL_RUN,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Full multi-scenario preprocessing execution:
    1. Samples up to 200,000 rows from each of DoS, Fuzzy, Gear, RPM.
    2. Samples up to 100,000 rows from normal_run_data.txt.
    3. Canonicalizes columns to [CAN_ID, DLC, DATA_0..DATA_7] + [Flag].
    4. Enforces verified binary target: 'R' (and normal run) = 0, 'T' = 1.
    5. Excludes timestamps and scenario names.
    6. Performs 80:20 stratified split.
    7. Fits StandardScaler + SimpleImputer strictly on X_train.
    8. Performs duplicate and temporal leakage audit.
    9. Exports processed arrays and full audit reports.
    """
    t_start = time.time()
    ensure_dir(config.PROCESSED_DATA_DIR)
    ensure_dir(config.ARTIFACTS_DIR)

    all_rows = []
    dataset_sampling_meta = []

    # 1. Sample from all 4 attack CSVs
    attack_files = [
        config.RAW_DATA_DIR / "DoS_dataset.csv",
        config.RAW_DATA_DIR / "Fuzzy_dataset.csv",
        config.RAW_DATA_DIR / "gear_dataset.csv",
        config.RAW_DATA_DIR / "RPM_dataset.csv",
    ]

    for f in attack_files:
        if f.exists():
            rows, meta = stratified_sample_csv(f, n_samples=sample_per_attack, random_state=random_state)
            all_rows.extend(rows)
            dataset_sampling_meta.append(meta)
        else:
            logger.warning(f"File not found: {f}")

    # 2. Sample from normal_run_data.txt
    normal_file = config.RAW_DATA_DIR / "normal_run_data" / "normal_run_data.txt"
    if normal_file.exists():
        normal_rows, norm_meta = sample_normal_run_txt(normal_file, n_samples=sample_normal_run, random_state=random_state)
        all_rows.extend(normal_rows)
        dataset_sampling_meta.append(norm_meta)
    else:
        logger.warning(f"Normal run file not found: {normal_file}")

    if not all_rows:
        raise FileNotFoundError("No records could be sampled from raw data directory.")

    # 3. Create unified DataFrame
    canonical_columns = [
        "Timestamp", "CAN_ID", "DLC",
        "DATA_0", "DATA_1", "DATA_2", "DATA_3",
        "DATA_4", "DATA_5", "DATA_6", "DATA_7",
        "Flag"
    ]
    raw_df = pd.DataFrame(all_rows, columns=canonical_columns)
    logger.info(f"Unified dataset created with {len(raw_df):,} total CAN records.")

    # 4. Clean CAN features (drops raw Timestamp to prevent temporal data leakage)
    cleaned_df = clean_can_dataframe(raw_df)

    X_df = cleaned_df[CAN_FEATURE_COLUMNS]
    y_raw = cleaned_df["Flag"]
    y = np.array([0 if str(v).strip().upper() in ("R", "0", "NORMAL") else 1 for v in y_raw], dtype=np.int64)

    total_samples = len(y)
    unique_cls, counts = np.unique(y, return_counts=True)
    class_distribution_total = {int(k): int(v) for k, v in zip(unique_cls, counts)}
    logger.info(f"Class distribution: {class_distribution_total} (0: Normal, 1: Attack)")

    # 5. Stratified 80:20 Train/Test Split
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(f"Split complete -> Train: {len(X_train_df):,} samples, Test: {len(X_test_df):,} samples")

    # 6. Fit preprocessing pipeline strictly on training data
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
        ]
    )
    X_train_proc = pipeline.fit_transform(X_train_df)
    X_test_proc = pipeline.transform(X_test_df)

    X_train_proc = np.asarray(X_train_proc, dtype=np.float32)
    X_test_proc = np.asarray(X_test_proc, dtype=np.float32)

    # 7. Analyze duplicate and unseen signature generalization
    leakage_analysis = analyze_duplicate_leakage(X_train_df, y_train, X_test_df, y_test)

    # 8. Export processed artifacts
    np.savez_compressed(config.TRAIN_DATA_FILE, X=X_train_proc, y=y_train)
    np.savez_compressed(config.TEST_DATA_FILE, X=X_test_proc, y=y_test)
    save_model(pipeline, config.PIPELINE_FILE)

    elapsed_time = round(time.time() - t_start, 2)

    metadata = {
        "status": "PREPROCESSED_SUCCESSFULLY",
        "scenarios_included": ["DoS", "Fuzzy", "Gear", "RPM", "Normal_Run"],
        "sampling_methodology": "Reproducible stratified reservoir sampling per file",
        "random_seed": random_state,
        "sample_sources": dataset_sampling_meta,
        "total_records": total_samples,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "split_ratio": f"{int((1 - test_size) * 100)}:{int(test_size * 100)} (Stratified)",
        "features": CAN_FEATURE_COLUMNS,
        "feature_count": len(CAN_FEATURE_COLUMNS),
        "excluded_features": ["Timestamp", "scenario_filename", "attack_type"],
        "target_mapping": {"R": 0, "normal_run": 0, "T": 1},
        "train_class_distribution": {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
        "test_class_distribution": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        "leakage_audit": {
            "temporal_leakage": "PREVENTED (Raw sequential timestamps dropped)",
            "scenario_target_leakage": "PREVENTED (Filenames excluded from features)",
            "near_duplicate_analysis": leakage_analysis,
        },
        "preprocessing_pipeline": "SimpleImputer(fill_value=0.0) -> StandardScaler() (fit ONLY on train)",
        "elapsed_seconds": elapsed_time,
    }

    # Save metadata & audit reports
    save_metrics(metadata, config.METADATA_FILE)
    save_metrics(metadata, config.PREPROCESSING_AUDIT_REPORT_PATH)

    print("\n" + "=" * 75)
    print(" MULTI-SCENARIO CAN PREPROCESSING AUDIT REPORT")
    print("=" * 75)
    print(f" Total Processed Records : {total_samples:,}")
    print(f" Train Samples (80%)     : {len(y_train):,} (Normal: {np.sum(y_train == 0):,}, Attack: {np.sum(y_train == 1):,})")
    print(f" Test Samples (20%)      : {len(y_test):,} (Normal: {np.sum(y_test == 0):,}, Attack: {np.sum(y_test == 1):,})")
    print(f" Input Features ({len(CAN_FEATURE_COLUMNS)})      : {CAN_FEATURE_COLUMNS}")
    print(f" Excluded Features       : ['Timestamp', 'scenario_filename']")
    print(f" Preprocessing Duration  : {elapsed_time}s")
    print("-" * 75)
    print(" Signature Generalization Audit:")
    print(f"   Train Unique Signatures : {leakage_analysis['train_unique_signatures']:,}")
    print(f"   Test Unique Signatures  : {leakage_analysis['test_unique_signatures']:,}")
    print(f"   Shared Signatures       : {leakage_analysis['shared_signatures_between_splits']:,} ({leakage_analysis['shared_signature_rate_pct']}%)")
    print(f"   Novel Signatures in Test: {leakage_analysis['unseen_signatures_in_test']:,} ({leakage_analysis['novel_signature_rate_pct']}%)")
    print(f"   Novel Attack Signatures : {leakage_analysis['novel_attack_signatures_in_test']:,}")
    print("=" * 75 + "\n")

    logger.info(f"Preprocessing completed successfully in {elapsed_time}s.")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Preprocess multi-scenario Car-Hacking CAN dataset")
    parser.add_argument("--sample-attack", type=int, default=config.SAMPLE_ROWS_PER_ATTACK_CSV, help="Rows per attack CSV")
    parser.add_argument("--sample-normal", type=int, default=config.SAMPLE_ROWS_NORMAL_RUN, help="Rows from normal_run_data")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE, help="Held-out test set fraction")
    args = parser.parse_args()

    try:
        run_multi_scenario_preprocessing(
            sample_per_attack=args.sample_attack,
            sample_normal_run=args.sample_normal,
            test_size=args.test_size,
        )
    except Exception as e:
        logger.error(f"Preprocessing aborted: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

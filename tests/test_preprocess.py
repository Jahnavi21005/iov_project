"""
Tests for preprocessing pipeline, normal-run parsing, variable-length CAN rows,
data leakage prevention, and duplicate leakage analysis.
Tests run using lightweight synthetic fixtures and do NOT require the real dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.preprocess import (
    CAN_FEATURE_COLUMNS,
    analyze_duplicate_leakage,
    clean_can_dataframe,
    encode_labels,
    parse_can_id_and_hex,
    parse_normal_run_line,
    parse_raw_can_row,
    run_multi_scenario_preprocessing,
)


@pytest.fixture
def synthetic_can_csv_lines() -> list[list[str]]:
    """
    Generate synthetic CAN CSV rows mimicking the Car-Hacking CAN dataset.
    Includes lines with DLC=8 (12 fields), DLC=5 (9 fields), DLC=2 (6 fields).
    """
    return [
        # DLC 8 (12 columns)
        ["1478198376.389427", "0316", "8", "05", "21", "68", "09", "21", "21", "00", "6f", "R"],
        ["1478198376.389636", "018f", "8", "fe", "5b", "00", "00", "00", "3c", "00", "00", "R"],
        ["1478198376.400000", "0000", "8", "00", "00", "00", "00", "00", "00", "00", "00", "T"],
        # DLC 5 (9 columns - omitted payload bytes)
        ["1478195721.905736", "02b0", "5", "ff", "7f", "00", "05", "49", "R"],
        # DLC 2 (6 columns - omitted payload bytes)
        ["1478198376.409484", "05f0", "2", "01", "00", "R"],
        # Another attack row
        ["1478198376.420000", "0000", "8", "c0", "00", "00", "00", "00", "00", "00", "00", "T"],
    ]


def test_parse_raw_can_row_variable_lengths():
    """
    Test parsing raw CAN rows of different lengths (DLC 8, 5, 2)
    and ensure proper padding to canonical 12 columns with Flag at the end.
    """
    # DLC 8
    row_dlc8 = ["1478198376.389427", "0316", "8", "05", "21", "68", "09", "21", "21", "00", "6f", "R"]
    parsed_8 = parse_raw_can_row(row_dlc8)
    assert parsed_8 is not None
    assert len(parsed_8) == 12
    assert parsed_8[1] == "0316"
    assert parsed_8[2] == 8
    assert parsed_8[-1] == "R"

    # DLC 5
    row_dlc5 = ["1478195721.905736", "02b0", "5", "ff", "7f", "00", "05", "49", "R"]
    parsed_5 = parse_raw_can_row(row_dlc5)
    assert parsed_5 is not None
    assert len(parsed_5) == 12
    assert parsed_5[1] == "02b0"
    assert parsed_5[2] == 5
    assert parsed_5[3:8] == ["ff", "7f", "00", "05", "49"]
    # Verify padded bytes are '00'
    assert parsed_5[8:11] == ["00", "00", "00"]
    assert parsed_5[-1] == "R"

    # DLC 2
    row_dlc2 = ["1478198376.409484", "05f0", "2", "01", "00", "R"]
    parsed_2 = parse_raw_can_row(row_dlc2)
    assert parsed_2 is not None
    assert len(parsed_2) == 12
    assert parsed_2[1] == "05f0"
    assert parsed_2[2] == 2
    assert parsed_2[3:5] == ["01", "00"]
    assert parsed_2[5:11] == ["00", "00", "00", "00", "00", "00"]
    assert parsed_2[-1] == "R"


def test_parse_normal_run_line():
    """
    Test parsing valid normal_run_data lines and detecting malformed lines.
    """
    # Standard DLC 8 line
    valid_line_dlc8 = "Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2"
    parsed_8 = parse_normal_run_line(valid_line_dlc8)
    assert parsed_8 is not None
    assert len(parsed_8) == 12
    assert parsed_8[0] == 1479121434.850202
    assert parsed_8[1] == "0350"
    assert parsed_8[2] == 8
    assert parsed_8[3:11] == ["05", "28", "84", "66", "6d", "00", "00", "a2"]
    assert parsed_8[-1] == "R"

    # Line with DLC 5 (should be padded)
    valid_line_dlc5 = "Timestamp: 1479121435.123456        ID: 02b0    000    DLC: 5    ff 7f 00 05 49"
    parsed_5 = parse_normal_run_line(valid_line_dlc5)
    assert parsed_5 is not None
    assert len(parsed_5) == 12
    assert parsed_5[2] == 5
    assert parsed_5[3:8] == ["ff", "7f", "00", "05", "49"]
    assert parsed_5[8:11] == ["00", "00", "00"]
    assert parsed_5[-1] == "R"

    # Malformed line (truncated at EOF, like line 988872 in raw dataset)
    malformed = "Timestamp: 1479121941.287013     "
    assert parse_normal_run_line(malformed) is None


def test_label_encoding():
    """
    Test binary encoding converts normal labels ('R') to 0 and attacks ('T') to 1.
    """
    raw_labels = pd.Series(["R", "T", "r", "t", "Normal", "Attack", "0", "1"])
    encoded = encode_labels(raw_labels)
    expected = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(encoded, expected)


def test_hex_conversion():
    """
    Test conversion of hexadecimal strings to numeric representations.
    """
    assert parse_can_id_and_hex("0140") == float(0x0140)
    assert parse_can_id_and_hex("ff") == float(255)
    assert parse_can_id_and_hex(42) == 42.0
    assert parse_can_id_and_hex(None) == 0.0


def test_clean_can_dataframe_leakage_prevention():
    """
    Ensure Timestamp is dropped and features are strictly restricted to CAN telemetry.
    """
    df = pd.DataFrame({
        "Timestamp": [1478198376.0, 1478198377.0],
        "CAN_ID": ["0316", "0000"],
        "DLC": [8, 8],
        "DATA_0": ["05", "00"],
        "DATA_1": ["21", "00"],
        "DATA_2": ["68", "00"],
        "DATA_3": ["09", "00"],
        "DATA_4": ["21", "00"],
        "DATA_5": ["21", "00"],
        "DATA_6": ["00", "00"],
        "DATA_7": ["6f", "00"],
        "Flag": ["R", "T"],
    })

    cleaned = clean_can_dataframe(df)
    assert "Timestamp" not in cleaned.columns
    for f in CAN_FEATURE_COLUMNS:
        assert f in cleaned.columns
    assert cleaned["CAN_ID"].dtype == float or np.issubdtype(cleaned["CAN_ID"].dtype, np.floating)


def test_duplicate_leakage_analysis():
    """
    Test analyze_duplicate_leakage accurately counts unique and shared signatures.
    """
    X_train = pd.DataFrame([
        [1.0, 8.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [2.0, 8.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ], columns=CAN_FEATURE_COLUMNS)
    y_train = np.array([0, 1])

    X_test = pd.DataFrame([
        [1.0, 8.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # shared
        [3.0, 8.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # novel
    ], columns=CAN_FEATURE_COLUMNS)
    y_test = np.array([0, 1])

    analysis = analyze_duplicate_leakage(X_train, y_train, X_test, y_test)
    assert analysis["train_unique_signatures"] == 2
    assert analysis["test_unique_signatures"] == 2
    assert analysis["shared_signatures_between_splits"] == 1
    assert analysis["unseen_signatures_in_test"] == 1
    assert analysis["shared_signature_rate_pct"] == 50.0
    assert analysis["novel_signature_rate_pct"] == 50.0


def test_multi_scenario_preprocessing_execution(synthetic_can_csv_lines, tmp_path):
    """
    Test full multi-scenario preprocessing on a synthetic mock raw folder.
    """
    raw_mock = tmp_path / "raw"
    raw_mock.mkdir()
    proc_mock = tmp_path / "processed"
    art_mock = tmp_path / "artifacts"

    # Create mock DoS_dataset.csv
    with open(raw_mock / "DoS_dataset.csv", "w", encoding="utf-8") as f:
        for line in synthetic_can_csv_lines * 10:
            f.write(",".join(line) + "\n")

    # Create mock normal_run_data/normal_run_data.txt
    norm_dir = raw_mock / "normal_run_data"
    norm_dir.mkdir()
    with open(norm_dir / "normal_run_data.txt", "w", encoding="utf-8") as f:
        for i in range(20):
            f.write(f"Timestamp: 1479121434.{i:06d}        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2\n")
        # Add 1 malformed line
        f.write("Timestamp: 1479121941.287013     \n")

    orig_raw = config.RAW_DATA_DIR
    orig_proc = config.PROCESSED_DATA_DIR
    orig_train = config.TRAIN_DATA_FILE
    orig_test = config.TEST_DATA_FILE
    orig_pipe = config.PIPELINE_FILE
    orig_meta = config.METADATA_FILE
    orig_art = config.ARTIFACTS_DIR
    orig_rep = config.PREPROCESSING_AUDIT_REPORT_PATH

    try:
        config.RAW_DATA_DIR = raw_mock
        config.PROCESSED_DATA_DIR = proc_mock
        config.ARTIFACTS_DIR = art_mock
        config.TRAIN_DATA_FILE = proc_mock / "train_data.npz"
        config.TEST_DATA_FILE = proc_mock / "test_data.npz"
        config.PIPELINE_FILE = proc_mock / "pipeline.joblib"
        config.METADATA_FILE = proc_mock / "metadata.json"
        config.PREPROCESSING_AUDIT_REPORT_PATH = art_mock / "preprocessing_report.json"

        meta = run_multi_scenario_preprocessing(
            sample_per_attack=50,
            sample_normal_run=20,
            test_size=0.20,
            random_state=42,
        )

        assert meta["status"] == "PREPROCESSED_SUCCESSFULLY"
        assert config.TRAIN_DATA_FILE.exists()
        assert config.TEST_DATA_FILE.exists()
        assert config.PIPELINE_FILE.exists()

        train = np.load(config.TRAIN_DATA_FILE)
        test = np.load(config.TEST_DATA_FILE)

        assert train["X"].shape[1] == len(CAN_FEATURE_COLUMNS)
        assert test["X"].shape[1] == len(CAN_FEATURE_COLUMNS)
        assert set(np.unique(train["y"])).issubset({0, 1})

    finally:
        config.RAW_DATA_DIR = orig_raw
        config.PROCESSED_DATA_DIR = orig_proc
        config.ARTIFACTS_DIR = orig_art
        config.TRAIN_DATA_FILE = orig_train
        config.TEST_DATA_FILE = orig_test
        config.PIPELINE_FILE = orig_pipe
        config.METADATA_FILE = orig_meta
        config.PREPROCESSING_AUDIT_REPORT_PATH = orig_rep

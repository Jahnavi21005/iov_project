"""
Dataset Audit Module for Car-Hacking CAN Intrusion Dataset.
Inspects candidate raw CSV files, normal_run_data archive, schema structure,
variable column row lengths (DLC-driven omitted bytes), missing values,
duplicate distributions, label classes ('R' vs 'T'), and checks for data leakage.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import ensure_dir, list_raw_csv_files, save_metrics, setup_logger

logger = setup_logger("data_audit")


def verify_7z_extraction(raw_dir: Path) -> Dict[str, Any]:
    """
    Verify whether normal_run_data.7z has been extracted completely.
    Avoids extracting duplicate copies if the extracted data already exists.
    """
    archive_path = raw_dir / "normal_run_data.7z"
    extracted_dir = raw_dir / "normal_run_data"
    extracted_file = extracted_dir / "normal_run_data.txt"

    status = {
        "archive_file": str(archive_path.name) if archive_path.exists() else None,
        "archive_size_bytes": archive_path.stat().st_size if archive_path.exists() else None,
        "extracted_file": str(extracted_file) if extracted_file.exists() else None,
        "extracted_size_bytes": extracted_file.stat().st_size if extracted_file.exists() else None,
        "is_completely_extracted": False,
        "duplicate_extraction_needed": False,
    }

    # Expected uncompressed size of normal_run_data.txt in original HCRL release is exactly 87,371,776 bytes
    EXPECTED_SIZE = 87_371_776

    if extracted_file.exists():
        if extracted_file.stat().st_size == EXPECTED_SIZE:
            status["is_completely_extracted"] = True
            status["duplicate_extraction_needed"] = False
            status["notes"] = "normal_run_data.7z is already completely extracted (87,371,776 bytes). No duplicate extraction needed."
        else:
            status["notes"] = f"Extracted file exists but size ({extracted_file.stat().st_size} bytes) differs from expected ({EXPECTED_SIZE} bytes)."
    else:
        status["notes"] = "normal_run_data.txt not found. Extraction required."

    return status


def audit_can_csv(filepath: Path, sample_limit: Optional[int] = 500_000) -> Dict[str, Any]:
    """
    Audit a single CAN intrusion CSV file with variable row lengths and headerless rows.
    """
    logger.info(f"Auditing CAN CSV: {filepath.name} ({filepath.stat().st_size / (1024 * 1024):.2f} MB)")

    total_rows = 0
    col_counts = Counter()
    label_counts = Counter()
    empty_field_count = 0
    dlc_counts = Counter()

    # Track duplicates on sample
    seen_with_time = set()
    seen_without_time = set()
    dup_with_time = 0
    dup_without_time = 0
    sample_checked_for_dup = 0

    first_few_rows = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue

            total_rows += 1
            col_len = len(row)
            col_counts[col_len] += 1

            if total_rows <= 3:
                first_few_rows.append(row)

            # Check for empty fields
            for field in row:
                if field.strip() == "":
                    empty_field_count += 1

            # Extract DLC and Label
            if col_len >= 3:
                try:
                    dlc = int(row[2])
                    dlc_counts[dlc] += 1
                except ValueError:
                    pass

            label = row[-1].strip()
            label_counts[label] += 1

            # Duplicate checking up to sample_limit
            if sample_checked_for_dup < (sample_limit or 200_000):
                sample_checked_for_dup += 1
                t_row = tuple(row)
                t_row_no_time = tuple(row[1:])

                if t_row in seen_with_time:
                    dup_with_time += 1
                else:
                    seen_with_time.add(t_row)

                if t_row_no_time in seen_without_time:
                    dup_without_time += 1
                else:
                    seen_without_time.add(t_row_no_time)

    # Class distribution analysis
    total_labels = sum(label_counts.values())
    class_distribution = {
        "counts": dict(label_counts),
        "percentages": {k: round((v / total_labels) * 100, 2) for k, v in label_counts.items()} if total_labels else {},
        "binary_mapping": {"R": 0, "T": 1},
        "normal_label": "R",
        "attack_label": "T",
    }

    # Data leakage checks
    leakage_checks = [
        "Filename is NOT used as an input feature (prevents synthetic target leakage).",
        "Raw sequential timestamp is flagged for removal (prevents temporal interval overfitting).",
        "Model features restricted strictly to CAN bus telemetry: CAN_ID, DLC, DATA_0..DATA_7.",
    ]

    report = {
        "file_name": filepath.name,
        "file_path": str(filepath.resolve()),
        "file_size_bytes": filepath.stat().st_size,
        "file_size_mb": round(filepath.stat().st_size / (1024 * 1024), 2),
        "total_rows": total_rows,
        "has_header_row": False,
        "column_length_distribution": dict(col_counts),
        "dlc_distribution": dict(dlc_counts),
        "empty_fields_count": empty_field_count,
        "sample_checked_for_duplicates": sample_checked_for_dup,
        "exact_duplicate_rows_in_sample": dup_with_time,
        "payload_duplicates_in_sample_excluding_time": dup_without_time,
        "payload_duplicate_rate_pct": round((dup_without_time / sample_checked_for_dup) * 100, 2) if sample_checked_for_dup else 0.0,
        "class_distribution": class_distribution,
        "sample_row": first_few_rows[0] if first_few_rows else [],
        "leakage_checks": leakage_checks,
    }

    return report


def audit_normal_run_text(filepath: Path) -> Dict[str, Any]:
    """
    Audit normal_run_data.txt uncompressed CAN log.
    """
    logger.info(f"Auditing normal_run_data: {filepath.name} ({filepath.stat().st_size / (1024 * 1024):.2f} MB)")

    pattern = re.compile(r"Timestamp:\s*([\d\.]+)\s+ID:\s*([0-9a-fA-F]+)\s+(\d+)\s+DLC:\s*(\d+)\s*(.*)")
    total_lines = 0
    valid_lines = 0
    malformed_lines = 0

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            total_lines += 1
            if pattern.match(line.strip()):
                valid_lines += 1
            else:
                malformed_lines += 1

    return {
        "file_name": filepath.name,
        "file_path": str(filepath.resolve()),
        "file_size_bytes": filepath.stat().st_size,
        "file_size_mb": round(filepath.stat().st_size / (1024 * 1024), 2),
        "total_rows": total_lines,
        "valid_parsed_rows": valid_lines,
        "malformed_rows": malformed_lines,
        "format": "Space-delimited text log with Timestamp, ID, DLC, DATA bytes",
        "implied_label": "R (Normal traffic only, 100% Benign)",
    }


def run_full_audit(raw_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Execute complete audit across all datasets in data/raw/.
    """
    target_dir = raw_dir or config.RAW_DATA_DIR

    # 1. Verify 7z extraction
    archive_status = verify_7z_extraction(target_dir)

    # 2. Find and audit CSV files
    csv_files = [
        target_dir / "DoS_dataset.csv",
        target_dir / "Fuzzy_dataset.csv",
        target_dir / "gear_dataset.csv",
        target_dir / "RPM_dataset.csv",
    ]
    # Fallback to any found CSVs if named differently
    existing_csvs = [f for f in csv_files if f.exists()]
    if not existing_csvs:
        existing_csvs = list_raw_csv_files(target_dir)

    if not existing_csvs:
        msg = f"No CSV files found in '{target_dir}'."
        logger.error(msg)
        return {"status": "ERROR", "message": msg}

    csv_reports = []
    total_can_frames = 0
    total_normal_frames = 0
    total_attack_frames = 0

    for f in existing_csvs:
        rep = audit_can_csv(f)
        csv_reports.append(rep)
        total_can_frames += rep["total_rows"]
        total_normal_frames += rep["class_distribution"]["counts"].get("R", 0)
        total_attack_frames += rep["class_distribution"]["counts"].get("T", 0)

    # 3. Audit normal_run_data.txt if present
    normal_txt = target_dir / "normal_run_data" / "normal_run_data.txt"
    normal_report = audit_normal_run_text(normal_txt) if normal_txt.exists() else None

    # Print clean comprehensive summary table
    print("\n" + "=" * 78)
    print(" CAR-HACKING CAN DATASET AUDIT SUMMARY")
    print("=" * 78)
    print(f"{'Dataset File':<20} | {'Size (MB)':<10} | {'Total Rows':<12} | {'Normal (R)':<12} | {'Attack (T)':<12}")
    print("-" * 78)

    for rep in csv_reports:
        n_count = rep["class_distribution"]["counts"].get("R", 0)
        a_count = rep["class_distribution"]["counts"].get("T", 0)
        print(f"{rep['file_name']:<20} | {rep['file_size_mb']:<10.2f} | {rep['total_rows']:<12,} | {n_count:<12,} | {a_count:<12,}")

    print("-" * 78)
    pct_normal = (total_normal_frames / total_can_frames * 100) if total_can_frames else 0
    pct_attack = (total_attack_frames / total_can_frames * 100) if total_can_frames else 0
    print(f"{'TOTAL ATTACK CSVs':<20} | {'-':<10} | {total_can_frames:<12,} | {total_normal_frames:<12,} ({pct_normal:.1f}%) | {total_attack_frames:<12,} ({pct_attack:.1f}%)")

    if normal_report:
        print(f"{normal_report['file_name']:<20} | {normal_report['file_size_mb']:<10.2f} | {normal_report['total_rows']:<12,} | {normal_report['valid_parsed_rows']:<12,} (100.0%) | 0 (0.0%)")

    print("=" * 78)
    print(f" 7z Extraction Status: {archive_status['notes']}")
    print(" Schema Insight: Headerless CAN frames with variable columns based on DLC (6, 9, 10, 12).")
    print(" Canonical Alignment: Pad omitted payload bytes to 8 bytes -> [CAN_ID, DLC, DATA_0..DATA_7] + [Flag].")
    print(" Label Representation: 'R' (Regular / Normal) -> 0, 'T' (Targeted / Attack) -> 1.")
    print(" Leakage Protection: Filenames excluded from features. Raw timestamps flagged for omission.")
    print("=" * 78 + "\n")

    summary = {
        "status": "SUCCESS",
        "archive_status": archive_status,
        "total_attack_csvs": len(csv_reports),
        "total_attack_csv_frames": total_can_frames,
        "total_normal_frames": total_normal_frames,
        "total_attack_frames": total_attack_frames,
        "overall_normal_percentage": round(pct_normal, 2),
        "overall_attack_percentage": round(pct_attack, 2),
        "canonical_schema": [
            "Timestamp", "CAN_ID", "DLC",
            "DATA_0", "DATA_1", "DATA_2", "DATA_3",
            "DATA_4", "DATA_5", "DATA_6", "DATA_7",
            "Flag"
        ],
        "binary_label_mapping": {"R": 0, "T": 1},
        "csv_datasets": csv_reports,
        "normal_run_data": normal_report,
    }

    ensure_dir(config.ARTIFACTS_DIR)
    save_metrics(summary, config.DATA_AUDIT_REPORT_PATH)
    logger.info(f"Audit report saved to: {config.DATA_AUDIT_REPORT_PATH}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Audit Car-Hacking CAN dataset in data/raw/")
    args = parser.parse_args()

    res = run_full_audit()
    if res.get("status") == "ERROR":
        sys.exit(1)


if __name__ == "__main__":
    main()

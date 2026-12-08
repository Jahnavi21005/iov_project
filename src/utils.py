"""
Utility functions for logging, file persistence, metric saving, and directory management.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


def setup_logger(
    name: str = "iov_misbehavior_detection",
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Configure and return a standardized logger with console and optional file output.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers if logger was already created
    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        ensure_dir(log_path.parent)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


logger = setup_logger("iov_utils")


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure that a directory exists; creates parent directories if needed.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_raw_csv_files(raw_dir: Optional[Union[str, Path]] = None) -> List[Path]:
    """
    Scan the raw data directory for candidate CSV files.
    """
    target_dir = Path(raw_dir) if raw_dir else config.RAW_DATA_DIR
    if not target_dir.exists():
        return []
    # Search for both .csv and .csv.gz
    csv_files = sorted(list(target_dir.glob("*.csv")) + list(target_dir.glob("*.csv.gz")))
    return csv_files


class NumpyEncoder(json.JSONEncoder):
    """
    Custom JSON encoder to handle NumPy scalar types, arrays, and Path objects.
    """

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def save_metrics(metrics: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """
    Save evaluation or audit metrics to a formatted JSON file.
    """
    path = Path(filepath)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, cls=NumpyEncoder)
    logger.info(f"Saved metrics to: {path}")


def load_metrics(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load metrics dictionary from a JSON file.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Metrics file does not exist: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_model(model: Any, filepath: Union[str, Path]) -> None:
    """
    Serialize and save a trained model or pipeline to disk using joblib.
    """
    path = Path(filepath)
    ensure_dir(path.parent)
    joblib.dump(model, path)
    logger.info(f"Saved model to: {path}")


def load_model(filepath: Union[str, Path]) -> Any:
    """
    Load a serialized model or pipeline from disk using joblib.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Model file does not exist: {path}")
    return joblib.load(path)

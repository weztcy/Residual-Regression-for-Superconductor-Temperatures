"""Shared utility helpers for seeding, hashing, UTF-8 I/O, and hardware telemetry."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import GROUP_SUPPORT_BINS, TEMP_REGIME_BINS


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def safe_read_csv(path: Path) -> pd.DataFrame:
    """Read a UTF-8 CSV file with explicit validation for missing/empty/malformed files."""
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"CSV file is empty: {path}")
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 encoding in CSV file {path}: {exc}") from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file has no parseable rows: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Malformed CSV format in {path}: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError(f"CSV file contains zero rows or zero columns: {path}")
    return df


def json_dump(data: Any, path: Path) -> None:
    """Write JSON to disk using UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def json_load(path: Path) -> Any:
    """Read UTF-8 JSON from disk."""
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_environment_info() -> dict[str, Any]:
    """Collect runtime hardware, Python, and core package versions."""
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": {},
    }
    for pkg in ("numpy", "pandas", "scikit-learn", "torch", "matplotlib", "seaborn", "streamlit"):
        try:
            mod_name = "sklearn" if pkg == "scikit-learn" else pkg
            mod = __import__(mod_name)
            info["packages"][pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            info["packages"][pkg] = "not-installed"

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        info["cuda_available"] = cuda_available
        info["device"] = "cuda" if cuda_available else "cpu"
        if cuda_available:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except ImportError:
        info["cuda_available"] = False
        info["device"] = "cpu"
    return info


def assign_temp_regime(values: np.ndarray | pd.Series) -> list[str]:
    """Map critical temperatures (K) to physical regime labels."""
    arr = np.asarray(values, dtype=float)
    labels: list[str] = []
    for val in arr:
        matched = TEMP_REGIME_BINS[-1][0]
        for label, low, high in TEMP_REGIME_BINS:
            if low <= val < high:
                matched = label
                break
        labels.append(matched)
    return labels


def assign_group_support_bucket(sizes: np.ndarray | pd.Series) -> list[str]:
    """Map group sizes to support bucket labels."""
    arr = np.asarray(sizes, dtype=int)
    labels: list[str] = []
    for s in arr:
        matched = GROUP_SUPPORT_BINS[-1][0]
        for label, low, high in GROUP_SUPPORT_BINS:
            if low <= s <= high:
                matched = label
                break
        labels.append(matched)
    return labels

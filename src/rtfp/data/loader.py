"""Memory-efficient dataset loading with aggressive dtype downcasting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from rtfp.utils.logging import get_logger
from rtfp.utils.memory import downcast_dataframe

logger = get_logger(__name__)


def build_dtype_map(
    n_raw_features: int = 26,
    id_col: str = "Id",
    date_col: str = "date_id",
    time_col: str = "time_id",
    symbol_col: str = "symbol_id",
    target_col: Optional[str] = "y",
) -> Dict[str, object]:
    """Build an explicit dtype mapping for fast, low-RAM CSV reading."""
    dtype_map: Dict[str, object] = {
        id_col: np.int32,
        date_col: np.int16,
        time_col: np.int16,
        symbol_col: np.int16,
    }
    for idx in range(n_raw_features):
        dtype_map[f"f{idx}"] = np.float32
    if target_col:
        dtype_map[target_col] = np.float32
    return dtype_map


def load_dataset(
    path: str | Path,
    downcast: bool = True,
    n_raw_features: int = 26,
    is_train: bool = True,
) -> pd.DataFrame:
    """Load a CSV or Parquet dataset and optionally downcast column dtypes.

    Args:
        path: Path to `.csv` or `.parquet` file.
        downcast: Whether to downcast float64->float32 and integers to smallest widths.
        n_raw_features: Expected number of `f0..f{n-1}` columns.
        is_train: Whether the target column `y` is expected in the file.

    Returns:
        Loaded DataFrame with optimized memory footprint.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(file_path)
    elif suffix == ".csv":
        # Read header first so missing/extra columns don't cause read_csv dtype mismatch
        header_cols = pd.read_csv(file_path, nrows=0).columns.tolist()
        target_col = "y" if (is_train and "y" in header_cols) else None
        full_dtype_map = build_dtype_map(
            n_raw_features=n_raw_features,
            target_col=target_col,
        )
        applicable_dtypes = {col: dt for col, dt in full_dtype_map.items() if col in header_cols}
        df = pd.read_csv(file_path, dtype=applicable_dtypes)
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Expected .csv or .parquet.")

    if downcast:
        df, before_mb, after_mb = downcast_dataframe(df)
        savings_pct = ((before_mb - after_mb) / before_mb * 100.0) if before_mb > 0 else 0.0
        logger.info(
            "Loaded %s (%d rows, %d cols) | RAM: %.2f MB -> %.2f MB (%.1f%% saved)",
            file_path.name,
            len(df),
            df.shape[1],
            before_mb,
            after_mb,
            savings_pct,
        )
    else:
        logger.info("Loaded %s (%d rows, %d cols)", file_path.name, len(df), df.shape[1])

    return df


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist processed DataFrame to Parquet, creating parent directories as needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved processed dataset to %s (%d rows)", out_path, len(df))
    return out_path

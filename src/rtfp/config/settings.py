"""Strongly-typed pipeline configuration backed by YAML files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    """Dataset paths, column identifiers, and memory optimization flags."""

    train_path: str = "data/raw/train.csv"
    test_path: str = "data/raw/test.csv"
    processed_dir: str = "data/processed"
    id_col: str = "Id"
    date_col: str = "date_id"
    time_col: str = "time_id"
    symbol_col: str = "symbol_id"
    target_col: str = "y"
    n_raw_features: int = 26
    downcast_dtypes: bool = True


@dataclass
class FeatureConfig:
    """Feature engineering hyperparameters producing 116 leak-free features."""

    lag_features_count: int = 8
    lag_offsets: List[int] = field(default_factory=lambda: [1, 2, 3, 5])
    rolling_features_count: int = 6
    rolling_windows: List[int] = field(default_factory=lambda: [3, 7, 14, 28])
    zscore_features_count: int = 4
    zscore_window: int = 7
    zscore_clip: float = 10.0
    skew_features_count: int = 3
    skew_window: int = 14
    vol_proxy_window: int = 7
    include_interaction: bool = True
    include_temporal_rank: bool = True


@dataclass
class ValidationConfig:
    """Purged and embargoed walk-forward cross-validation configuration."""

    n_splits: int = 4
    purge_days: int = 2
    embargo_pct: float = 0.01
    val_days: Optional[int] = 41


@dataclass
class ModelConfig:
    """Model hyperparameters for Ridge, LightGBM, and XGBoost."""

    ridge: Dict[str, Any] = field(default_factory=lambda: {"alpha": 10.0})
    lightgbm: Dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "huber",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "n_estimators": 2000,
            "min_child_samples": 20,
            "early_stopping_rounds": 200,
            "min_delta": 1.0e-7,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
        }
    )
    xgboost: Dict[str, Any] = field(
        default_factory=lambda: {
            "tree_method": "hist",
            "learning_rate": 0.05,
            "max_depth": 6,
            "n_estimators": 2000,
            "min_child_weight": 20,
            "early_stopping_rounds": 200,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
        }
    )


@dataclass
class ExplainabilityConfig:
    """Feature importance and SHAP evaluation parameters."""

    shap_sample_size: int = 3000
    top_k_features: int = 20


@dataclass
class TradingConfig:
    """Directional signal backtest and transaction cost assumptions."""

    transaction_cost_bps: float = 10.0
    slippage_bps: float = 5.0
    trading_days_per_year: int = 252


@dataclass
class OutputConfig:
    """Artifacts and figure output directories."""

    reports_dir: str = "reports"
    figures_dir: str = "reports/figures"


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration container."""

    project_name: str = "robust-timeseries-financial-prediction"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from a YAML file into typed dataclasses."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    project_raw = raw.get("project", {})
    return PipelineConfig(
        project_name=project_raw.get("name", "robust-timeseries-financial-prediction"),
        seed=int(project_raw.get("seed", 42)),
        data=DataConfig(**raw.get("data", {})),
        features=FeatureConfig(**raw.get("features", {})),
        validation=ValidationConfig(**raw.get("validation", {})),
        models=ModelConfig(**raw.get("models", {})),
        explainability=ExplainabilityConfig(**raw.get("explainability", {})),
        trading=TradingConfig(**raw.get("trading", {})),
        output=OutputConfig(**raw.get("output", {})),
    )

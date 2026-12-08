"""Shared checkpoint loading, feature validation, and inference pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import get_artifacts_dir
from src.models import PlainMLP, ResidualMLP
from src.utils import json_load


@dataclass
class LoadedPredictor:
    """Container holding the trained neural model, train-fitted scaler, and metadata."""

    model: torch.nn.Module
    scaler: Any
    feature_names: list[str]
    model_meta: dict[str, Any]
    conformal_meta: dict[str, Any]
    device: torch.device

    def validate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate schema, feature count/order, numeric dtypes, and finiteness."""
        if df.empty:
            raise ValueError("Input dataframe is empty (0 rows).")

        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            preview = ", ".join(missing[:6])
            raise ValueError(
                f"Missing {len(missing)} required feature column(s), e.g.: {preview}"
            )

        ordered = df[self.feature_names].copy()
        # Check exact column order if input has strictly the 81 features
        input_feature_cols = [c for c in df.columns if c in set(self.feature_names)]
        if len(input_feature_cols) == len(self.feature_names) and input_feature_cols != self.feature_names:
            raise ValueError(
                "Feature column order does not match expected schema order. "
                f"First expected='{self.feature_names[0]}', got='{input_feature_cols[0]}'."
            )

        for col in self.feature_names:
            ordered[col] = pd.to_numeric(ordered[col], errors="coerce")

        arr = ordered.to_numpy(dtype=np.float64)
        if np.isnan(arr).any():
            bad_cols = [
                self.feature_names[idx]
                for idx in np.where(np.isnan(arr).any(axis=0))[0][:5]
            ]
            raise ValueError(
                f"Found missing or non-numeric values in feature columns: {', '.join(bad_cols)}"
            )
        if not np.isfinite(arr).all():
            bad_cols = [
                self.feature_names[idx]
                for idx in np.where(~np.isfinite(arr).all(axis=0))[0][:5]
            ]
            raise ValueError(
                f"Found infinite (+/-inf) values in feature columns: {', '.join(bad_cols)}"
            )
        return ordered

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run validated inference and return predictions + 90% conformal interval in Kelvin."""
        ordered = self.validate_dataframe(df)
        x_scaled = self.scaler.transform(ordered.to_numpy(dtype=np.float64))
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=self.device)

        self.model.eval()
        with torch.no_grad():
            raw_pred = self.model(x_tensor).detach().cpu().numpy().astype(np.float64)

        pred_k = np.clip(raw_pred, 0.0, None)
        q90 = float(self.conformal_meta.get("q90_abs_error_K", 0.0))
        lower_k = np.clip(pred_k - q90, 0.0, None)
        upper_k = pred_k + q90

        out = pd.DataFrame(
            {
                "predicted_critical_temp_K": pred_k,
                "interval_90_low_K": lower_k,
                "interval_90_high_K": upper_k,
            }
        )
        return out


def load_residual_predictor(
    smoke: bool = False,
    checkpoint_name: str = "residual_mlp_best.pt",
    device_str: str | None = None,
) -> LoadedPredictor:
    """Load saved Residual MLP (or Plain MLP) checkpoint, scaler, and schema."""
    artifacts_dir = get_artifacts_dir(smoke=smoke)
    models_dir = artifacts_dir / "models"
    processed_dir = artifacts_dir / "processed"

    ckpt_path = models_dir / checkpoint_name
    scaler_path = models_dir / "scaler.joblib"
    schema_path = processed_dir / "feature_schema.json"
    conformal_path = models_dir / "conformal_calibration.json"

    for p in (ckpt_path, scaler_path, schema_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required model artifact missing: {p}. Run `python -m src.train_eval` first."
            )

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    scaler = joblib.load(scaler_path)
    schema = json_load(schema_path)
    conformal_meta = json_load(conformal_path) if conformal_path.exists() else {}

    arch = checkpoint["architecture"]
    arch_type = arch["model_type"]
    if arch_type == "ResidualMLP":
        model: torch.nn.Module = ResidualMLP(
            in_features=int(arch["in_features"]),
            hidden_dim=int(arch["hidden_dim"]),
            num_blocks=int(arch["num_blocks"]),
            dropout=float(arch["dropout"]),
        )
    elif arch_type == "PlainMLP":
        model = PlainMLP(
            in_features=int(arch["in_features"]),
            hidden_dim=int(arch["hidden_dim"]),
            num_layers=int(arch["num_layers"]),
            dropout=float(arch["dropout"]),
        )
    else:
        raise ValueError(f"Unsupported architecture type in checkpoint: {arch_type}")

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    return LoadedPredictor(
        model=model,
        scaler=scaler,
        feature_names=schema["feature_names"],
        model_meta=checkpoint.get("metadata", {}),
        conformal_meta=conformal_meta,
        device=device,
    )

"""Automated verification tests for data splits, checkpoint inference, and error handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import TARGET_COL, get_artifacts_dir
from src.data_prep import assign_balanced_group_splits, verify_no_split_leakage
from src.inference import load_residual_predictor
from src.utils import json_load, safe_read_csv


def test_split_reproducibility_and_zero_leakage() -> None:
    """Verify group splits are leak-free and identically reproducible when re-run."""
    proc_dir = get_artifacts_dir(smoke=False) / "processed"
    assign_df = safe_read_csv(proc_dir / "split_assignments.csv")

    leakage = verify_no_split_leakage(assign_df)
    assert leakage["leakage_free"] is True
    assert leakage["group_id_cross_split_count"] == 0
    assert leakage["element_set_cross_split_count"] == 0
    assert leakage["material_cross_split_count"] == 0
    assert leakage["feature_hash_cross_split_count"] == 0

    recomputed = assign_balanced_group_splits(assign_df, seed=42)
    assert (recomputed == assign_df["split"]).all()


def test_inference_matches_saved_test_predictions() -> None:
    """Verify Demo inference loader reproduces saved test_predictions.csv exactly."""
    art = get_artifacts_dir(smoke=False)
    schema = json_load(art / "processed" / "feature_schema.json")
    feature_cols = schema["feature_names"]

    test_df = safe_read_csv(art / "processed" / "test.csv")
    saved_preds = safe_read_csv(art / "metrics" / "test_predictions.csv")

    predictor = load_residual_predictor(smoke=False)
    sample_idx = [0, 10, 50, 200, 1000]
    out = predictor.predict_df(test_df.iloc[sample_idx][feature_cols])

    expected = saved_preds.iloc[sample_idx]["pred_residual_mlp"].to_numpy(dtype=np.float64)
    actual = out["predicted_critical_temp_K"].to_numpy(dtype=np.float64)
    assert np.allclose(actual, expected, atol=1e-3)


def test_demo_schema_validation_rejects_bad_inputs() -> None:
    """Verify inference pipeline rejects empty, wrong-order, missing-col, and non-finite inputs."""
    art = get_artifacts_dir(smoke=False)
    schema = json_load(art / "processed" / "feature_schema.json")
    feature_cols = schema["feature_names"]
    examples = json_load(art / "processed" / "demo_examples.json")
    valid_df = pd.DataFrame([examples[0]["features"]], columns=feature_cols)

    predictor = load_residual_predictor(smoke=False)

    # Empty dataframe
    with pytest.raises(ValueError, match="empty"):
        predictor.predict_df(valid_df.iloc[0:0])

    # Missing column
    with pytest.raises(ValueError, match="Missing"):
        predictor.predict_df(valid_df.drop(columns=[feature_cols[0]]))

    # Wrong column order
    reversed_df = valid_df[list(reversed(feature_cols))]
    with pytest.raises(ValueError, match="order"):
        predictor.predict_df(reversed_df)

    # Non-finite value (inf)
    inf_df = valid_df.copy()
    inf_df.iloc[0, 3] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        predictor.predict_df(inf_df)

    # NaN value
    nan_df = valid_df.copy()
    nan_df.iloc[0, 5] = np.nan
    with pytest.raises(ValueError, match="missing or non-numeric"):
        predictor.predict_df(nan_df)


def test_smoke_artifacts_separated_and_valid() -> None:
    """Verify isolated smoke run produced valid outputs without overwriting full artifacts."""
    smoke_art = get_artifacts_dir(smoke=True)
    full_art = get_artifacts_dir(smoke=False)

    smoke_eda = json_load(smoke_art / "processed" / "eda_summary.json")
    full_eda = json_load(full_art / "processed" / "eda_summary.json")

    assert smoke_eda["total_rows"] < 1000
    assert full_eda["total_rows"] == 21263
    assert (smoke_art / "models" / "residual_mlp_best.pt").exists()

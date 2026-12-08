"""Training, hyperparameter validation, ablation, and locked-test evaluation pipeline."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.config import DEFAULT_SEED, TARGET_COL, get_artifacts_dir
from src.inference import load_residual_predictor
from src.models import PlainMLP, ResidualMLP
from src.utils import get_environment_info, json_dump, json_load, safe_read_csv, set_seed


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute MAE, RMSE, MedAE, R2, and mean residual bias in Kelvin."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return {"n_samples": 0, "mae": None, "rmse": None, "medae": None, "r2": None, "mean_bias": None}
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    medae = float(median_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if n >= 2 and np.std(y_true) > 0 else None
    mean_bias = float(np.mean(y_pred - y_true))
    return {
        "n_samples": int(n),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "medae": round(medae, 4),
        "r2": round(r2, 4) if r2 is not None else None,
        "mean_bias": round(mean_bias, 4),
    }


def make_loss_fn(loss_name: str, delta: float = 5.0) -> nn.Module:
    """Instantiate PyTorch regression loss."""
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "huber":
        return nn.HuberLoss(delta=delta)
    raise ValueError(f"Unsupported loss: {loss_name}")


def train_single_neural_run(
    run_cfg: dict[str, Any],
    x_train_s: np.ndarray,
    y_train: np.ndarray,
    x_val_s: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Train one neural configuration with early stopping on validation MAE."""
    set_seed(seed)
    t0 = time.perf_counter()

    model_type = run_cfg["model_type"]
    in_features = x_train_s.shape[1]
    hidden_dim = int(run_cfg["hidden_dim"])
    depth = int(run_cfg["depth"])
    dropout = float(run_cfg["dropout"])
    lr = float(run_cfg["lr"])
    weight_decay = float(run_cfg.get("weight_decay", 1e-4))
    batch_size = int(run_cfg.get("batch_size", 256))
    max_epochs = int(run_cfg.get("max_epochs", 120))
    patience = int(run_cfg.get("patience", 20))
    loss_name = str(run_cfg["loss_name"])
    huber_delta = float(run_cfg.get("huber_delta", 5.0))

    if model_type == "ResidualMLP":
        model: nn.Module = ResidualMLP(
            in_features=in_features,
            hidden_dim=hidden_dim,
            num_blocks=depth,
            dropout=dropout,
        )
    elif model_type == "PlainMLP":
        model = PlainMLP(
            in_features=in_features,
            hidden_dim=hidden_dim,
            num_layers=depth,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    x_train_t = torch.tensor(x_train_s, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    n_train = len(x_train_t)
    generator = torch.Generator(device=device).manual_seed(seed)

    x_val_t = torch.tensor(x_val_s, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    criterion = make_loss_fn(loss_name, delta=huber_delta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.02)

    best_val_mae = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses: list[float] = []
        perm = torch.randperm(n_train, generator=generator, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train_t[idx]
            yb = y_train_t[idx]
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_raw = model(x_val_t)
            val_loss = float(criterion(val_raw, y_val_t).item())
            val_pred = np.clip(val_raw.detach().cpu().numpy().astype(np.float64), 0.0, None)

        val_metrics = compute_regression_metrics(y_val, val_pred)
        val_mae = float(val_metrics["mae"])

        history.append(
            {
                "run_id": run_cfg["run_id"],
                "model_type": model_type,
                "loss_name": loss_name,
                "epoch": epoch,
                "train_loss": round(float(np.mean(train_losses)), 5),
                "val_loss": round(val_loss, 5),
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "val_medae": val_metrics["medae"],
                "val_r2": val_metrics["r2"],
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            }
        )

        if val_mae < best_val_mae - 1e-5:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    duration_sec = round(time.perf_counter() - t0, 2)
    model.load_state_dict(best_state)
    model.eval()

    arch_meta = {
        "model_type": model_type,
        "in_features": in_features,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
    }
    if model_type == "ResidualMLP":
        arch_meta["num_blocks"] = depth
    else:
        arch_meta["num_layers"] = depth

    return {
        "run_id": run_cfg["run_id"],
        "config": run_cfg,
        "architecture": arch_meta,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_val_mae": best_val_mae,
        "duration_sec": duration_sec,
        "state_dict": best_state,
        "model": model,
        "history": history,
    }


def predict_neural(model: nn.Module, x_scaled: np.ndarray, device: torch.device) -> np.ndarray:
    """Predict with a PyTorch model and enforce physical non-negative Kelvin floor."""
    model.eval()
    x_t = torch.tensor(x_scaled, dtype=torch.float32, device=device)
    with torch.no_grad():
        preds = model(x_t).detach().cpu().numpy().astype(np.float64)
    return np.clip(preds, 0.0, None)


def run_training_and_evaluation(smoke: bool = False, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run full baseline + neural training, validation selection, and locked test evaluation."""
    set_seed(seed)
    artifacts_dir = get_artifacts_dir(smoke=smoke)
    processed_dir = artifacts_dir / "processed"
    models_dir = artifacts_dir / "models"
    metrics_dir = artifacts_dir / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    schema = json_load(processed_dir / "feature_schema.json")
    feature_cols: list[str] = schema["feature_names"]

    train_df = safe_read_csv(processed_dir / "train.csv")
    val_df = safe_read_csv(processed_dir / "val.csv")
    test_df = safe_read_csv(processed_dir / "test.csv")

    x_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.float64)
    x_val = val_df[feature_cols].to_numpy(dtype=np.float64)
    y_val = val_df[TARGET_COL].to_numpy(dtype=np.float64)
    x_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.float64)

    # Fit StandardScaler ONLY on train partition
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_val_s = scaler.transform(x_val)
    x_test_s = scaler.transform(x_test)
    joblib.dump(scaler, models_dir / "scaler.joblib")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_eval] smoke={smoke} | device={device} | train={len(train_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)

    # ------------------------------------------------------------------
    # 1. Baselines
    # ------------------------------------------------------------------
    trained_baselines: dict[str, dict[str, Any]] = {}

    # 1a. Global Median
    t0 = time.perf_counter()
    median_model = DummyRegressor(strategy="median")
    median_model.fit(x_train_s, y_train)
    joblib.dump(median_model, models_dir / "baseline_median.joblib")
    trained_baselines["Median Baseline"] = {
        "model": median_model,
        "params": {"strategy": "median"},
        "duration_sec": round(time.perf_counter() - t0, 3),
    }

    # 1b. Ridge (tune alpha on val MAE)
    t0 = time.perf_counter()
    best_ridge = None
    best_ridge_alpha = 1.0
    best_ridge_val_mae = float("inf")
    ridge_alphas = [0.1, 1.0, 10.0, 100.0, 500.0]
    for alpha in ridge_alphas:
        cand = Ridge(alpha=alpha)
        cand.fit(x_train_s, y_train)
        val_pred = np.clip(cand.predict(x_val_s), 0.0, None)
        mae = float(mean_absolute_error(y_val, val_pred))
        if mae < best_ridge_val_mae:
            best_ridge_val_mae = mae
            best_ridge = cand
            best_ridge_alpha = alpha
    joblib.dump(best_ridge, models_dir / "baseline_ridge.joblib")
    trained_baselines["Ridge"] = {
        "model": best_ridge,
        "params": {"alpha": best_ridge_alpha, "tuned_on": "val_mae"},
        "duration_sec": round(time.perf_counter() - t0, 3),
    }

    # 1c. Gradient Boosting (HistGradientBoostingRegressor tuned on val MAE)
    t0 = time.perf_counter()
    gbdt_grid = (
        [{"loss": "absolute_error", "max_leaf_nodes": 31, "max_iter": 100}]
        if smoke
        else [
            {"loss": "squared_error", "max_leaf_nodes": 31, "max_iter": 500},
            {"loss": "squared_error", "max_leaf_nodes": 63, "max_iter": 500},
            {"loss": "absolute_error", "max_leaf_nodes": 31, "max_iter": 500},
            {"loss": "absolute_error", "max_leaf_nodes": 63, "max_iter": 500},
        ]
    )
    best_gbdt = None
    best_gbdt_cfg: dict[str, Any] = {}
    best_gbdt_val_mae = float("inf")
    for cfg in gbdt_grid:
        cand = HistGradientBoostingRegressor(
            loss=cfg["loss"],
            max_iter=cfg["max_iter"],
            learning_rate=0.05,
            max_leaf_nodes=cfg["max_leaf_nodes"],
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
        cand.fit(x_train_s, y_train)
        val_pred = np.clip(cand.predict(x_val_s), 0.0, None)
        mae = float(mean_absolute_error(y_val, val_pred))
        if mae < best_gbdt_val_mae:
            best_gbdt_val_mae = mae
            best_gbdt = cand
            best_gbdt_cfg = dict(cfg)
    joblib.dump(best_gbdt, models_dir / "baseline_gbdt.joblib")
    trained_baselines["Gradient Boosting"] = {
        "model": best_gbdt,
        "params": {**best_gbdt_cfg, "learning_rate": 0.05, "l2_regularization": 1.0, "tuned_on": "val_mae"},
        "duration_sec": round(time.perf_counter() - t0, 3),
    }

    # ------------------------------------------------------------------
    # 2. Neural Models: Plain MLP vs Residual MLP + Huber vs MSE
    # ------------------------------------------------------------------
    if smoke:
        neural_grid = [
            {
                "run_id": "PlainMLP_Huber_d0.15",
                "model_type": "PlainMLP",
                "loss_name": "huber",
                "huber_delta": 5.0,
                "hidden_dim": 64,
                "depth": 2,
                "dropout": 0.15,
                "lr": 1e-3,
                "max_epochs": 15,
                "patience": 8,
                "batch_size": 64,
            },
            {
                "run_id": "ResMLP_MSE_d0.15",
                "model_type": "ResidualMLP",
                "loss_name": "mse",
                "hidden_dim": 64,
                "depth": 2,
                "dropout": 0.15,
                "lr": 1e-3,
                "max_epochs": 15,
                "patience": 8,
                "batch_size": 64,
            },
            {
                "run_id": "ResMLP_Huber_d0.15",
                "model_type": "ResidualMLP",
                "loss_name": "huber",
                "huber_delta": 5.0,
                "hidden_dim": 64,
                "depth": 2,
                "dropout": 0.15,
                "lr": 1e-3,
                "max_epochs": 15,
                "patience": 8,
                "batch_size": 64,
            },
        ]
    else:
        neural_grid = [
            {
                "run_id": "PlainMLP_MSE_h256_d0.15",
                "model_type": "PlainMLP",
                "loss_name": "mse",
                "hidden_dim": 256,
                "depth": 4,
                "dropout": 0.15,
                "lr": 1e-3,
                "max_epochs": 140,
                "patience": 22,
                "batch_size": 256,
            },
            {
                "run_id": "PlainMLP_Huber5_h256_d0.15",
                "model_type": "PlainMLP",
                "loss_name": "huber",
                "huber_delta": 5.0,
                "hidden_dim": 256,
                "depth": 4,
                "dropout": 0.15,
                "lr": 1e-3,
                "max_epochs": 140,
                "patience": 22,
                "batch_size": 256,
            },
            {
                "run_id": "ResMLP_MSE_h256_d0.15",
                "model_type": "ResidualMLP",
                "loss_name": "mse",
                "hidden_dim": 256,
                "depth": 4,
                "dropout": 0.15,
                "lr": 1e-3,
                "max_epochs": 140,
                "patience": 22,
                "batch_size": 256,
            },
            {
                "run_id": "ResMLP_Huber5_h256_d0.10",
                "model_type": "ResidualMLP",
                "loss_name": "huber",
                "huber_delta": 5.0,
                "hidden_dim": 256,
                "depth": 4,
                "dropout": 0.10,
                "lr": 1e-3,
                "max_epochs": 140,
                "patience": 22,
                "batch_size": 256,
            },
            {
                "run_id": "ResMLP_Huber5_h256_d0.15",
                "model_type": "ResidualMLP",
                "loss_name": "huber",
                "huber_delta": 5.0,
                "hidden_dim": 256,
                "depth": 4,
                "dropout": 0.15,
                "lr": 1e-3,
                "max_epochs": 140,
                "patience": 22,
                "batch_size": 256,
            },
            {
                "run_id": "ResMLP_Huber5_h256_d0.25",
                "model_type": "ResidualMLP",
                "loss_name": "huber",
                "huber_delta": 5.0,
                "hidden_dim": 256,
                "depth": 4,
                "dropout": 0.25,
                "lr": 1e-3,
                "max_epochs": 140,
                "patience": 22,
                "batch_size": 256,
            },
            {
                "run_id": "ResMLP_Huber10_h384_d0.15",
                "model_type": "ResidualMLP",
                "loss_name": "huber",
                "huber_delta": 10.0,
                "hidden_dim": 384,
                "depth": 4,
                "dropout": 0.15,
                "lr": 8e-4,
                "max_epochs": 140,
                "patience": 22,
                "batch_size": 256,
            },
        ]

    neural_results: list[dict[str, Any]] = []
    all_histories: list[dict[str, Any]] = []
    for cfg in neural_grid:
        res = train_single_neural_run(
            run_cfg=cfg,
            x_train_s=x_train_s,
            y_train=y_train,
            x_val_s=x_val_s,
            y_val=y_val,
            device=device,
            seed=seed,
        )
        neural_results.append(res)
        all_histories.extend(res["history"])
        print(
            f"  [neural] {cfg['run_id']:28s} | best_epoch={res['best_epoch']:3d}/{res['epochs_ran']:3d} "
            f"| val_mae={res['best_val_mae']:.4f} K | time={res['duration_sec']:.2f}s",
            flush=True,
        )

    pd.DataFrame(all_histories).to_csv(metrics_dir / "training_history.csv", index=False, encoding="utf-8")

    # Select best ResidualMLP and best PlainMLP strictly by validation MAE
    res_runs = [r for r in neural_results if r["architecture"]["model_type"] == "ResidualMLP"]
    plain_runs = [r for r in neural_results if r["architecture"]["model_type"] == "PlainMLP"]
    best_res_run = min(res_runs, key=lambda r: r["best_val_mae"])
    best_plain_run = min(plain_runs, key=lambda r: r["best_val_mae"])

    # Save ablation table (with val + test metrics for transparency)
    ablation_rows: list[dict[str, Any]] = []
    for r in neural_results:
        vp = predict_neural(r["model"], x_val_s, device)
        tp = predict_neural(r["model"], x_test_s, device)
        vm = compute_regression_metrics(y_val, vp)
        tm = compute_regression_metrics(y_test, tp)
        ablation_rows.append(
            {
                "run_id": r["run_id"],
                "model_type": r["architecture"]["model_type"],
                "loss_name": r["config"]["loss_name"],
                "huber_delta": r["config"].get("huber_delta"),
                "hidden_dim": r["architecture"]["hidden_dim"],
                "depth": r["config"]["depth"],
                "dropout": r["architecture"]["dropout"],
                "lr": r["config"]["lr"],
                "n_params": r["n_params"],
                "best_epoch": r["best_epoch"],
                "epochs_ran": r["epochs_ran"],
                "duration_sec": r["duration_sec"],
                "val_mae": vm["mae"],
                "val_rmse": vm["rmse"],
                "val_medae": vm["medae"],
                "val_r2": vm["r2"],
                "test_mae": tm["mae"],
                "test_rmse": tm["rmse"],
                "test_medae": tm["medae"],
                "test_r2": tm["r2"],
                "is_selected_residual": r["run_id"] == best_res_run["run_id"],
            }
        )
    pd.DataFrame(ablation_rows).to_csv(metrics_dir / "neural_ablation.csv", index=False, encoding="utf-8")

    # Save checkpoints
    for filename, run_obj in (
        ("residual_mlp_best.pt", best_res_run),
        ("plain_mlp_best.pt", best_plain_run),
    ):
        torch.save(
            {
                "architecture": run_obj["architecture"],
                "state_dict": run_obj["state_dict"],
                "metadata": {
                    "run_id": run_obj["run_id"],
                    "seed": seed,
                    "best_epoch": run_obj["best_epoch"],
                    "best_val_mae": run_obj["best_val_mae"],
                    "n_params": run_obj["n_params"],
                    "config": run_obj["config"],
                    "duration_sec": run_obj["duration_sec"],
                },
            },
            models_dir / filename,
        )

    # ------------------------------------------------------------------
    # 3. Conformal Prediction Interval (calibrated ONLY on val)
    # ------------------------------------------------------------------
    res_val_pred = predict_neural(best_res_run["model"], x_val_s, device)
    res_test_pred = predict_neural(best_res_run["model"], x_test_s, device)
    abs_res_val = np.abs(y_val - res_val_pred)
    n_val = len(abs_res_val)
    alpha = 0.10
    q_level = min(1.0, float(np.ceil((n_val + 1) * (1.0 - alpha)) / n_val))
    q90 = float(np.quantile(abs_res_val, q_level))

    val_coverage = float(np.mean(abs_res_val <= q90))
    test_coverage = float(np.mean(np.abs(y_test - res_test_pred) <= q90))
    conformal_meta = {
        "method": "split_conformal_abs_residual",
        "calibrated_on": "val",
        "target_coverage": 0.90,
        "finite_sample_quantile_level": round(q_level, 6),
        "q90_abs_error_K": round(q90, 4),
        "nominal_half_width_K": round(q90, 4),
        "val_empirical_coverage": round(val_coverage, 4),
        "test_empirical_coverage": round(test_coverage, 4),
    }
    json_dump(conformal_meta, models_dir / "conformal_calibration.json")

    # ------------------------------------------------------------------
    # 4. Evaluate All 5 Main Models on Train, Val, Test + Segments
    # ------------------------------------------------------------------
    model_predictors: dict[str, dict[str, np.ndarray]] = {}
    for name, info in trained_baselines.items():
        m = info["model"]
        model_predictors[name] = {
            "train": np.clip(m.predict(x_train_s), 0.0, None),
            "val": np.clip(m.predict(x_val_s), 0.0, None),
            "test": np.clip(m.predict(x_test_s), 0.0, None),
        }

    model_predictors["Plain MLP"] = {
        "train": predict_neural(best_plain_run["model"], x_train_s, device),
        "val": predict_neural(best_plain_run["model"], x_val_s, device),
        "test": predict_neural(best_plain_run["model"], x_test_s, device),
    }
    model_predictors["Residual MLP"] = {
        "train": predict_neural(best_res_run["model"], x_train_s, device),
        "val": res_val_pred,
        "test": res_test_pred,
    }

    overall_rows: list[dict[str, Any]] = []
    split_targets = {"train": y_train, "val": y_val, "test": y_test}
    for model_name, preds_by_split in model_predictors.items():
        for split_name in ("train", "val", "test"):
            metrics = compute_regression_metrics(split_targets[split_name], preds_by_split[split_name])
            overall_rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    **metrics,
                }
            )
    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(metrics_dir / "metrics_overall.csv", index=False, encoding="utf-8")

    # Segmented test metrics
    test_meta = test_df[
        [
            "row_index",
            "material",
            "element_set",
            "group_id",
            "group_size",
            "group_support_bucket",
            "number_of_elements",
            "temp_regime",
            TARGET_COL,
        ]
    ].copy()
    test_meta["num_elements_bucket"] = np.where(
        test_meta["number_of_elements"] >= 7, "7+", test_meta["number_of_elements"].astype(str)
    )

    segmented_rows: list[dict[str, Any]] = []
    segment_specs = [
        ("temp_regime", "temp_regime"),
        ("number_of_elements", "num_elements_bucket"),
        ("group_support", "group_support_bucket"),
    ]
    for model_name, preds_by_split in model_predictors.items():
        y_p = preds_by_split["test"]
        for seg_type, col_name in segment_specs:
            for seg_val in sorted(test_meta[col_name].unique(), key=str):
                mask = (test_meta[col_name] == seg_val).to_numpy()
                m = compute_regression_metrics(y_test[mask], y_p[mask])
                segmented_rows.append(
                    {
                        "model": model_name,
                        "segment_type": seg_type,
                        "segment_value": str(seg_val),
                        **m,
                    }
                )
    pd.DataFrame(segmented_rows).to_csv(metrics_dir / "metrics_segmented.csv", index=False, encoding="utf-8")

    # Build test_predictions.csv
    pred_df = test_meta.copy()
    col_map = {
        "Median Baseline": "pred_median",
        "Ridge": "pred_ridge",
        "Gradient Boosting": "pred_gbdt",
        "Plain MLP": "pred_plain_mlp",
        "Residual MLP": "pred_residual_mlp",
    }
    for model_name, col_key in col_map.items():
        pred_df[col_key] = np.round(model_predictors[model_name]["test"], 4)

    pred_df["residual_mlp_error"] = np.round(pred_df["pred_residual_mlp"] - pred_df[TARGET_COL], 4)
    pred_df["residual_mlp_abs_error"] = np.round(np.abs(pred_df["residual_mlp_error"]), 4)
    pred_df["gbdt_abs_error"] = np.round(np.abs(pred_df["pred_gbdt"] - pred_df[TARGET_COL]), 4)
    pred_df["interval_90_low_K"] = np.round(np.clip(pred_df["pred_residual_mlp"] - q90, 0.0, None), 4)
    pred_df["interval_90_high_K"] = np.round(pred_df["pred_residual_mlp"] + q90, 4)
    pred_df["covered_90"] = (
        (pred_df[TARGET_COL] >= pred_df["interval_90_low_K"])
        & (pred_df[TARGET_COL] <= pred_df["interval_90_high_K"])
    )
    pred_df.to_csv(metrics_dir / "test_predictions.csv", index=False, encoding="utf-8")

    # Verify saved checkpoint reproduces test predictions via inference pipeline
    loaded_predictor = load_residual_predictor(smoke=smoke)
    reloaded_out = loaded_predictor.predict_df(test_df[feature_cols])
    max_reload_diff = float(np.max(np.abs(reloaded_out["predicted_critical_temp_K"].to_numpy() - res_test_pred)))

    # Identify overall winner on test MAE & whether Residual MLP beats baselines
    test_overall = overall_df[overall_df["split"] == "test"].sort_values("mae")
    best_overall_model = str(test_overall.iloc[0]["model"])
    res_test_metrics = test_overall[test_overall["model"] == "Residual MLP"].iloc[0].to_dict()
    gbdt_test_metrics = test_overall[test_overall["model"] == "Gradient Boosting"].iloc[0].to_dict()

    experiment_summary = {
        "project": "Residual Regression for Superconductor Temperatures",
        "smoke_mode": smoke,
        "seed": seed,
        "device_used": str(device),
        "environment": get_environment_info(),
        "baselines": {
            name: {"params": info["params"], "duration_sec": info["duration_sec"]}
            for name, info in trained_baselines.items()
        },
        "selected_plain_mlp": {
            "run_id": best_plain_run["run_id"],
            "architecture": best_plain_run["architecture"],
            "config": best_plain_run["config"],
            "n_params": best_plain_run["n_params"],
            "best_epoch": best_plain_run["best_epoch"],
            "best_val_mae": best_plain_run["best_val_mae"],
            "duration_sec": best_plain_run["duration_sec"],
        },
        "selected_residual_mlp": {
            "run_id": best_res_run["run_id"],
            "architecture": best_res_run["architecture"],
            "config": best_res_run["config"],
            "n_params": best_res_run["n_params"],
            "best_epoch": best_res_run["best_epoch"],
            "best_val_mae": best_res_run["best_val_mae"],
            "duration_sec": best_res_run["duration_sec"],
        },
        "conformal_calibration": conformal_meta,
        "best_overall_test_model_by_mae": best_overall_model,
        "residual_mlp_vs_gbdt_test_mae_diff_K": round(
            float(res_test_metrics["mae"]) - float(gbdt_test_metrics["mae"]), 4
        ),
        "checkpoint_reload_max_diff_K": max_reload_diff,
        "test_leaderboard": test_overall.to_dict(orient="records"),
    }
    json_dump(experiment_summary, metrics_dir / "experiment_summary.json")
    return experiment_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baselines and Residual MLP models.")
    parser.add_argument("--smoke", action="store_true", help="Run fast isolated smoke training.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    args = parser.parse_args()
    summary = run_training_and_evaluation(smoke=args.smoke, seed=args.seed)
    print(f"[train_eval] Done! Best test model by MAE: {summary['best_overall_test_model_by_mae']}")
    for row in summary["test_leaderboard"]:
        print(
            f"  - {row['model']:18s}: MAE={row['mae']:.4f} K | RMSE={row['rmse']:.4f} K "
            f"| MedAE={row['medae']:.4f} K | R2={row['r2']:.4f}"
        )
    print(f"  - Checkpoint reload max diff: {summary['checkpoint_reload_max_diff_K']:.2e} K")


if __name__ == "__main__":
    main()

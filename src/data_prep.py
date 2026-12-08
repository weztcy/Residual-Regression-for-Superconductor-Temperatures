"""Dataset audit, correspondence checks, anti-leakage grouping, EDA, and 70/15/15 split."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ATOMIC_MASSES,
    DEFAULT_SEED,
    ELEMENT_COLS,
    EXPECTED_SHA256,
    MATERIAL_COL,
    TARGET_COL,
    TRAIN_CSV_PATH,
    UNIQUE_M_CSV_PATH,
    get_artifacts_dir,
)
from src.utils import (
    assign_group_support_bucket,
    assign_temp_regime,
    get_environment_info,
    json_dump,
    safe_read_csv,
    set_seed,
    sha256_file,
)


class UnionFind:
    """Disjoint-set data structure for leak-free group merging."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def compute_feature_hashes(df_features: pd.DataFrame) -> list[str]:
    """Compute deterministic SHA-256 hash per row over the 81 numeric features."""
    arr = np.round(df_features.to_numpy(dtype=np.float64), 10)
    hashes: list[str] = []
    for row in arr:
        hashes.append(hashlib.sha256(row.tobytes()).hexdigest()[:16])
    return hashes


def verify_dataset_correspondence(
    train_df: pd.DataFrame, unique_df: pd.DataFrame
) -> dict[str, Any]:
    """Verify row count, target equality, element count, and atomic-mass aggregates."""
    n_train = len(train_df)
    n_unique = len(unique_df)
    row_count_match = n_train == n_unique

    missing_elem_cols = [c for c in ELEMENT_COLS if c not in unique_df.columns]
    if missing_elem_cols:
        raise ValueError(f"Missing element columns in unique_m.csv: {missing_elem_cols}")
    if TARGET_COL not in train_df.columns or TARGET_COL not in unique_df.columns:
        raise ValueError(f"Missing target column '{TARGET_COL}' in dataset CSVs.")
    if MATERIAL_COL not in unique_df.columns:
        raise ValueError(f"Missing material column '{MATERIAL_COL}' in unique_m.csv.")

    target_diff = np.abs(
        train_df[TARGET_COL].to_numpy(dtype=np.float64)
        - unique_df[TARGET_COL].to_numpy(dtype=np.float64)
    )
    max_target_diff = float(np.max(target_diff))
    target_equal = bool(np.all(target_diff <= 1e-9))

    elem_matrix = unique_df[ELEMENT_COLS].to_numpy(dtype=np.float64)
    pos_mask = elem_matrix > 0
    computed_num_elements = pos_mask.sum(axis=1).astype(int)
    declared_num_elements = train_df["number_of_elements"].to_numpy(dtype=int)
    num_elements_mismatch = int(np.sum(computed_num_elements != declared_num_elements))

    # Aggregate feature check: mean_atomic_mass, wtd_mean_atomic_mass, range_atomic_mass
    masses = np.array([ATOMIC_MASSES[el] for el in ELEMENT_COLS], dtype=np.float64)
    pos_counts = np.maximum(pos_mask.sum(axis=1), 1)
    comp_mean_mass = (pos_mask @ masses) / pos_counts

    stoich_sum = np.maximum(elem_matrix.sum(axis=1), 1e-12)
    comp_wtd_mean_mass = (elem_matrix @ masses) / stoich_sum

    comp_range_mass = np.zeros(n_train, dtype=np.float64)
    for i in range(n_train):
        row_masses = masses[pos_mask[i]]
        if len(row_masses) > 0:
            comp_range_mass[i] = float(row_masses.max() - row_masses.min())

    mean_mass_diff = np.abs(train_df["mean_atomic_mass"].to_numpy(dtype=np.float64) - comp_mean_mass)
    wtd_mass_diff = np.abs(
        train_df["wtd_mean_atomic_mass"].to_numpy(dtype=np.float64) - comp_wtd_mean_mass
    )
    range_mass_diff = np.abs(
        train_df["range_atomic_mass"].to_numpy(dtype=np.float64) - comp_range_mass
    )

    correspondence_passed = (
        row_count_match
        and target_equal
        and num_elements_mismatch == 0
        and float(np.max(mean_mass_diff)) < 0.2
        and float(np.max(wtd_mass_diff)) < 0.2
        and float(np.max(range_mass_diff)) < 0.2
    )

    return {
        "row_count_train": n_train,
        "row_count_unique_m": n_unique,
        "row_count_match": row_count_match,
        "target_equal_per_index": target_equal,
        "max_target_abs_diff": max_target_diff,
        "number_of_elements_mismatch_count": num_elements_mismatch,
        "mean_atomic_mass_max_abs_diff": float(np.max(mean_mass_diff)),
        "mean_atomic_mass_median_abs_diff": float(np.median(mean_mass_diff)),
        "wtd_mean_atomic_mass_max_abs_diff": float(np.max(wtd_mass_diff)),
        "range_atomic_mass_max_abs_diff": float(np.max(range_mass_diff)),
        "correspondence_passed": correspondence_passed,
    }


def build_element_signatures(unique_df: pd.DataFrame) -> list[str]:
    """Create canonical sorted element-set key for each row based on positive stoichiometry."""
    elem_matrix = unique_df[ELEMENT_COLS].to_numpy(dtype=np.float64)
    sigs: list[str] = []
    for row in elem_matrix:
        active = [ELEMENT_COLS[j] for j in np.flatnonzero(row > 0)]
        sigs.append("|".join(active) if active else "EMPTY")
    return sigs


def build_leak_free_groups(
    element_sigs: list[str],
    materials: list[str],
    feature_hashes: list[str],
    correspondence_passed: bool,
) -> tuple[list[str], dict[str, Any]]:
    """Build connected-component groups so element sets, formulas, and features never cross splits."""
    n = len(feature_hashes)
    uf = UnionFind(n)

    def union_by_key(keys: list[str]) -> int:
        seen: dict[str, int] = {}
        merges = 0
        for idx, k in enumerate(keys):
            if k in seen:
                if uf.find(idx) != uf.find(seen[k]):
                    uf.union(idx, seen[k])
                    merges += 1
            else:
                seen[k] = idx
        return merges

    if correspondence_passed:
        elem_merges = union_by_key(element_sigs)
        mat_merges = union_by_key(materials)
        hash_merges = union_by_key(feature_hashes)
    else:
        elem_merges = 0
        mat_merges = 0
        hash_merges = union_by_key(feature_hashes)

    roots = [uf.find(i) for i in range(n)]
    # Map each root to deterministic group_id ordered by canonical element_sig & first index
    root_to_gid: dict[int, str] = {}
    unique_roots = sorted(set(roots))
    for gid_idx, r in enumerate(unique_roots):
        root_to_gid[r] = f"GRP-{gid_idx:04d}"

    group_ids = [root_to_gid[r] for r in roots]
    stats = {
        "grouping_strategy": (
            "element_set + identical_material + feature_hash (UnionFind)"
            if correspondence_passed
            else "feature_hash_only_fallback"
        ),
        "unique_element_sets": len(set(element_sigs)),
        "unique_materials": len(set(materials)),
        "unique_feature_hashes": len(set(feature_hashes)),
        "final_connected_groups": len(unique_roots),
        "extra_merges_from_material": mat_merges,
        "extra_merges_from_feature_hash": hash_merges,
        "element_merges": elem_merges,
    }
    return group_ids, stats


def audit_duplicates_and_conflicts(df: pd.DataFrame) -> dict[str, Any]:
    """Audit identical formulas, identical 81-feature vectors, and target spread."""
    mat_groups = df.groupby("material")["critical_temp"]
    mat_counts = mat_groups.size()
    repeated_mats = mat_counts[mat_counts > 1]
    mat_ranges = mat_groups.max() - mat_groups.min()
    conflicting_mats = mat_ranges[mat_ranges > 1e-6]

    hash_groups = df.groupby("feature_hash")["critical_temp"]
    hash_counts = hash_groups.size()
    repeated_hashes = hash_counts[hash_counts > 1]
    hash_ranges = hash_groups.max() - hash_groups.min()
    conflicting_hashes = hash_ranges[hash_ranges > 1e-6]

    top_conflicts = []
    for mat_name, spread in conflicting_mats.sort_values(ascending=False).head(10).items():
        sub = df[df["material"] == mat_name]
        top_conflicts.append(
            {
                "material": str(mat_name),
                "count": int(len(sub)),
                "min_temp_K": float(sub["critical_temp"].min()),
                "max_temp_K": float(sub["critical_temp"].max()),
                "spread_K": float(spread),
                "group_id": str(sub["group_id"].iloc[0]),
            }
        )

    return {
        "duplicate_material_formulas": int(len(repeated_mats)),
        "duplicate_material_extra_rows": int((repeated_mats - 1).sum()),
        "conflicting_temp_materials": int(len(conflicting_mats)),
        "max_material_temp_spread_K": float(conflicting_mats.max()) if len(conflicting_mats) else 0.0,
        "median_material_temp_spread_K": float(conflicting_mats.median()) if len(conflicting_mats) else 0.0,
        "duplicate_feature_hashes": int(len(repeated_hashes)),
        "duplicate_feature_hash_extra_rows": int((repeated_hashes - 1).sum()),
        "conflicting_temp_feature_hashes": int(len(conflicting_hashes)),
        "max_feature_hash_temp_spread_K": float(conflicting_hashes.max()) if len(conflicting_hashes) else 0.0,
        "top_material_conflicts": top_conflicts,
    }


def assign_balanced_group_splits(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> pd.Series:
    """Assign groups deterministically into train/val/test (~70/15/15) stratified by group median target."""
    rng = np.random.default_rng(seed)
    grp_stats = (
        df.groupby("group_id", sort=True)
        .agg(
            n_rows=("critical_temp", "size"),
            med_temp=("critical_temp", "median"),
        )
        .reset_index()
    )

    n_bins = min(10, max(1, len(grp_stats) // 6))
    if n_bins > 1:
        grp_stats["temp_bin"] = pd.qcut(
            grp_stats["med_temp"], q=n_bins, labels=False, duplicates="drop"
        )
    else:
        grp_stats["temp_bin"] = 0

    # Add deterministic jitter for tie-breaking, then process large groups first inside each temp bin
    grp_stats["jitter"] = rng.random(len(grp_stats))
    grp_stats = grp_stats.sort_values(
        by=["temp_bin", "n_rows", "jitter"], ascending=[True, False, True]
    ).reset_index(drop=True)

    split_names = ["train", "val", "test"]
    target_ratios = {"train": ratios[0], "val": ratios[1], "test": ratios[2]}
    counts = {"train": 0, "val": 0, "test": 0}
    group_counts = {"train": 0, "val": 0, "test": 0}
    grp_to_split: dict[str, str] = {}

    for _, row in grp_stats.iterrows():
        gid = str(row["group_id"])
        n_rows = int(row["n_rows"])
        # Choose split with minimum normalized fill ratio (counts[s] / target_ratios[s])
        best_split = min(
            split_names,
            key=lambda s: (counts[s] / target_ratios[s], group_counts[s] / target_ratios[s]),
        )
        grp_to_split[gid] = best_split
        counts[best_split] += n_rows
        group_counts[best_split] += 1

    return df["group_id"].map(grp_to_split)


def verify_no_split_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Verify zero overlap across splits for group_id, element_set, material, and feature_hash."""
    checks: dict[str, int] = {}
    for col in ("group_id", "element_set", "material", "feature_hash"):
        split_counts = df.groupby(col)["split"].nunique()
        checks[f"{col}_cross_split_count"] = int((split_counts > 1).sum())
    checks["leakage_free"] = bool(all(v == 0 for v in checks.values()))
    return checks


def compute_eda_summary(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Compute pre-training EDA summary on dataset size, nulls, target distribution, and splits."""
    missing_per_col = df[feature_cols + [TARGET_COL]].isna().sum()
    non_finite_count = int(
        (~np.isfinite(df[feature_cols + [TARGET_COL]].to_numpy(dtype=np.float64))).sum()
    )

    target = df[TARGET_COL]
    split_profiles: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        t = sub[TARGET_COL]
        split_profiles[split_name] = {
            "n_rows": int(len(sub)),
            "row_share": round(float(len(sub) / len(df)), 4),
            "n_groups": int(sub["group_id"].nunique()),
            "group_share": round(float(sub["group_id"].nunique() / df["group_id"].nunique()), 4),
            "n_unique_materials": int(sub["material"].nunique()),
            "target_mean_K": round(float(t.mean()), 4),
            "target_std_K": round(float(t.std()), 4),
            "target_median_K": round(float(t.median()), 4),
            "target_q25_K": round(float(t.quantile(0.25)), 4),
            "target_q75_K": round(float(t.quantile(0.75)), 4),
            "target_min_K": round(float(t.min()), 4),
            "target_max_K": round(float(t.max()), 4),
            "num_elements_distribution": {
                str(k): int(v)
                for k, v in sub["number_of_elements"].value_counts().sort_index().items()
            },
            "temp_regime_distribution": {
                str(k): int(v)
                for k, v in sub["temp_regime"].value_counts().items()
            },
        }

    # Feature variability check (using train split only for stats)
    train_sub = df[df["split"] == "train"]
    zero_var_features = [c for c in feature_cols if float(train_sub[c].std()) == 0.0]

    return {
        "total_rows": int(len(df)),
        "num_features": len(feature_cols),
        "missing_values_total": int(missing_per_col.sum()),
        "non_finite_values_total": non_finite_count,
        "zero_variance_train_features": zero_var_features,
        "overall_target_stats": {
            "mean_K": round(float(target.mean()), 4),
            "std_K": round(float(target.std()), 4),
            "median_K": round(float(target.median()), 4),
            "min_K": round(float(target.min()), 4),
            "max_K": round(float(target.max()), 4),
            "q05_K": round(float(target.quantile(0.05)), 4),
            "q25_K": round(float(target.quantile(0.25)), 4),
            "q75_K": round(float(target.quantile(0.75)), 4),
            "q95_K": round(float(target.quantile(0.95)), 4),
            "skewness": round(float(target.skew()), 4),
        },
        "split_profiles": split_profiles,
    }


def select_demo_examples(df: pd.DataFrame, feature_cols: list[str], n_examples: int = 8) -> list[dict[str, Any]]:
    """Select curated material examples from test/val across temperature regimes."""
    pool = df[df["split"].isin(["test", "val"])].copy()
    examples: list[dict[str, Any]] = []
    # Pick up to 2 per regime from test first
    for regime_name in [
        "< 10 K (Low-Tc)",
        "10–30 K (Conventional)",
        "30–77 K (Intermediate)",
        ">= 77 K (High-Tc / LN2)",
    ]:
        sub = pool[(pool["temp_regime"] == regime_name) & (pool["split"] == "test")]
        if sub.empty:
            sub = pool[pool["temp_regime"] == regime_name]
        if sub.empty:
            continue
        # Pick median-ish and high-element-diversity representatives
        sub = sub.sort_values("critical_temp")
        picks = [sub.iloc[len(sub) // 3]]
        if len(sub) > 1:
            picks.append(sub.iloc[(2 * len(sub)) // 3])
        for row in picks:
            examples.append(
                {
                    "label": f"{row['material']} ({row['critical_temp']:.2f} K | {row['split']})",
                    "row_index": int(row["row_index"]),
                    "material": str(row["material"]),
                    "element_set": str(row["element_set"]),
                    "group_id": str(row["group_id"]),
                    "split": str(row["split"]),
                    "critical_temp": float(row["critical_temp"]),
                    "number_of_elements": int(row["number_of_elements"]),
                    "features": {c: float(row[c]) for c in feature_cols},
                }
            )
            if len(examples) >= n_examples:
                return examples
    return examples


def run_data_preparation(smoke: bool = False, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Execute full data audit, SHA-256 verification, group split, and artifact export."""
    set_seed(seed)
    artifacts_dir = get_artifacts_dir(smoke=smoke)
    processed_dir = artifacts_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. SHA-256 verification
    actual_hashes = {
        "train.csv": sha256_file(TRAIN_CSV_PATH),
        "unique_m.csv": sha256_file(UNIQUE_M_CSV_PATH),
    }
    hash_verification = {
        name: {
            "expected_sha256": EXPECTED_SHA256[name],
            "actual_sha256": actual_hashes[name],
            "matched": actual_hashes[name] == EXPECTED_SHA256[name],
        }
        for name in ("train.csv", "unique_m.csv")
    }
    if not all(v["matched"] for v in hash_verification.values()):
        raise ValueError(f"SHA-256 mismatch detected: {hash_verification}")

    # 2. Safe UTF-8 loading
    train_raw = safe_read_csv(TRAIN_CSV_PATH)
    unique_raw = safe_read_csv(UNIQUE_M_CSV_PATH)
    feature_cols = [c for c in train_raw.columns if c != TARGET_COL]
    if len(feature_cols) != 81:
        raise ValueError(f"Expected 81 feature columns in train.csv, got {len(feature_cols)}")

    # 3. Correspondence verification before pairing
    correspondence = verify_dataset_correspondence(train_raw, unique_raw)

    # 4. Pair rows and build metadata columns (no temperature in features!)
    df = train_raw.copy()
    df.insert(0, "row_index", np.arange(len(df), dtype=int))
    df["material"] = unique_raw[MATERIAL_COL].astype(str)
    df["element_set"] = build_element_signatures(unique_raw)
    df["feature_hash"] = compute_feature_hashes(df[feature_cols])

    row_counts_log = [
        {"stage": "raw_loaded", "rows": int(len(df)), "note": "Loaded train.csv and unique_m.csv"}
    ]

    # Check non-finite values
    non_finite_mask = ~np.isfinite(df[feature_cols + [TARGET_COL]].to_numpy(dtype=np.float64)).all(axis=1)
    n_non_finite = int(non_finite_mask.sum())
    if n_non_finite > 0:
        df = df.loc[~non_finite_mask].reset_index(drop=True)
    row_counts_log.append(
        {
            "stage": "after_finite_check",
            "rows": int(len(df)),
            "note": f"Removed {n_non_finite} non-finite rows",
        }
    )

    # 5. Leak-free connected component groups
    group_ids, group_stats = build_leak_free_groups(
        df["element_set"].tolist(),
        df["material"].tolist(),
        df["feature_hash"].tolist(),
        correspondence["correspondence_passed"],
    )
    df["group_id"] = group_ids

    # Optional smoke subsampling (keeps complete groups, separated under artifacts/smoke/)
    if smoke:
        rng = np.random.default_rng(seed)
        grp_counts = df["group_id"].value_counts()
        # Pick 75 groups with moderate sizes (2 to 30 rows) so smoke split has all 3 splits well-populated
        candidate_gids = grp_counts[(grp_counts >= 2) & (grp_counts <= 30)].index.tolist()
        chosen_gids = rng.choice(
            candidate_gids, size=min(75, len(candidate_gids)), replace=False
        ).tolist()
        df = df[df["group_id"].isin(chosen_gids)].reset_index(drop=True)
        row_counts_log.append(
            {
                "stage": "smoke_subsample",
                "rows": int(len(df)),
                "note": f"Selected {len(chosen_gids)} complete groups for smoke run",
            }
        )

    # Group sizes & stratification labels
    grp_size_map = df["group_id"].value_counts().to_dict()
    df["group_size"] = df["group_id"].map(grp_size_map).astype(int)
    df["group_support_bucket"] = assign_group_support_bucket(df["group_size"])
    df["temp_regime"] = assign_temp_regime(df[TARGET_COL])

    # 6. Audit duplicates & conflicts
    conflict_audit = audit_duplicates_and_conflicts(df)

    # 7. Group-based 70/15/15 split
    df["split"] = assign_balanced_group_splits(df, seed=seed)
    leakage_check = verify_no_split_leakage(df)
    if not leakage_check["leakage_free"]:
        raise RuntimeError(f"Split leakage detected: {leakage_check}")

    row_counts_log.append(
        {
            "stage": "final_split_ready",
            "rows": int(len(df)),
            "note": (
                f"train={(df['split']=='train').sum()}, "
                f"val={(df['split']=='val').sum()}, "
                f"test={(df['split']=='test').sum()}"
            ),
        }
    )

    # 8. EDA summary (computed after split assignment, fit-free)
    eda_summary = compute_eda_summary(df, feature_cols)

    # 9. Save processed artifacts
    meta_cols = [
        "row_index",
        "group_id",
        "element_set",
        "material",
        "feature_hash",
        "group_size",
        "group_support_bucket",
        "temp_regime",
        "split",
        "number_of_elements",
        TARGET_COL,
    ]
    df[meta_cols].to_csv(processed_dir / "split_assignments.csv", index=False, encoding="utf-8")

    # Save full processed splits separately for clean, fast loading
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        sub.to_csv(processed_dir / f"{split_name}.csv", index=False, encoding="utf-8")

    # Save feature schema from train partition only
    train_sub = df[df["split"] == "train"]
    feature_schema = {
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "target_name": TARGET_COL,
        "target_unit": "K",
        "train_feature_bounds": {
            col: {
                "min": float(train_sub[col].min()),
                "max": float(train_sub[col].max()),
                "mean": float(train_sub[col].mean()),
                "std": float(train_sub[col].std()),
            }
            for col in feature_cols
        },
    }
    json_dump(feature_schema, processed_dir / "feature_schema.json")

    demo_examples = select_demo_examples(df, feature_cols)
    json_dump(demo_examples, processed_dir / "demo_examples.json")

    manifest = {
        "project": "Residual Regression for Superconductor Temperatures",
        "smoke_mode": smoke,
        "seed": seed,
        "unit_of_observation": "Single superconductor composition record (indexed row paired across train.csv and unique_m.csv)",
        "target": {"column": TARGET_COL, "unit": "K (Kelvin)"},
        "usage_limitations": (
            "Dataset estimates critical temperature from 81 compositional descriptor statistics. "
            "Predictions are dataset-level statistical estimates and require separate experimental validation."
        ),
        "primary_metrics": ["MAE (K)", "RMSE (K)", "MedAE (K)", "R2"],
        "source_sha256": hash_verification,
        "correspondence_audit": correspondence,
        "grouping_audit": group_stats,
        "conflict_audit": conflict_audit,
        "leakage_verification": leakage_check,
        "row_counts_log": row_counts_log,
        "environment": get_environment_info(),
    }
    json_dump(manifest, processed_dir / "data_manifest.json")
    json_dump(eda_summary, processed_dir / "eda_summary.json")

    return {
        "manifest": manifest,
        "eda_summary": eda_summary,
        "processed_dir": str(processed_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit Superconductivity dataset.")
    parser.add_argument("--smoke", action="store_true", help="Run isolated smoke preparation.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    args = parser.parse_args()
    result = run_data_preparation(smoke=args.smoke, seed=args.seed)
    eda = result["eda_summary"]
    print(f"[data_prep] smoke={args.smoke} | total_rows={eda['total_rows']} | saved={result['processed_dir']}")
    for s, prof in eda["split_profiles"].items():
        print(
            f"  - {s:5s}: rows={prof['n_rows']:5d} ({prof['row_share']*100:5.2f}%), "
            f"groups={prof['n_groups']:4d}, median_Tc={prof['target_median_K']:.2f} K, mean_Tc={prof['target_mean_K']:.2f} K"
        )


if __name__ == "__main__":
    main()

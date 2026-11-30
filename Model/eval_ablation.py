"""
Model/eval_ablation.py
----------------------
Library for Stage 2 Fusion Ablation: Testing whether combining Sentinel-2 optical (NDVI)
and Sentinel-1 radar (VH backscatter) improves mining detection, and evaluating the contribution
of derived temporal features (deltas, rolling means).

Key design decisions and scientific principles:
1. Dynamic Sensor and Feature Resolution by Name:
   Channels are selected strictly by string pattern matching against feature_names (e.g. contains
   "ndvi" vs "vh", starts with "delta_" or "roll3_"). Channel indices are never hard-coded,
   ensuring the ablation remains functional across varying dataset layouts or sequence dimensions.

2. Leak-Free Subsetting and Scaling:
   Feature channel subsetting is performed BEFORE scaling. Scaling parameters (StandardScaler) are
   strictly fit on the training split of the selected channels, preventing information leakage from
   the test split. Handcrafted summary features are extracted per-location (which is leak-free) and
   then scaled strictly on the training partition.

3. Out-of-Fold (OOF) Predictions as Single Source of Truth:
   All ablation tables, fusion gain differences, derived feature gains, sensor error complementarity,
   and subgroup breakdowns are computed from persistent out-of-fold predictions (oof_predictions.csv).

4. Paired Bootstrap Inference and Strict Verdict Rule:
   Because cross-validation repeats share locations, hypothesis testing relies on paired location-level
   bootstrap resamples evaluated identically for both models.
   The statistical verdict is defined by:
     - "fusion helps" / "derived helps" only if the 95% CI of the difference excludes zero in the positive direction.
     - "fusion hurts" / "derived hurts" only if the 95% CI excludes zero in the negative direction.
     - "inconclusive" if the 95% CI covers zero (or touches zero).
   This avoids confirmation bias and allows for neutral or negative findings.
"""

import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

# Set sandbox-safe environment variables BEFORE importing tensorflow/keras
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".keras_temp")
    )
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from sklearn.preprocessing import StandardScaler

# Import public functionality from Stage 1 evaluation library
from eval_protocol import (
    MODEL_REGISTRY,
    _fast_auc,
    _get_m03,
    calculate_metrics,
    load_dataset,
    repeated_stratified_kfold,
    rescale_features,
)

# Canonical ordered list of the 6 ablation variants
VARIANTS = [
    "ndvi_raw",
    "vh_raw",
    "fused_raw",
    "ndvi_derived",
    "vh_derived",
    "fused_derived",
]

# Canonical ordered list of the 4 models evaluated in Stage 2
MODELS_STAGE2 = [
    "Attention Fusion",
    "Plain LSTM",
    "RF (Handcrafted)",
    "LR (Handcrafted)",
]


# -----------------------------------------------------------------------------
# 1. Channel and Feature Selection Helpers (by Name, Never Hard-coded Indices)
# -----------------------------------------------------------------------------
def resolve_sequence_channels(feature_names: List[str]) -> Dict[str, List[str]]:
    """
    Derives the sequence channels for each of the 6 variants based on feature names.

    Rules:
      - Sensor: contains 'ndvi' -> Sentinel-2 optical; contains 'vh' -> Sentinel-1 radar.
      - Type: starts with 'delta_' or 'roll3_' -> derived; otherwise raw.

    Returns mapping: variant_name -> list of channel names in feature_names.
    """
    fnames_lower = [f.lower() for f in feature_names]

    # Raw single-sensor channels
    ndvi_raw = [f for f, fl in zip(feature_names, fnames_lower) if "ndvi" in fl and not (fl.startswith("delta_") or fl.startswith("roll3_"))]
    vh_raw = [f for f, fl in zip(feature_names, fnames_lower) if "vh" in fl and not (fl.startswith("delta_") or fl.startswith("roll3_"))]
    fused_raw = ndvi_raw + vh_raw

    # Derived + raw channels
    ndvi_derived = [f for f, fl in zip(feature_names, fnames_lower) if "ndvi" in fl]
    vh_derived = [f for f, fl in zip(feature_names, fnames_lower) if "vh" in fl]
    fused_derived = list(feature_names)

    return {
        "ndvi_raw": ndvi_raw,
        "vh_raw": vh_raw,
        "fused_raw": fused_raw,
        "ndvi_derived": ndvi_derived,
        "vh_derived": vh_derived,
        "fused_derived": fused_derived,
    }


def resolve_handcrafted_columns(feat_names: List[str]) -> Dict[str, List[str]]:
    """
    Derives handcrafted feature column subsets for each of the 6 variants based on feature names.
    Note: For handcrafted features, 'raw' means summary statistics computed from the raw time series.

    Returns mapping: variant_name -> list of column names (sizes: 9, 9, 18, 11, 11, 22).
    """
    ndvi_raw = [f for f in feat_names if f.startswith("ndvi_")]
    vh_raw = [f for f in feat_names if f.startswith("vh_")]
    fused_raw = ndvi_raw + vh_raw

    # Derived incorporates delta summary statistics
    ndvi_derived = [f for f in feat_names if f.startswith("ndvi_") or f in ("delta_ndvi_std", "delta_ndvi_min")]
    vh_derived = [f for f in feat_names if f.startswith("vh_") or f in ("delta_vh_std", "delta_vh_min")]
    fused_derived = list(feat_names)

    return {
        "ndvi_raw": ndvi_raw,
        "vh_raw": vh_raw,
        "fused_raw": fused_raw,
        "ndvi_derived": ndvi_derived,
        "vh_derived": vh_derived,
        "fused_derived": fused_derived,
    }


# -----------------------------------------------------------------------------
# 2. Statistical Verdict Rule
# -----------------------------------------------------------------------------
def compute_verdict(
    ci_lower: float,
    ci_upper: float,
    positive_label: str = "fusion helps",
    negative_label: str = "fusion hurts",
) -> str:
    """
    Evaluates statistical verdict from a 95% paired bootstrap confidence interval.

    Rule:
      - positive_label if ci_lower > 0 (entire 95% CI is strictly positive, excluding 0).
      - negative_label if ci_upper < 0 (entire 95% CI is strictly negative, excluding 0).
      - 'inconclusive' if the CI spans or touches zero.

    Why this rule is used:
      A paired bootstrap CI provides a rigorous two-sided test against the null hypothesis
      of zero difference at alpha = 0.05. If zero is contained within or touched by the CI,
      we cannot claim a statistically significant benefit or penalty.
    """
    if np.isnan(ci_lower) or np.isnan(ci_upper):
        return "inconclusive"
    if ci_lower > 0.0:
        return positive_label
    elif ci_upper < 0.0:
        return negative_label
    else:
        return "inconclusive"


# -----------------------------------------------------------------------------
# 3. Model Adapter for Ablation Execution
# -----------------------------------------------------------------------------
def execute_ablation_model(
    model_name: str,
    variant: str,
    X_tr_seq: np.ndarray,
    y_tr: np.ndarray,
    X_te_seq: np.ndarray,
    seed: int,
    X_hc_all: np.ndarray,
    feat_names_hc: List[str],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    quick: bool = False,
) -> np.ndarray:
    """
    Adapts Stage 1 model wrappers for a specific ablation variant.
    Performs leak-free scaling strictly on the training partition of the selected channels/features.
    """
    model_fn = MODEL_REGISTRY[model_name]

    if "Handcrafted" in model_name:
        # Resolve handcrafted columns for this variant
        hc_variant_map = resolve_handcrafted_columns(feat_names_hc)
        active_cols = hc_variant_map[variant]
        col_indices = [feat_names_hc.index(col) for col in active_cols]

        # Extract unscaled handcrafted subset for this fold
        hc_tr_raw = X_hc_all[tr_idx][:, col_indices]
        hc_te_raw = X_hc_all[te_idx][:, col_indices]

        # Standardize strictly on training partition
        sc = StandardScaler().fit(hc_tr_raw)
        hc_tr = sc.transform(hc_tr_raw)
        hc_te = sc.transform(hc_te_raw)

        return model_fn(
            X_tr=hc_tr,
            y_tr=y_tr,
            X_te=hc_te,
            seed=seed,
            X_hc_tr=hc_tr,
            X_hc_te=hc_te,
            quick=quick,
        )
    else:
        # Sequence models: X_tr_seq and X_te_seq arrive already subsetted and scaled per-fold
        return model_fn(
            X_tr=X_tr_seq,
            y_tr=y_tr,
            X_te=X_te_seq,
            seed=seed,
            quick=quick,
        )


# -----------------------------------------------------------------------------
# 4. Analyses A-E (Computed from Out-of-Fold Predictions)
# -----------------------------------------------------------------------------
def compute_ablation_summary(
    oof_df: pd.DataFrame,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    """
    Analysis A: Computes performance metrics across all (model, variant) combinations.

    Returns:
      (ablation_summary_long, ablation_pivot, boot_auc_distributions)
    """
    metrics_list = ["roc_auc", "pr_auc", "f1", "precision", "recall"]
    models = [m for m in MODELS_STAGE2 if m in oof_df["model"].unique()]
    variants = [v for v in VARIANTS if v in oof_df["variant"].unique()]
    repeats = sorted(oof_df["repeat"].unique())

    # Map locations to indices for fast vectorized cluster bootstrap
    unique_locations = np.array(sorted(oof_df["location_id"].unique()))
    n_locations = len(unique_locations)
    loc_to_idx = {lid: i for i, lid in enumerate(unique_locations)}

    # Pre-structure prediction arrays: data_map[(model, variant)][repeat] = (y_t, y_p)
    data_map: Dict[Tuple[str, str], Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    for m in models:
        for v in variants:
            data_map[(m, v)] = {}
            for r in repeats:
                sub = oof_df[(oof_df["model"] == m) & (oof_df["variant"] == v) & (oof_df["repeat"] == r)]
                y_t = np.zeros(n_locations, dtype=int)
                y_p = np.zeros(n_locations, dtype=float)
                for row in sub.itertuples():
                    idx = loc_to_idx[row.location_id]
                    y_t[idx] = int(row.y_true)
                    y_p[idx] = float(row.y_prob)
                data_map[(m, v)][r] = (y_t, y_p)

    rng = np.random.default_rng(base_seed)
    boot_indices = rng.choice(n_locations, size=(n_bootstraps, n_locations), replace=True)

    # Compute bootstrap AUC distributions: boot_auc_map[(model, variant)] -> (n_bootstraps,)
    boot_auc_map: Dict[Tuple[str, str], np.ndarray] = {
        (m, v): np.zeros(n_bootstraps) for m in models for v in variants
    }

    for b in range(n_bootstraps):
        b_idx = boot_indices[b]
        for m in models:
            for v in variants:
                rep_aucs = []
                for r in repeats:
                    y_t_f, y_p_f = data_map[(m, v)][r]
                    auc_val = _fast_auc(y_t_f[b_idx], y_p_f[b_idx])
                    if not np.isnan(auc_val):
                        rep_aucs.append(auc_val)
                boot_auc_map[(m, v)][b] = np.mean(rep_aucs) if rep_aucs else np.nan

    # Assemble long-form summary table
    summary_rows = []
    for m in models:
        for v in variants:
            # Per-repeat scores
            rep_scores = []
            for r in repeats:
                sub_r = oof_df[(oof_df["model"] == m) & (oof_df["variant"] == v) & (oof_df["repeat"] == r)]
                if len(sub_r) == 0:
                    continue
                metrics = calculate_metrics(sub_r["y_true"].values, sub_r["y_prob"].values, threshold=threshold)
                rep_scores.append(metrics)

            rep_df = pd.DataFrame(rep_scores)
            row: Dict[str, Any] = {"model": m, "variant": v}

            for met in metrics_list:
                mean_val = float(rep_df[met].mean()) if len(rep_df) > 0 else np.nan
                std_val = float(rep_df[met].std()) if len(rep_df) > 1 else 0.0
                row[f"{met}_mean"] = mean_val
                row[f"{met}_std"] = std_val

            # Bootstrap 95% CI for ROC-AUC
            b_auc = boot_auc_map[(m, v)]
            valid_b = b_auc[~np.isnan(b_auc)]
            if len(valid_b) > 0:
                ci_l = float(np.percentile(valid_b, 2.5))
                ci_u = float(np.percentile(valid_b, 97.5))
            else:
                ci_l, ci_u = np.nan, np.nan

            row["roc_auc_ci_lower"] = ci_l
            row["roc_auc_ci_upper"] = ci_u
            row["roc_auc_display"] = f"{row['roc_auc_mean']:.3f} [{ci_l:.3f}, {ci_u:.3f}]"

            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # Assemble pivot table (rows = model, cols = variants, cell = AUC mean [CI])
    pivot_df = summary_df.pivot(index="model", columns="variant", values="roc_auc_display")
    # Reindex rows and columns into canonical order
    pivot_df = pivot_df.reindex(index=[m for m in MODELS_STAGE2 if m in pivot_df.index],
                                columns=[v for v in VARIANTS if v in pivot_df.columns])

    # Convert boot_auc_map to format accessible by model and variant
    boot_dict = {f"{m}::{v}": boot_auc_map[(m, v)] for (m, v) in boot_auc_map}

    return summary_df, pivot_df, boot_dict


def compute_fusion_gain(
    summary_df: pd.DataFrame,
    boot_dict: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Analysis B: Evaluates the central scientific claim (does fusion beat single sensors?).
    Computes paired difference distributions on IDENTICAL bootstrap resamples.
    """
    rows = []
    models = [m for m in MODELS_STAGE2 if m in summary_df["model"].unique()]

    for model in models:
        for derived_setting in ["raw", "derived"]:
            fused_var = f"fused_{derived_setting}"
            ndvi_var = f"ndvi_{derived_setting}"
            vh_var = f"vh_{derived_setting}"

            # Ensure all 3 variants exist for this model before computing fusion gain
            available_vars = set(summary_df.loc[summary_df["model"] == model, "variant"])
            if not {fused_var, ndvi_var, vh_var}.issubset(available_vars):
                continue

            # Look up mean AUCs from summary table
            fused_auc = summary_df.loc[(summary_df["model"] == model) & (summary_df["variant"] == fused_var), "roc_auc_mean"].values[0]
            ndvi_auc = summary_df.loc[(summary_df["model"] == model) & (summary_df["variant"] == ndvi_var), "roc_auc_mean"].values[0]
            vh_auc = summary_df.loc[(summary_df["model"] == model) & (summary_df["variant"] == vh_var), "roc_auc_mean"].values[0]

            best_single_var = ndvi_var if ndvi_auc >= vh_auc else vh_var
            best_single_name = "NDVI" if ndvi_auc >= vh_auc else "VH"

            comparisons = [
                ("fused minus NDVI", fused_var, ndvi_var),
                ("fused minus VH", fused_var, vh_var),
                (f"fused minus best single ({best_single_name})", fused_var, best_single_var),
            ]

            b_fused = boot_dict[f"{model}::{fused_var}"]

            for comp_name, var_f, var_b in comparisons:
                b_base = boot_dict[f"{model}::{var_b}"]
                diff = b_fused - b_base
                valid_diff = diff[~np.isnan(diff)]

                if len(valid_diff) > 0:
                    mean_diff = float(np.mean(valid_diff))
                    ci_l = float(np.percentile(valid_diff, 2.5))
                    ci_u = float(np.percentile(valid_diff, 97.5))
                    p_better = float(np.mean(valid_diff > 0))
                else:
                    mean_diff, ci_l, ci_u, p_better = np.nan, np.nan, np.nan, np.nan

                verdict = compute_verdict(ci_l, ci_u, positive_label="fusion helps", negative_label="fusion hurts")

                rows.append({
                    "model": model,
                    "derived_setting": derived_setting,
                    "comparison": comp_name,
                    "fused_variant": var_f,
                    "baseline_variant": var_b,
                    "mean_auc_diff": mean_diff,
                    "ci_95_lower": ci_l,
                    "ci_95_upper": ci_u,
                    "prob_fused_better": p_better,
                    "verdict": verdict,
                    "summary_display": f"{mean_diff:+.3f} [{ci_l:+.3f}, {ci_u:+.3f}]",
                })

    return pd.DataFrame(rows)


def compute_derived_gain(
    summary_df: pd.DataFrame,
    boot_dict: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Analysis C: Evaluates whether derived temporal features (deltas, rolling stats) improve accuracy.
    Computes paired difference distributions on IDENTICAL bootstrap resamples.
    """
    rows = []
    models = [m for m in MODELS_STAGE2 if m in summary_df["model"].unique()]

    for model in models:
        for sensor in ["ndvi", "vh", "fused"]:
            var_derived = f"{sensor}_derived"
            var_raw = f"{sensor}_raw"

            available_vars = set(summary_df.loc[summary_df["model"] == model, "variant"])
            if var_derived not in available_vars or var_raw not in available_vars:
                continue

            b_der = boot_dict[f"{model}::{var_derived}"]
            b_raw = boot_dict[f"{model}::{var_raw}"]

            diff = b_der - b_raw
            valid_diff = diff[~np.isnan(diff)]

            if len(valid_diff) > 0:
                mean_diff = float(np.mean(valid_diff))
                ci_l = float(np.percentile(valid_diff, 2.5))
                ci_u = float(np.percentile(valid_diff, 97.5))
                p_better = float(np.mean(valid_diff > 0))
            else:
                mean_diff, ci_l, ci_u, p_better = np.nan, np.nan, np.nan, np.nan

            verdict = compute_verdict(ci_l, ci_u, positive_label="derived helps", negative_label="derived hurts")

            rows.append({
                "model": model,
                "sensor_setting": sensor,
                "derived_variant": var_derived,
                "raw_variant": var_raw,
                "mean_auc_diff": mean_diff,
                "ci_95_lower": ci_l,
                "ci_95_upper": ci_u,
                "prob_derived_better": p_better,
                "verdict": verdict,
                "summary_display": f"{mean_diff:+.3f} [{ci_l:+.3f}, {ci_u:+.3f}]",
            })

    return pd.DataFrame(rows)


def compute_sensor_complementarity(
    oof_df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Analysis D: Sensor error complementarity analysis.
    Compares ndvi_derived and vh_derived for Attention Fusion and RF (Handcrafted).

    Note on Error Overlap:
      Low overlap in mistakes (where one sensor errs but the other is correct) is the
      primary prerequisite for sensor fusion to provide genuine empirical gains.
    """
    target_models = ["Attention Fusion", "RF (Handcrafted)"]
    models = [m for m in target_models if m in oof_df["model"].unique()]
    rows = []

    for model in models:
        sub_ndvi = oof_df[(oof_df["model"] == model) & (oof_df["variant"] == "ndvi_derived")]
        sub_vh = oof_df[(oof_df["model"] == model) & (oof_df["variant"] == "vh_derived")]

        if len(sub_ndvi) == 0 or len(sub_vh) == 0:
            continue

        # Average predicted probabilities across repeats for each location
        p_ndvi = sub_ndvi.groupby("location_id")["y_prob"].mean()
        p_vh = sub_vh.groupby("location_id")["y_prob"].mean()
        y_true = sub_ndvi.groupby("location_id")["y_true"].first()

        shared_ids = p_ndvi.index.intersection(p_vh.index)
        p_ndvi = p_ndvi.loc[shared_ids].values
        p_vh = p_vh.loc[shared_ids].values
        y_true = y_true.loc[shared_ids].values

        # 1. Pearson correlation between probability vectors
        corr, _ = pearsonr(p_ndvi, p_vh)

        # 2. 2x2 Error overlap at threshold=0.5
        pred_ndvi = (p_ndvi >= threshold).astype(int)
        pred_vh = (p_vh >= threshold).astype(int)

        corr_ndvi = (pred_ndvi == y_true)
        corr_vh = (pred_vh == y_true)

        subgroups = [
            ("Overall (All locations)", np.ones(len(y_true), dtype=bool)),
            ("Mining Sites (Positive Class)", y_true == 1),
            ("Non-Mining Sites (Negative Class)", y_true == 0),
        ]

        for sub_name, mask in subgroups:
            n_sub = int(mask.sum())
            if n_sub == 0:
                continue

            c_n = corr_ndvi[mask]
            c_v = corr_vh[mask]

            both_correct = int((c_n & c_v).sum())
            only_ndvi_wrong = int((~c_n & c_v).sum())
            only_vh_wrong = int((c_n & ~c_v).sum())
            both_wrong = int((~c_n & ~c_v).sum())

            rows.append({
                "model": model,
                "cohort": sub_name,
                "n_locations": n_sub,
                "pearson_r": corr,
                "both_correct_count": both_correct,
                "both_correct_pct": both_correct / n_sub * 100.0,
                "only_ndvi_wrong_count": only_ndvi_wrong,
                "only_ndvi_wrong_pct": only_ndvi_wrong / n_sub * 100.0,
                "only_vh_wrong_count": only_vh_wrong,
                "only_vh_wrong_pct": only_vh_wrong / n_sub * 100.0,
                "both_wrong_count": both_wrong,
                "both_wrong_pct": both_wrong / n_sub * 100.0,
            })

    return pd.DataFrame(rows)


def compute_ablation_by_country(
    oof_df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Analysis E: Per-country ablation performance breakdown.
    Reports ROC-AUC per (model, variant, country) and descriptively flags the superior single sensor.
    """
    models = [m for m in MODELS_STAGE2 if m in oof_df["model"].unique()]
    variants = [v for v in VARIANTS if v in oof_df["variant"].unique()]
    countries = sorted([c for c in oof_df["country"].unique() if pd.notna(c) and str(c) != "nan"])
    repeats = sorted(oof_df["repeat"].unique())

    rows = []
    for model in models:
        for country in countries:
            country_aucs: Dict[str, float] = {}
            n_mining = 0
            n_nonmining = 0

            for variant in variants:
                sub = oof_df[(oof_df["model"] == model) & (oof_df["variant"] == variant) & (oof_df["country"] == country)]
                if len(sub) == 0:
                    country_aucs[variant] = np.nan
                    continue

                locs = sub.drop_duplicates(subset=["location_id"])
                n_mining = int((locs["y_true"] == 1).sum())
                n_nonmining = int((locs["y_true"] == 0).sum())

                rep_aucs = []
                for r in repeats:
                    sub_r = sub[sub["repeat"] == r]
                    if len(sub_r) == 0:
                        continue
                    m_res = calculate_metrics(sub_r["y_true"].values, sub_r["y_prob"].values, threshold=threshold)
                    if not np.isnan(m_res["roc_auc"]):
                        rep_aucs.append(m_res["roc_auc"])

                country_aucs[variant] = float(np.mean(rep_aucs)) if rep_aucs else np.nan

            # Determine descriptively which single sensor performed better in derived setting
            auc_ndvi = country_aucs.get("ndvi_derived", np.nan)
            auc_vh = country_aucs.get("vh_derived", np.nan)
            if not np.isnan(auc_ndvi) and not np.isnan(auc_vh):
                better_sensor = "NDVI" if auc_ndvi >= auc_vh else "VH"
            else:
                better_sensor = "N/A"

            row: Dict[str, Any] = {
                "model": model,
                "country": country,
                "n_mining": n_mining,
                "n_nonmining": n_nonmining,
                "better_single_sensor (descriptive)": better_sensor,
            }
            for v in variants:
                row[f"{v}_auc"] = country_aucs.get(v, np.nan)

            rows.append(row)

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 5. Visualization Generators
# -----------------------------------------------------------------------------
def plot_ablation_auc(
    summary_df: pd.DataFrame,
    output_path: str,
):
    """
    Generates a grouped bar chart of ROC-AUC for all 6 variants across models.
    """
    import matplotlib.pyplot as plt

    models = [m for m in MODELS_STAGE2 if m in summary_df["model"].unique()]
    variants = [v for v in VARIANTS if v in summary_df["variant"].unique()]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(variants))
    width = 0.8 / len(models)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for i, model in enumerate(models):
        m_df = summary_df[summary_df["model"] == model].set_index("variant").reindex(variants)
        means = m_df["roc_auc_mean"].values
        ci_l = m_df["roc_auc_ci_lower"].values
        ci_u = m_df["roc_auc_ci_upper"].values

        yerr = np.array([means - ci_l, ci_u - means])
        pos = x - 0.4 + (i + 0.5) * width

        ax.bar(
            pos,
            means,
            width,
            yerr=yerr,
            capsize=4,
            label=model,
            color=colors[i % len(colors)],
            alpha=0.88,
            edgecolor="black",
            linewidth=0.8,
        )

    ax.set_ylabel("ROC-AUC (Mean with 95% Bootstrap CI)", fontsize=11, fontweight="bold")
    ax.set_title("Stage 2 Ablation: Optical vs. Radar vs. Fused (Raw vs. Derived)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=10, fontweight="bold")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.7, label="Chance level (0.50)")
    ax.set_ylim(0.4, 0.95)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_fusion_gain_forest(
    fusion_gain_df: pd.DataFrame,
    output_path: str,
):
    """
    Generates a forest plot of the fused-vs-best-single AUC differences with 95% CIs.
    """
    import matplotlib.pyplot as plt

    # Filter strictly to fused minus best single
    f_df = fusion_gain_df[fusion_gain_df["comparison"].str.startswith("fused minus best single")].copy()
    if len(f_df) == 0:
        return

    f_df["label"] = f_df["model"] + " (" + f_df["derived_setting"] + ")"
    f_df = f_df.iloc[::-1].reset_index(drop=True)  # top-to-bottom

    means = f_df["mean_auc_diff"].values
    ci_l = f_df["ci_95_lower"].values
    ci_u = f_df["ci_95_upper"].values
    labels = f_df["label"].values
    verdicts = f_df["verdict"].values

    xerr = np.array([means - ci_l, ci_u - means])
    y_pos = np.arange(len(labels))

    # Color code by verdict
    point_colors = []
    for v in verdicts:
        if v == "fusion helps":
            point_colors.append("#2ca02c")  # Green
        elif v == "fusion hurts":
            point_colors.append("#d62728")  # Red
        else:
            point_colors.append("#7f7f7f")  # Gray

    fig, ax = plt.subplots(figsize=(10, max(4.5, len(labels) * 0.7)))

    for i in range(len(labels)):
        ax.errorbar(
            means[i],
            y_pos[i],
            xerr=[[xerr[0, i]], [xerr[1, i]]],
            fmt="o",
            color=point_colors[i],
            ecolor=point_colors[i],
            elinewidth=2.5,
            capsize=5,
            capthick=2,
            markersize=8,
        )

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.8, label="Zero Gain (No effect)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_xlabel("ROC-AUC Gain: Fused Minus Best Single Sensor (95% Bootstrap CI)", fontsize=11, fontweight="bold")
    ax.set_title("Fusion Gain Forest Plot: Does Optical + Radar Outperform Single Sensors?", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    # Custom legend for verdicts
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ca02c', markersize=8, label='Fusion helps (CI > 0)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#7f7f7f', markersize=8, label='Inconclusive (CI covers 0)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#d62728', markersize=8, label='Fusion hurts (CI < 0)'),
    ]
    ax.legend(handles=legend_elements, loc="lower right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 6. Rebuild All Outputs Directly from OOF File
# -----------------------------------------------------------------------------
def rebuild_stage2_outputs(
    oof_path: str,
    output_dir: str,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
    run_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rebuilds all Stage 2 ablation tables and figures directly from oof_predictions.csv.
    """
    if not os.path.exists(oof_path):
        raise FileNotFoundError(f"OOF predictions file not found at {oof_path}")

    os.makedirs(output_dir, exist_ok=True)
    oof_df = pd.read_csv(oof_path)

    # 1. Ablation Summary and Pivot
    summary_df, pivot_df, boot_dict = compute_ablation_summary(
        oof_df, n_bootstraps=n_bootstraps, base_seed=base_seed, threshold=threshold
    )
    summary_df.to_csv(os.path.join(output_dir, "ablation_summary.csv"), index=False)
    pivot_df.to_csv(os.path.join(output_dir, "ablation_pivot.csv"))

    # 2. Fusion Gain
    fusion_df = compute_fusion_gain(summary_df, boot_dict)
    fusion_df.to_csv(os.path.join(output_dir, "fusion_gain.csv"), index=False)

    # 3. Derived Gain
    derived_df = compute_derived_gain(summary_df, boot_dict)
    derived_df.to_csv(os.path.join(output_dir, "derived_gain.csv"), index=False)

    # 4. Sensor Complementarity
    comp_df = compute_sensor_complementarity(oof_df, threshold=threshold)
    comp_df.to_csv(os.path.join(output_dir, "sensor_complementarity.csv"), index=False)

    # 5. Per-Country Breakdown
    country_df = compute_ablation_by_country(oof_df, threshold=threshold)
    country_df.to_csv(os.path.join(output_dir, "ablation_by_country.csv"), index=False)

    # 6. Plots
    plot_ablation_auc(summary_df, os.path.join(output_dir, "ablation_auc.png"))
    plot_fusion_gain_forest(fusion_df, os.path.join(output_dir, "fusion_gain_forest.png"))

    # 7. Config
    if run_config is not None:
        with open(os.path.join(output_dir, "run_config.json"), "w") as f:
            json.dump(run_config, f, indent=2)

    return {
        "summary": summary_df,
        "pivot": pivot_df,
        "fusion_gain": fusion_df,
        "derived_gain": derived_df,
        "complementarity": comp_df,
        "by_country": country_df,
    }

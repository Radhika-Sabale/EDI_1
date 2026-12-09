"""
Model/eval_curve.py
-------------------
Library for Stage 5: Learning Curves (Is the Performance Gap a Small-Data Effect?).

Why this library exists and key design choices:
1. Fixed Test Fold, Varying Training Subset Only:
   To measure how training set size affects accuracy cleanly, every training fraction
   (e.g. 25%, 50%, 75%, 100%) and every model is evaluated on the EXACT same fixed test set
   in each (repeat, fold). Changing the test data with training size would confound learning curves
   with test-set difficulty.

2. Nested Stratified Subsampling + Multiple Draws:
   Training subsets are strictly nested: subset(0.25) is a subset of subset(0.50), which is a
   subset of subset(0.75), which is a subset of the full 100% training fold. Stratifying by
   country+label (with graceful fallback to label-only when a subgroup is too small) preserves
   class balance and geographic diversity at every scale. For fractions < 1.0, multiple random
   nested draws (--n_subsample_draws) average out lucky/unlucky subsamples, and deterministic
   seeding ensures every model sees identical training subsets for valid paired testing.

3. Fixed Hyperparameters Across Training Sizes:
   Hyperparameters (tuned from Stage 4 or defaults) and the training recipe (early stopping on
   a training-only validation split, class weights, batch size) are held FIXED across sizes so
   that performance differences reflect data volume rather than per-size tuning. Note that configs
   tuned on full data may be slightly sub-optimal at tiny fractions (and validation splits shrink
   proportionally at small fractions); running `--config_source both` measures that sensitivity.

4. Slopes per Doubling of Data (log2 Fraction):
   Learning curves naturally scale logarithmically rather than linearly. Fitting least-squares
   slopes against log2(fraction) expresses improvement directly as "+AUC per doubling of training
   data", paired with identical location-level bootstrap resamples across models and sizes.

5. Pre-Registered Interpretation Rule (`interpret_gap`):
   Rules mapping paired bootstrap CIs of D(1.0) and the gap slope to the five scientific
   outcomes are fixed in code BEFORE seeing full-dataset numbers, preventing post-hoc bias.
   All plateau and slope claims apply strictly to the observed size range (never extrapolated).
"""

import hashlib
import json
import os
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Set sandbox-safe environment variables BEFORE importing tensorflow/keras
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".keras_temp")
    )
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")

from eval_protocol import (
    MODEL_REGISTRY,
    _fast_auc,
    calculate_metrics,
    compute_summary_table,
    load_dataset,
    repeated_stratified_kfold,
    rescale_features,
)
from eval_ablation import compute_verdict
from eval_models import (
    DEFAULT_CONFIGS,
    extract_handcrafted_safe,
    fit_and_predict_config,
    register_tuned_models,
)

DEFAULT_MODELS_STAGE5 = ["LSTM + Attention", "Plain LSTM", "RF (Handcrafted)"]
DEFAULT_FRACTIONS = [0.25, 0.5, 0.75, 1.0]
NON_DEEP_MODELS = {
    "RF (Handcrafted)",
    "LR (Handcrafted)",
    "GBM (Handcrafted)",
    "Dummy (prior)",
}


# -----------------------------------------------------------------------------
# 1. Model & Config Source Resolution
# -----------------------------------------------------------------------------
def _base_model_name(model_label: str) -> str:
    """Strips '(tuned)' or '(default)' suffix to recover canonical model name."""
    for sfx in (" (tuned)", " (default)"):
        if model_label.endswith(sfx):
            return model_label[: -len(sfx)]
    return model_label


def is_deep_model(model_label: str, reference_model: str = "RF (Handcrafted)") -> bool:
    """Determines whether a candidate is a deep/hybrid model compared against reference."""
    base = _base_model_name(model_label)
    ref_base = _base_model_name(reference_model)
    return base not in NON_DEEP_MODELS and base != ref_base


def find_latest_best_configs() -> Optional[str]:
    """Finds the most recent Stage 4 best_configs.json if --best_configs is omitted."""
    s4_root = os.path.join(SCRIPT_DIR, "results", "stage4")
    if not os.path.exists(s4_root):
        return None
    # Newest REAL run by file modification time. Skips smoke_* and _* folders, which
    # would otherwise win a reverse-alphabetical sort ('s' > '2') and shadow real runs.
    hits = []
    for d in os.listdir(s4_root):
        if d.startswith("smoke_") or d.startswith("_"):
            continue
        cand = os.path.join(s4_root, d, "best_configs.json")
        if os.path.isfile(cand):
            hits.append(cand)
    return max(hits, key=os.path.getmtime) if hits else None


def resolve_stage5_models(
    requested_models: List[str],
    config_source: str = "tuned",
    best_configs_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Resolves requested models into runnable specs with MODEL_REGISTRY callables.
    Supports config_source in {'tuned', 'default', 'both'}.
    Falls back cleanly to default configs with a warning if best_configs.json is missing.

    Returns: (model_specs_list, resolved_best_configs_path)
    """
    resolved_best_path = best_configs_path
    if config_source in ("tuned", "both") and resolved_best_path is None:
        resolved_best_path = find_latest_best_configs()

    tuned_registry: Dict[str, Callable] = {}
    tuned_available = False
    if config_source in ("tuned", "both"):
        if resolved_best_path and os.path.exists(resolved_best_path):
            register_tuned_models(tuned_registry, resolved_best_path)
            tuned_available = True
        else:
            print(
                f"[Warning] config_source='{config_source}' requested, but best_configs.json was not found "
                f"(checked: {resolved_best_path}). Falling back to default configurations."
            )
            resolved_best_path = None

    # Registry index (case-insensitive matching for user convenience)
    avail_default = {k.lower(): k for k in MODEL_REGISTRY.keys()}
    specs: List[Dict[str, Any]] = []

    for req in requested_models:
        canonical = MODEL_REGISTRY.get(req) and req or avail_default.get(req.lower())
        if canonical is None:
            raise ValueError(
                f"Unknown model '{req}'. Available registry models: {list(MODEL_REGISTRY.keys())}"
            )

        if config_source == "default":
            specs.append({
                "model_label": canonical,
                "base_model": canonical,
                "config_source": "default",
                "callable": MODEL_REGISTRY[canonical],
            })
        elif config_source == "tuned":
            tuned_key = f"{canonical} (tuned)"
            if tuned_available and tuned_key in tuned_registry:
                specs.append({
                    "model_label": canonical,
                    "base_model": canonical,
                    "config_source": "tuned",
                    "callable": tuned_registry[tuned_key],
                })
            else:
                if tuned_available:
                    print(
                        f"[Info] '{canonical}' not present in {os.path.basename(resolved_best_path)}; "
                        f"using default configuration for '{canonical}'."
                    )
                specs.append({
                    "model_label": canonical,
                    "base_model": canonical,
                    "config_source": "default_fallback",
                    "callable": MODEL_REGISTRY[canonical],
                })
        elif config_source == "both":
            # Default version
            specs.append({
                "model_label": f"{canonical} (default)",
                "base_model": canonical,
                "config_source": "default",
                "callable": MODEL_REGISTRY[canonical],
            })
            # Tuned version (only if distinct/present, else still run or warn)
            tuned_key = f"{canonical} (tuned)"
            if tuned_available and tuned_key in tuned_registry:
                specs.append({
                    "model_label": f"{canonical} (tuned)",
                    "base_model": canonical,
                    "config_source": "tuned",
                    "callable": tuned_registry[tuned_key],
                })
            else:
                print(
                    f"[Warning] Skipping '{canonical} (tuned)' because it was not found in {resolved_best_path}."
                )
        else:
            raise ValueError(f"Invalid config_source '{config_source}'. Choose tuned, default, or both.")

    return specs, resolved_best_path


# -----------------------------------------------------------------------------
# 2. Deterministic Nested Stratified Subsampling
# -----------------------------------------------------------------------------
def _subset_seed(base_seed: int, repeat_idx: int, fold_idx: int, draw: int, frac: float) -> int:
    key = f"{base_seed}_{repeat_idx}_{fold_idx}_{draw}_{frac:.6f}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") % (2**31 - 1)


def compute_fit_seed(base_seed: int, repeat_idx: int, fold_idx: int, draw: int, fraction: float) -> int:
    """
    Computes deterministic training seed.
    At fraction=1.0, draw=0, matches Stage 1 (`base_seed + repeat_idx * 1000 + fold_idx`)
    exactly so baseline full-data results align bitwise with Stage 1.
    """
    if abs(float(fraction) - 1.0) < 1e-9 and int(draw) == 0:
        return int(base_seed + repeat_idx * 1000 + fold_idx)
    key = f"fit_{base_seed}_{repeat_idx}_{fold_idx}_{draw}_{fraction:.6f}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") % (2**31 - 1)


def build_nested_subsets(
    tr_idx: np.ndarray,
    y: np.ndarray,
    countries: np.ndarray,
    location_ids: Sequence[str],
    fractions: Sequence[float],
    base_seed: int,
    repeat_idx: int,
    fold_idx: int,
    draw: int,
) -> Dict[float, np.ndarray]:
    """
    Builds strictly nested stratified subsets from `tr_idx` for one (repeat, fold, draw).

    Guarantees:
      - subset(f_small) is a subset of subset(f_large) for all ascending fractions.
      - Sorted canonically by location_id before sampling so ordering never alters draws.
      - Stratified by country+label when feasible, with automatic fallback + printed warning
        to label-only stratification if any subgroup has too few samples.
      - Asserts positive-class share of each subset is within ~1 sample of full tr_idx share.
    """
    sorted_fracs = sorted(set(float(f) for f in fractions))
    for f in sorted_fracs:
        if f <= 0.0 or f > 1.0:
            raise ValueError(f"Fractions must be in (0, 1], got {f}")

    # Canonicalize tr_idx ordering by location_id so subset creation depends purely on IDs + seeds
    tr_sorted = np.array(sorted(tr_idx, key=lambda idx: str(location_ids[idx])), dtype=int)
    n_full = len(tr_sorted)
    full_pos_rate = float(np.mean(y[tr_sorted]))

    subsets: Dict[float, np.ndarray] = {}
    cur_pool = tr_sorted.copy()
    warned_fallback = False

    # Step backward from largest fraction to smallest to preserve exact nestedness
    for frac in reversed(sorted_fracs):
        if abs(frac - 1.0) < 1e-9:
            subsets[frac] = tr_sorted.copy()
            cur_pool = subsets[frac]
            continue

        target_n = max(1, min(len(cur_pool), int(round(frac * n_full))))
        if target_n == len(cur_pool):
            subsets[frac] = cur_pool.copy()
            continue

        step_seed = _subset_seed(base_seed, repeat_idx, fold_idx, draw, frac)
        n_drop = len(cur_pool) - target_n

        # Attempt 1: country + label stratification
        cl_strata = np.array([f"{countries[i]}_{y[i]}" for i in cur_pool])
        unique_cl, counts_cl = np.unique(cl_strata, return_counts=True)
        n_cl = len(unique_cl)

        chosen = None
        if counts_cl.min() >= 2 and target_n >= n_cl and n_drop >= n_cl:
            try:
                chosen, _ = train_test_split(
                    cur_pool, train_size=target_n, stratify=cl_strata, random_state=step_seed
                )
            except ValueError:
                chosen = None

        # Attempt 2: label-only stratification
        if chosen is None:
            if not warned_fallback:
                print(
                    f"  [Subsample Warning] Repeat {repeat_idx+1} Fold {fold_idx+1} (draw={draw}, frac={frac:.2f}): "
                    f"country+label subgroup too small for target_n={target_n}; falling back to label-only stratification."
                )
                warned_fallback = True

            y_pool = y[cur_pool]
            unique_y, counts_y = np.unique(y_pool, return_counts=True)
            if counts_y.min() >= 2 and target_n >= len(unique_y) and n_drop >= len(unique_y):
                try:
                    chosen, _ = train_test_split(
                        cur_pool, train_size=target_n, stratify=y_pool, random_state=step_seed
                    )
                except ValueError:
                    chosen = None

        # Attempt 3: deterministic unstratified fallback (only for extreme tiny synthetic folds)
        if chosen is None:
            rng = np.random.default_rng(step_seed)
            chosen = rng.choice(cur_pool, size=target_n, replace=False)

        chosen_sorted = np.array(sorted(chosen, key=lambda idx: str(location_ids[idx])), dtype=int)
        subsets[frac] = chosen_sorted
        cur_pool = chosen_sorted

        # Class-balance safeguard assertion (within ~1 sample of full training share)
        if len(chosen_sorted) >= 10 and len(np.unique(y[tr_sorted])) >= 2:
            expected_pos = full_pos_rate * len(chosen_sorted)
            actual_pos = int(np.sum(y[chosen_sorted] == 1))
            assert abs(actual_pos - expected_pos) <= 1.5, (
                f"Subset class share drifted at frac={frac}: expected ~{expected_pos:.1f}, got {actual_pos}/{len(chosen_sorted)}"
            )

    # Return in ascending fraction order
    return {frac: subsets[frac] for frac in sorted_fracs}


def check_subset_safeguard(
    sub_idx: np.ndarray,
    y: np.ndarray,
    min_train: int = 40,
    min_per_class: int = 10,
) -> Tuple[bool, Optional[str]]:
    """Checks minimum total and per-class counts before training."""
    n_total = len(sub_idx)
    n_pos = int(np.sum(y[sub_idx] == 1))
    n_neg = n_total - n_pos
    if n_total < min_train or n_pos < min_per_class or n_neg < min_per_class:
        msg = (
            f"Skipping subset (n_train={n_total}, pos={n_pos}, neg={n_neg}) — "
            f"below safeguard (min_train={min_train}, min_per_class={min_per_class})."
        )
        return False, msg
    return True, None


def estimate_total_fits(
    n_models: int,
    n_repeats: int,
    n_splits: int,
    fractions: Sequence[float],
    n_subsample_draws: int,
) -> int:
    """Computes total model fits across all repeats, folds, fractions, and draws."""
    total_draws_per_fold = sum(1 if abs(f - 1.0) < 1e-9 else n_subsample_draws for f in fractions)
    return int(n_models * n_repeats * n_splits * total_draws_per_fold)


# -----------------------------------------------------------------------------
# 3. Replicate-Aware Bootstrap Wrapper Around Stage 1 `compute_summary_table`
# -----------------------------------------------------------------------------
def compute_stage5_bootstraps(
    oof_df: pd.DataFrame,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, Dict[float, Dict[str, Dict[str, np.ndarray]]]]:
    """
    Wraps Stage 1 `compute_summary_table` using `replicate = f"{repeat}_{draw}"` as the
    `repeat` identifier per fraction. Because every fraction evaluates on identical sorted
    location_ids with the same `base_seed`, Stage 1 generates identical location-level
    bootstrap resamples across all models and fractions.

    Returns:
      (learning_curve_df, boot_scores_by_fraction)
      where boot_scores_by_fraction[fraction][model][metric] is shape (n_bootstraps,)
    """
    fractions = sorted(oof_df["fraction"].unique())
    curve_rows = []
    boot_by_frac: Dict[float, Dict[str, Dict[str, np.ndarray]]] = {}

    for frac in fractions:
        sub_f = oof_df[oof_df["fraction"] == frac].copy()
        if len(sub_f) == 0:
            continue

        # Build Stage-1-compatible OOF slice where `repeat` is the replicate ID (repeat, draw)
        sub_s1 = sub_f[["model", "location_id", "y_true", "y_prob"]].copy()
        sub_s1["repeat"] = sub_f["repeat"].astype(str) + "_" + sub_f["draw"].astype(str)
        n_replicates = sub_s1["repeat"].nunique()

        summary_f, boot_f = compute_summary_table(
            sub_s1,
            n_bootstraps=n_bootstraps,
            base_seed=base_seed,
            threshold=threshold,
        )
        boot_by_frac[float(frac)] = boot_f

        # Attach mean n_train and config_source
        meta_stats = (
            sub_f.groupby("model")
            .agg(
                n_train_mean=("n_train", "mean"),
                config_source=("config_source", "first"),
            )
            .to_dict(orient="index")
        )

        for _, row in summary_f.iterrows():
            m_name = str(row["model"])
            m_info = meta_stats.get(m_name, {})
            row_dict = {
                "model": m_name,
                "config_source": m_info.get("config_source", ""),
                "fraction": float(frac),
                "n_train_mean": float(m_info.get("n_train_mean", np.nan)),
                "n_replicates": int(n_replicates),
            }
            for col in summary_f.columns:
                if col != "model":
                    row_dict[col] = row[col]
            curve_rows.append(row_dict)

    learning_curve_df = pd.DataFrame(curve_rows).sort_values(
        by=["model", "fraction"], ascending=[True, True]
    ).reset_index(drop=True)
    return learning_curve_df, boot_by_frac


# -----------------------------------------------------------------------------
# 4. Analyses B-F & Pre-Registered `interpret_gap` Rule
# -----------------------------------------------------------------------------
def compute_gap_analysis(
    learning_curve_df: pd.DataFrame,
    boot_by_frac: Dict[float, Dict[str, Dict[str, np.ndarray]]],
    reference_model: str = "RF (Handcrafted)",
) -> pd.DataFrame:
    """
    Analysis B: Computes D(f) = AUC(deep, f) - AUC(reference, f) per deep model and fraction
    with paired bootstrap 95% CIs, P(deep > reference), and Stage 2 verdicts.
    """
    models = sorted(learning_curve_df["model"].unique())
    if reference_model not in models:
        # Match by base name if suffixed e.g. "(tuned)"
        matches = [m for m in models if _base_model_name(m) == _base_model_name(reference_model)]
        if not matches:
            return pd.DataFrame()
        ref_candidates = matches
    else:
        ref_candidates = [reference_model]

    deep_models = [m for m in models if is_deep_model(m, reference_model=ref_candidates[0])]
    fractions = sorted(boot_by_frac.keys())

    rows = []
    for ref_m in ref_candidates:
        ref_sfx = " (tuned)" if ref_m.endswith(" (tuned)") else (" (default)" if ref_m.endswith(" (default)") else "")
        for dm in deep_models:
            # If both tuned & default exist, pair matching config suffixes where possible
            if len(ref_candidates) > 1 and ref_sfx and (dm.endswith(" (tuned)") or dm.endswith(" (default)")):
                if not dm.endswith(ref_sfx):
                    continue

            for frac in fractions:
                boot_f = boot_by_frac[frac]
                if dm not in boot_f or ref_m not in boot_f:
                    continue

                sub_dm = learning_curve_df[(learning_curve_df["model"] == dm) & (learning_curve_df["fraction"] == frac)]
                sub_rf = learning_curve_df[(learning_curve_df["model"] == ref_m) & (learning_curve_df["fraction"] == frac)]
                if len(sub_dm) == 0 or len(sub_rf) == 0:
                    continue

                diff = boot_f[dm]["roc_auc"] - boot_f[ref_m]["roc_auc"]
                valid = diff[~np.isnan(diff)]
                mean_diff = float(sub_dm["roc_auc_mean"].iloc[0] - sub_rf["roc_auc_mean"].iloc[0])
                if len(valid) > 0:
                    ci_l = float(np.percentile(valid, 2.5))
                    ci_u = float(np.percentile(valid, 97.5))
                    p_gt = float(np.mean(valid > 0))
                else:
                    ci_l, ci_u, p_gt = np.nan, np.nan, np.nan

                verdict = compute_verdict(ci_l, ci_u, positive_label="helps", negative_label="hurts")
                rows.append({
                    "deep_model": dm,
                    "reference_model": ref_m,
                    "fraction": float(frac),
                    "n_train_mean": float(sub_dm["n_train_mean"].iloc[0]),
                    "deep_auc": float(sub_dm["roc_auc_mean"].iloc[0]),
                    "ref_auc": float(sub_rf["roc_auc_mean"].iloc[0]),
                    "gap_mean": mean_diff,
                    "ci_95_lower": ci_l,
                    "ci_95_upper": ci_u,
                    "prob_deep_gt_ref": p_gt,
                    "verdict": verdict,
                    "summary_display": f"{mean_diff:+.3f} [{ci_l:+.3f}, {ci_u:+.3f}]",
                })

    return pd.DataFrame(rows)


def compute_ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Computes ordinary least-squares slope of y against x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = ~(np.isnan(x) | np.isnan(y))
    if valid.sum() < 2:
        return np.nan
    xv, yv = x[valid], y[valid]
    dx = xv - xv.mean()
    denom = float(np.sum(dx * dx))
    if denom == 0.0:
        return np.nan
    return float(np.sum(dx * (yv - yv.mean())) / denom)


def _compute_boot_slopes(x: np.ndarray, Y_boot: np.ndarray) -> np.ndarray:
    """Vectorized OLS slopes for shape (n_bootstraps, n_fractions) bootstrap matrix."""
    x = np.asarray(x, dtype=float)
    dx = x - x.mean()
    denom = float(np.sum(dx * dx))
    if denom == 0.0:
        return np.full(Y_boot.shape[0], np.nan)
    y_mean = np.nanmean(Y_boot, axis=1, keepdims=True)
    # Handle any NaN cells gracefully
    dy = np.where(np.isnan(Y_boot), 0.0, Y_boot - y_mean)
    return np.sum(dy * dx[np.newaxis, :], axis=1) / denom


def compute_trends_and_slopes(
    learning_curve_df: pd.DataFrame,
    gap_df: pd.DataFrame,
    boot_by_frac: Dict[float, Dict[str, Dict[str, np.ndarray]]],
    fit_power_law: bool = False,
) -> pd.DataFrame:
    """
    Analysis C: Computes per-model AUC slope per doubling of data (against log2(fraction)),
    late slope [AUC(1.0) - AUC(0.5)] with plateau flag, and deep-minus-reference gap slope
    against log2(fraction) using the exact same paired bootstrap resamples.
    """
    fractions = sorted(boot_by_frac.keys())
    if len(fractions) < 2:
        return pd.DataFrame()

    log2_f = np.log2(np.array(fractions, dtype=float))
    has_10_and_05 = (1.0 in fractions) and (0.5 in fractions)
    models = sorted(learning_curve_df["model"].unique())

    rows = []
    # 1. Per-model AUC slope & late slope
    for m in models:
        sub_m = learning_curve_df[learning_curve_df["model"] == m].set_index("fraction")
        avail_f = [f for f in fractions if f in sub_m.index and m in boot_by_frac[f]]
        if len(avail_f) < 2:
            continue

        x_m = np.log2(np.array(avail_f, dtype=float))
        y_m_means = np.array([float(sub_m.loc[f, "roc_auc_mean"]) for f in avail_f])
        point_slope = compute_ols_slope(x_m, y_m_means)

        Y_boot_m = np.column_stack([boot_by_frac[f][m]["roc_auc"] for f in avail_f])
        b_slopes = _compute_boot_slopes(x_m, Y_boot_m)
        valid_bs = b_slopes[~np.isnan(b_slopes)]
        s_ci_l = float(np.percentile(valid_bs, 2.5)) if len(valid_bs) else np.nan
        s_ci_u = float(np.percentile(valid_bs, 97.5)) if len(valid_bs) else np.nan

        # Late slope: AUC(1.0) - AUC(0.5)
        if has_10_and_05 and (1.0 in avail_f) and (0.5 in avail_f):
            late_mean = float(sub_m.loc[1.0, "roc_auc_mean"] - sub_m.loc[0.5, "roc_auc_mean"])
            late_boot = boot_by_frac[1.0][m]["roc_auc"] - boot_by_frac[0.5][m]["roc_auc"]
            valid_lb = late_boot[~np.isnan(late_boot)]
            l_ci_l = float(np.percentile(valid_lb, 2.5)) if len(valid_lb) else np.nan
            l_ci_u = float(np.percentile(valid_lb, 97.5)) if len(valid_lb) else np.nan
            if not np.isnan(l_ci_l) and l_ci_l > 0.0:
                plateau_flag = "still improving"
            elif not np.isnan(l_ci_u) and l_ci_u < 0.0:
                plateau_flag = "degrading"
            else:
                plateau_flag = "plateaued"
        else:
            late_mean, l_ci_l, l_ci_u, plateau_flag = np.nan, np.nan, np.nan, "n/a"

        # Optional illustrative power-law asymptote
        pl_asymptote = np.nan
        if fit_power_law and len(avail_f) >= 3:
            pl_asymptote = _fit_power_law_asymptote(
                np.array([float(sub_m.loc[f, "n_train_mean"]) for f in avail_f]),
                y_m_means,
                m,
            )

        rows.append({
            "kind": "model_auc_slope",
            "model": m,
            "reference_model": "",
            "slope_per_doubling": point_slope,
            "slope_ci_lower": s_ci_l,
            "slope_ci_upper": s_ci_u,
            "slope_verdict": compute_verdict(s_ci_l, s_ci_u, positive_label="improves", negative_label="degrades"),
            "late_slope_10_minus_05": late_mean,
            "late_ci_lower": l_ci_l,
            "late_ci_upper": l_ci_u,
            "plateau_flag": plateau_flag,
            "power_law_asymptote_illustrative": pl_asymptote,
            "note": "Observed size range only; not a forecast.",
        })

    # 2. Deep-minus-reference gap slope
    if len(gap_df) > 0:
        for (dm, ref_m), grp in gap_df.groupby(["deep_model", "reference_model"]):
            grp = grp.set_index("fraction")
            avail_f = sorted(f for f in grp.index if dm in boot_by_frac.get(f, {}) and ref_m in boot_by_frac.get(f, {}))
            if len(avail_f) < 2:
                continue

            x_g = np.log2(np.array(avail_f, dtype=float))
            d_means = np.array([float(grp.loc[f, "gap_mean"]) for f in avail_f])
            point_gap_slope = compute_ols_slope(x_g, d_means)

            D_boot = np.column_stack([
                boot_by_frac[f][dm]["roc_auc"] - boot_by_frac[f][ref_m]["roc_auc"]
                for f in avail_f
            ])
            bg_slopes = _compute_boot_slopes(x_g, D_boot)
            valid_bg = bg_slopes[~np.isnan(bg_slopes)]
            gs_ci_l = float(np.percentile(valid_bg, 2.5)) if len(valid_bg) else np.nan
            gs_ci_u = float(np.percentile(valid_bg, 97.5)) if len(valid_bg) else np.nan

            rows.append({
                "kind": "gap_slope",
                "model": dm,
                "reference_model": ref_m,
                "slope_per_doubling": point_gap_slope,
                "slope_ci_lower": gs_ci_l,
                "slope_ci_upper": gs_ci_u,
                "slope_verdict": compute_verdict(gs_ci_l, gs_ci_u, positive_label="gap grows_toward_deep", negative_label="gap widens_away"),
                "late_slope_10_minus_05": np.nan,
                "late_ci_lower": np.nan,
                "late_ci_upper": np.nan,
                "plateau_flag": "",
                "power_law_asymptote_illustrative": np.nan,
                "note": "Observed size range only; not a forecast.",
            })

    return pd.DataFrame(rows)


def _fit_power_law_asymptote(n_vals: np.ndarray, auc_vals: np.ndarray, model_name: str) -> float:
    """Optional illustrative power-law fit AUC(n) = a - b * n^(-c). Never used in decisions."""
    from scipy.optimize import curve_fit

    def _pl(n, a, b, c):
        return a - b * np.power(n, -c)

    best_a = np.nan
    best_sse = np.inf
    for a0 in (0.85, 0.95):
        for c0 in (0.3, 0.7):
            try:
                popt, _ = curve_fit(
                    _pl, n_vals, auc_vals,
                    p0=[a0, 1.0, c0],
                    bounds=([0.5, 0.0, 0.05], [1.0, 20.0, 3.0]),
                    maxfev=2000,
                )
                pred = _pl(n_vals, *popt)
                sse = float(np.sum((auc_vals - pred) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best_a = float(popt[0])
            except Exception:
                continue

    if not np.isnan(best_a):
        print(f"  [Power-Law Fit WARNING — ILLUSTRATIVE ONLY, {len(n_vals)} points] {model_name}: asymptote a = {best_a:.3f}")
    return best_a


def compute_crossovers(gap_df: pd.DataFrame) -> pd.DataFrame:
    """Analysis D: Smallest fraction where deep mean AUC >= reference mean AUC, or 'none'."""
    if len(gap_df) == 0:
        return pd.DataFrame()
    rows = []
    for (dm, ref_m), grp in gap_df.groupby(["deep_model", "reference_model"]):
        grp_sorted = grp.sort_values("fraction")
        crossed = grp_sorted[grp_sorted["deep_auc"] >= grp_sorted["ref_auc"]]
        if len(crossed) > 0:
            r0 = crossed.iloc[0]
            cf = f"{float(r0['fraction']):.2f}"
            cn = int(round(float(r0["n_train_mean"])))
        else:
            cf = "none"
            cn = np.nan
        rows.append({
            "deep_model": dm,
            "reference_model": ref_m,
            "crossover_fraction": cf,
            "crossover_n_train": cn,
        })
    return pd.DataFrame(rows)


def interpret_gap(
    d_full_mean: float,
    d_full_ci_lower: float,
    d_full_ci_upper: float,
    slope_mean: float,
    slope_ci_lower: float,
    slope_ci_upper: float,
    deep_model: str = "Deep Model",
    reference_model: str = "RF (Handcrafted)",
    plateau_flag: str = "n/a",
) -> Dict[str, Any]:
    """
    Pre-registered Stage 5 interpretation rule (Section 6E).
    Uses Stage 2 strict CI boundary rule (CI touching zero is NOT significant).

    Outcomes (exact strings):
      1. "deep leads at full size"
      2. "gap closes with more data (small-data effect)"
      3. "gap persists"
      4. "gap widens"
      5. "inconclusive"
    """
    d_full_sig_pos = (not np.isnan(d_full_ci_lower)) and (d_full_ci_lower > 0.0)
    d_full_sig_neg = (not np.isnan(d_full_ci_upper)) and (d_full_ci_upper < 0.0)
    slope_sig_pos = (not np.isnan(slope_ci_lower)) and (slope_ci_lower > 0.0)
    slope_sig_neg = (not np.isnan(slope_ci_upper)) and (slope_ci_upper < 0.0)
    slope_not_sig = (not slope_sig_pos) and (not slope_sig_neg)

    if d_full_sig_pos:
        outcome = "deep leads at full size"
        sentence = (
            f"{deep_model} significantly outperforms {reference_model} at full training size "
            f"(D(1.0) = {d_full_mean:+.3f} [{d_full_ci_lower:+.3f}, {d_full_ci_upper:+.3f}])."
        )
    elif slope_sig_pos and (not d_full_sig_neg):
        outcome = "gap closes with more data (small-data effect)"
        sentence = (
            f"The gap between {deep_model} and {reference_model} shrinks significantly as training data doubles "
            f"(slope = {slope_mean:+.3f} [{slope_ci_lower:+.3f}, {slope_ci_upper:+.3f}] per doubling), "
            f"indicating a small-data effect; at full size D(1.0) = {d_full_mean:+.3f} [{d_full_ci_lower:+.3f}, {d_full_ci_upper:+.3f}]."
        )
    elif slope_not_sig and d_full_sig_neg:
        outcome = "gap persists"
        sentence = (
            f"{reference_model} maintains a significant lead at full training size "
            f"(D(1.0) = {d_full_mean:+.3f} [{d_full_ci_lower:+.3f}, {d_full_ci_upper:+.3f}]) "
            f"with no significant closing trend (slope = {slope_mean:+.3f} [{slope_ci_lower:+.3f}, {slope_ci_upper:+.3f}])."
        )
    elif slope_sig_neg:
        outcome = "gap widens"
        sentence = (
            f"The gap moves significantly against {deep_model} as training data grows "
            f"(slope = {slope_mean:+.3f} [{slope_ci_lower:+.3f}, {slope_ci_upper:+.3f}] per doubling)."
        )
    else:
        outcome = "inconclusive"
        sentence = (
            f"Evidence comparing {deep_model} to {reference_model} across training sizes is inconclusive "
            f"(D(1.0) = {d_full_mean:+.3f} [{d_full_ci_lower:+.3f}, {d_full_ci_upper:+.3f}], "
            f"slope = {slope_mean:+.3f} [{slope_ci_lower:+.3f}, {slope_ci_upper:+.3f}])."
        )

    sentence += f" Plateau status: {plateau_flag}. (Describes observed training size range only; not a forecast.)"

    return {
        "deep_model": deep_model,
        "reference_model": reference_model,
        "outcome": outcome,
        "d_full_mean": float(d_full_mean),
        "d_full_ci_lower": float(d_full_ci_lower),
        "d_full_ci_upper": float(d_full_ci_upper),
        "gap_slope_mean": float(slope_mean),
        "gap_slope_ci_lower": float(slope_ci_lower),
        "gap_slope_ci_upper": float(slope_ci_upper),
        "plateau_flag": plateau_flag,
        "sentence": sentence,
    }


def compute_all_interpretations(
    gap_df: pd.DataFrame,
    trends_df: pd.DataFrame,
) -> pd.DataFrame:
    """Runs `interpret_gap()` for each deep model in the experiment."""
    if len(gap_df) == 0 or len(trends_df) == 0:
        return pd.DataFrame()

    gap_slopes = trends_df[trends_df["kind"] == "gap_slope"].set_index(["model", "reference_model"])
    model_slopes = trends_df[trends_df["kind"] == "model_auc_slope"].set_index("model")

    rows = []
    max_frac = float(gap_df["fraction"].max())
    full_frac = 1.0 if (1.0 in gap_df["fraction"].values) else max_frac

    for (dm, ref_m), grp in gap_df.groupby(["deep_model", "reference_model"]):
        sub_full = grp[grp["fraction"] == full_frac]
        if len(sub_full) == 0:
            sub_full = grp.sort_values("fraction").tail(1)
        r_full = sub_full.iloc[0]

        if (dm, ref_m) in gap_slopes.index:
            gs = gap_slopes.loc[(dm, ref_m)]
            sm, sl, su = float(gs["slope_per_doubling"]), float(gs["slope_ci_lower"]), float(gs["slope_ci_upper"])
        else:
            sm, sl, su = np.nan, np.nan, np.nan

        p_flag = str(model_slopes.loc[dm, "plateau_flag"]) if dm in model_slopes.index else "n/a"

        res = interpret_gap(
            d_full_mean=float(r_full["gap_mean"]),
            d_full_ci_lower=float(r_full["ci_95_lower"]),
            d_full_ci_upper=float(r_full["ci_95_upper"]),
            slope_mean=sm,
            slope_ci_lower=sl,
            slope_ci_upper=su,
            deep_model=dm,
            reference_model=ref_m,
            plateau_flag=p_flag,
        )
        rows.append(res)

    return pd.DataFrame(rows)


def compute_variance_by_size(learning_curve_df: pd.DataFrame) -> pd.DataFrame:
    """Analysis F: Tracks ROC-AUC std across replicates per (model, fraction) and shrinkage vs smallest size."""
    rows = []
    for model, grp in learning_curve_df.groupby("model"):
        grp = grp.sort_values("fraction")
        base_std = float(grp["roc_auc_std"].iloc[0])
        for _, r in grp.iterrows():
            cur_std = float(r["roc_auc_std"])
            reduction_pct = ((base_std - cur_std) / base_std * 100.0) if base_std > 0 else 0.0
            rows.append({
                "model": model,
                "fraction": float(r["fraction"]),
                "n_train_mean": float(r["n_train_mean"]),
                "n_replicates": int(r["n_replicates"]),
                "roc_auc_mean": float(r["roc_auc_mean"]),
                "roc_auc_std": cur_std,
                "std_reduction_vs_smallest_pct": reduction_pct,
                "stability_note": (
                    "baseline_smallest" if abs(float(r["fraction"]) - float(grp["fraction"].iloc[0])) < 1e-9
                    else (f"std reduced by {reduction_pct:.1f}%" if reduction_pct >= 0 else f"std increased by {-reduction_pct:.1f}%")
                ),
            })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 5. Visualization Helpers
# -----------------------------------------------------------------------------
def plot_learning_curves(learning_curve_df: pd.DataFrame, output_path: str):
    """Plots AUC vs n_train on a log2 x-axis with 95% bootstrap CI bands."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(learning_curve_df) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b"]

    models = sorted(learning_curve_df["model"].unique())
    dummy_row = learning_curve_df[learning_curve_df["model"] == "Dummy (prior)"]
    non_dummy = [m for m in models if m != "Dummy (prior)"]

    for idx, m in enumerate(non_dummy):
        sub = learning_curve_df[learning_curve_df["model"] == m].sort_values("n_train_mean")
        col = palette[idx % len(palette)]
        x = sub["n_train_mean"].values
        y = sub["roc_auc_mean"].values
        lo = sub["roc_auc_ci_lower"].values
        hi = sub["roc_auc_ci_upper"].values

        ax.plot(x, y, marker="o", linewidth=2.2, color=col, label=m)
        ax.fill_between(x, lo, hi, color=col, alpha=0.16)

    if len(dummy_row) > 0:
        d_mean = float(dummy_row["roc_auc_mean"].mean())
        ax.axhline(d_mean, color="#7f7f7f", linestyle="--", linewidth=1.5, label=f"Dummy (prior) ({d_mean:.2f})")
    else:
        ax.axhline(0.5, color="#7f7f7f", linestyle="--", linewidth=1.2, alpha=0.7, label="Chance (0.50)")

    # Format log2 x-axis with both n_train and fraction labels
    tick_df = learning_curve_df.groupby("fraction")["n_train_mean"].mean().sort_index()
    ax.set_xscale("log", base=2)
    xticks = tick_df.values
    xlabels = [f"{int(round(n))}\n({int(round(f * 100))}%)" for f, n in tick_df.items()]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=9.5)

    ax.set_xlabel("Training Set Size n_train (log2 scale, with % of Full Training Fold)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Out-of-Fold ROC-AUC (Mean & 95% Bootstrap CI)", fontsize=10.5, fontweight="bold")
    ax.set_title("Stage 5 Learning Curves: Performance vs. Training Size", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_gap_vs_size(gap_df: pd.DataFrame, output_path: str):
    """Plots D(f) = AUC(deep) - AUC(reference) with 95% CIs against training size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(gap_df) == 0:
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    palette = ["#1f77b4", "#9467bd", "#d62728", "#8c564b"]

    for idx, (dm, grp) in enumerate(gap_df.groupby("deep_model")):
        sub = grp.sort_values("n_train_mean")
        col = palette[idx % len(palette)]
        x = sub["n_train_mean"].values
        y = sub["gap_mean"].values
        lo = sub["ci_95_lower"].values
        hi = sub["ci_95_upper"].values

        ax.plot(x, y, marker="o", linewidth=2.2, color=col, label=f"{dm} - {sub['reference_model'].iloc[0]}")
        ax.fill_between(x, lo, hi, color=col, alpha=0.16)

    ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.3, label="Parity (Gap = 0)")
    tick_df = gap_df.groupby("fraction")["n_train_mean"].mean().sort_index()
    ax.set_xscale("log", base=2)
    ax.set_xticks(tick_df.values)
    ax.set_xticklabels([f"{int(round(n))}\n({int(round(f * 100))}%)" for f, n in tick_df.items()])

    ax.set_xlabel("Training Set Size n_train (log2 scale)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("ROC-AUC Difference D(f) = Deep - Reference", fontsize=10.5, fontweight="bold")
    ax.set_title("Performance Gap vs. Training Size (with 95% Paired Bootstrap CI)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_slope_comparison(trends_df: pd.DataFrame, output_path: str):
    """Bar chart of per-model ROC-AUC slope per doubling of training data with 95% CIs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = trends_df[trends_df["kind"] == "model_auc_slope"].sort_values("slope_per_doubling", ascending=True)
    if len(sub) == 0:
        return

    fig, ax = plt.subplots(figsize=(9, max(4, len(sub) * 0.7)))
    y_pos = np.arange(len(sub))
    means = sub["slope_per_doubling"].values
    err_lo = np.maximum(0.0, means - sub["slope_ci_lower"].values)
    err_hi = np.maximum(0.0, sub["slope_ci_upper"].values - means)

    colors = ["#2ca02c" if not is_deep_model(m) else "#1f77b4" for m in sub["model"].values]
    ax.barh(y_pos, means, xerr=[err_lo, err_hi], color=colors, alpha=0.8, capsize=4, edgecolor="#222222")
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["model"].values, fontsize=10)
    ax.set_xlabel("ROC-AUC Gain per Doubling of Training Data (OLS Slope & 95% CI)", fontsize=10, fontweight="bold")
    ax.set_title("Data Hunger: Learning-Curve Slope per Doubling (Observed Range Only)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 6. Full OOF Rebuild & `--reuse_full_oof` Validation
# -----------------------------------------------------------------------------
def validate_reuse_full_oof(
    reuse_oof_path: str,
    expected_base_seed: int,
    expected_n_splits: int,
    expected_n_repeats: int,
    expected_location_ids: Sequence[str],
) -> Optional[pd.DataFrame]:
    """
    Validates an existing Stage 1 or Stage 4 OOF file before reusing fraction=1.0 predictions.
    Rejects (returns None + prints warning) if splits, seeds, or locations mismatch.
    """
    if not os.path.exists(reuse_oof_path):
        print(f"[Warning] --reuse_full_oof file not found at {reuse_oof_path}; ignoring.")
        return None

    oof_dir = os.path.dirname(os.path.abspath(reuse_oof_path))
    cfg_candidates = [
        os.path.join(oof_dir, "run_config.json"),
        os.path.join(os.path.dirname(oof_dir), "run_config.json"),
    ]
    cfg = None
    for cp in cfg_candidates:
        if os.path.exists(cp):
            with open(cp, "r") as f:
                cfg = json.load(f)
            break

    if cfg is None:
        print(f"[Warning] --reuse_full_oof rejected: could not find run_config.json next to {reuse_oof_path} to verify seeds/splits.")
        return None

    # Handle Stage 1 ('base_seed', 'n_splits', 'n_repeats') and Stage 4 ('base_seed_confirm', 'n_splits_confirm', 'n_repeats_confirm')
    seed_val = cfg.get("base_seed_confirm", cfg.get("base_seed"))
    splits_val = cfg.get("n_splits_confirm", cfg.get("n_splits"))
    repeats_val = cfg.get("n_repeats_confirm", cfg.get("n_repeats"))

    if (
        seed_val != expected_base_seed
        or splits_val != expected_n_splits
        or repeats_val < expected_n_repeats
    ):
        print(
            f"[Warning] --reuse_full_oof rejected due to split mismatch! "
            f"File has (seed={seed_val}, n_splits={splits_val}, n_repeats={repeats_val}), "
            f"expected (seed={expected_base_seed}, n_splits={expected_n_splits}, n_repeats>={expected_n_repeats})."
        )
        return None

    df = pd.read_csv(reuse_oof_path)
    df_locs = set(df["location_id"].astype(str).unique())
    if df_locs != set(str(x) for x in expected_location_ids):
        print("[Warning] --reuse_full_oof rejected: location_ids do not match current dataset.")
        return None

    return df[df["repeat"] < expected_n_repeats].copy()


def rebuild_stage5_outputs(
    oof_path: str,
    output_dir: str,
    reference_model: str = "RF (Handcrafted)",
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
    fit_power_law: bool = False,
    run_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Rebuilds all Stage 5 tables, interpretations, and charts from oof_predictions.csv.gz."""
    if not os.path.exists(oof_path):
        raise FileNotFoundError(f"OOF predictions file not found at {oof_path}")

    os.makedirs(output_dir, exist_ok=True)
    oof_df = pd.read_csv(oof_path, compression="gzip" if oof_path.endswith(".gz") else None)

    # A. Learning curves
    lc_df, boot_by_frac = compute_stage5_bootstraps(
        oof_df, n_bootstraps=n_bootstraps, base_seed=base_seed, threshold=threshold
    )
    lc_df.to_csv(os.path.join(output_dir, "learning_curve.csv"), index=False)

    # B. Gap analysis
    gap_df = compute_gap_analysis(lc_df, boot_by_frac, reference_model=reference_model)
    gap_df.to_csv(os.path.join(output_dir, "gap_analysis.csv"), index=False)

    # C. Trends & slopes
    trends_df = compute_trends_and_slopes(
        lc_df, gap_df, boot_by_frac, fit_power_law=fit_power_law
    )
    trends_df.to_csv(os.path.join(output_dir, "gap_trend.csv"), index=False)

    # D. Crossovers
    crossover_df = compute_crossovers(gap_df)
    crossover_df.to_csv(os.path.join(output_dir, "crossover.csv"), index=False)

    # E. Interpretations
    interp_df = compute_all_interpretations(gap_df, trends_df)
    interp_df.to_csv(os.path.join(output_dir, "interpretation.csv"), index=False)
    with open(os.path.join(output_dir, "interpretation.txt"), "w") as f:
        if len(interp_df) > 0:
            for _, r in interp_df.iterrows():
                f.write(f"[{r['deep_model']} vs {r['reference_model']}] => {r['outcome']}\n")
                f.write(f"  {r['sentence']}\n\n")
        else:
            f.write("No deep models evaluated against reference model.\n")

    # F. Variance by size
    var_df = compute_variance_by_size(lc_df)
    var_df.to_csv(os.path.join(output_dir, "variance_by_size.csv"), index=False)

    # Plots
    plot_learning_curves(lc_df, os.path.join(output_dir, "learning_curves.png"))
    plot_gap_vs_size(gap_df, os.path.join(output_dir, "gap_vs_size.png"))
    plot_slope_comparison(trends_df, os.path.join(output_dir, "slope_comparison.png"))

    if run_config is not None:
        with open(os.path.join(output_dir, "run_config.json"), "w") as f:
            json.dump(run_config, f, indent=2)

    return {
        "learning_curve": lc_df,
        "gap_analysis": gap_df,
        "gap_trend": trends_df,
        "crossover": crossover_df,
        "interpretation": interp_df,
        "variance": var_df,
    }

"""
Model/eval_cloud.py
-------------------
Library for Stage 3: Cloud-Resilience Stress Test.
Evaluates how satellite mining detection performance degrades as optical (Sentinel-2 NDVI)
observations are lost to clouds, and tests whether fusing optical with radar (Sentinel-1 VH)
provides measurable resilience over single-sensor models.

Key design decisions and scientific principles:
1. Realistic Cloud-Loss Simulation:
   Real satellite processing pipelines do not set cloudy months to zero; they mark them as
   missing, apply linear interpolation with nearest-value edge handling, and recompute derived
   temporal features (deltas, rolling means). We replicate this exact pipeline:
     Raw NDVI with simulated gaps -> Linear interpolation -> Recomputed delta & rolling features.
   Only the optical NDVI channels change; SAR radar channels (which penetrate clouds) remain untouched.

2. Determinism and Exact Pairing Across Models:
   Masking masks depend strictly on (base_seed, pattern, k, draw, location_id) using a cryptographic
   hash. Every model configuration sees the exact same corrupted versions of each location in each condition,
   enabling paired bootstrap hypothesis testing.

3. Efficient Stacked Testing (Fit Once, Predict All Conditions):
   Retraining models per condition is unnecessary and computationally intractable. Models are fit
   once per fold, then evaluate all masked conditions in a single stacked test array. Scalers are
   fitted strictly on training data, guaranteeing zero leakage from the stacked test conditions.

4. Train-Only Augmentation:
   Augmented copies are generated strictly from the training indices of the current fold.
   No test location is ever augmented or seen during scaler fitting or training.

5. Replicate-Level and Location-Level Bootstrap:
   A replicate is defined as a unique (repeat, draw) combination. For statistical inference,
   test locations are resampled with replacement (cluster bootstrap across locations), and scores
   are averaged across replicates, properly reflecting test-set sampling variability.
"""

import hashlib
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# Set sandbox-safe environment variables BEFORE importing tensorflow/keras
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".keras_temp")
    )
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr

from sklearn.preprocessing import StandardScaler

# Import public functions from Stage 1 and Stage 2
from eval_protocol import (
    MODEL_REGISTRY,
    _fast_auc,
    _get_m03,
    calculate_metrics,
    load_dataset,
    repeated_stratified_kfold,
    rescale_features,
)
from eval_ablation import (
    compute_verdict,
    resolve_handcrafted_columns,
    resolve_sequence_channels,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")

DEFAULT_MODELS = ["Attention Fusion", "RF (Handcrafted)"]
DEFAULT_CONFIGS = ["fused_clean", "ndvi_clean", "vh_clean", "fused_aug"]
DEFAULT_PATTERNS = ["random", "block"]
DEFAULT_LEVELS = [0, 1, 2, 3, 4, 5, 6, 8]


# -----------------------------------------------------------------------------
# 1. Derived Feature Re-implementation
# -----------------------------------------------------------------------------
def compute_deltas(seq: np.ndarray) -> np.ndarray:
    """
    Computes month-to-month changes for a sequence.
    seq: shape (timesteps, channels)
    First month has no prior comparison, so delta is strictly 0.0.
    """
    deltas = np.zeros_like(seq)
    deltas[1:] = seq[1:] - seq[:-1]
    return deltas


def compute_rolling_mean(seq: np.ndarray, window: int = 3) -> np.ndarray:
    """
    Computes trailing rolling mean with an expanding window at the start.
    seq: shape (timesteps, channels)
    Months 0 and 1 use 1- and 2-month windows so values are not artificially depressed.
    """
    n = seq.shape[0]
    out = np.zeros_like(seq)
    for t in range(n):
        start = max(0, t - window + 1)
        out[t] = seq[start:t + 1].mean(axis=0)
    return out


# -----------------------------------------------------------------------------
# 2. Raw-Gap Reconstruction and Verification
# -----------------------------------------------------------------------------
def reconstruct_raw_gaps(
    timeseries_csv: Optional[str] = None,
    features_npz_path: Optional[str] = None,
    cleaning_report_csv: Optional[str] = None,
    features_npz: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Rebuilds raw NDVI array (N, 12) with NaNs at missing months, and observed_mask (N, 12)
    (True where raw NDVI was observed). Aligned to location order in features_sequences.npz.

    Verifies that interpolating raw NDVI reproduces features_sequences.npz channel 0 (atol=1e-5).
    For any location that mismatches, falls back to cleaned series (treating all months observed) and warns.
    If > 5% mismatch, raises RuntimeError.

    Returns:
      (raw_ndvi, observed_mask, reconstruction_report_df)
    """
    if features_npz_path is None:
        features_npz_path = features_npz
    if timeseries_csv is None:
        timeseries_csv = os.path.join(DATA_DIR, "timeseries_data.csv")
    if features_npz_path is None:
        features_npz_path = os.path.join(DATA_DIR, "features_sequences.npz")

    feat_data = np.load(features_npz_path, allow_pickle=True)
    location_ids = list(feat_data["location_ids"])
    X_feat = feat_data["X"]
    n_locations = len(location_ids)

    ts_df = pd.read_csv(timeseries_csv)
    all_months = sorted(ts_df["year_month"].unique())

    raw_ndvi = np.zeros((n_locations, 12), dtype=float)
    observed_mask = np.zeros((n_locations, 12), dtype=bool)
    report_rows = []
    mismatch_ids = []

    # Map location_id in timeseries_data for fast retrieval
    ts_grouped = dict(tuple(ts_df.groupby("location_id")))

    for idx, lid in enumerate(location_ids):
        target_ndvi = X_feat[idx, :, 0]
        group = ts_grouped.get(lid)

        if group is None:
            # Fallback if location not in timeseries_data
            raw_ndvi[idx] = target_ndvi.copy()
            observed_mask[idx] = np.ones(12, dtype=bool)
            mismatch_ids.append(lid)
            report_rows.append({
                "location_id": lid,
                "reconstructed_match": False,
                "fallback_used": True,
                "original_missing_ndvi": 0,
            })
            continue

        group_indexed = group.set_index("year_month").reindex(all_months)
        raw_vals = group_indexed["ndvi"].to_numpy(dtype=float)
        obs = ~np.isnan(raw_vals)

        # Interpolate using the cleaning rule
        s = pd.Series(raw_vals)
        interp_vals = s.interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)

        # Check numerical agreement with features_sequences.npz
        if np.allclose(interp_vals, target_ndvi, atol=1e-5):
            raw_ndvi[idx] = raw_vals
            observed_mask[idx] = obs
            orig_missing = int((~obs).sum())
            report_rows.append({
                "location_id": lid,
                "reconstructed_match": True,
                "fallback_used": False,
                "original_missing_ndvi": orig_missing,
            })
        else:
            # Fallback for mismatched location
            raw_ndvi[idx] = target_ndvi.copy()
            observed_mask[idx] = np.ones(12, dtype=bool)
            mismatch_ids.append(lid)
            report_rows.append({
                "location_id": lid,
                "reconstructed_match": False,
                "fallback_used": True,
                "original_missing_ndvi": 0,
            })

    report_df = pd.DataFrame(report_rows)
    n_mismatch = len(mismatch_ids)
    mismatch_pct = (n_mismatch / n_locations) * 100.0

    print(f"[Reconstruction] Verified {n_locations} locations from {timeseries_csv}:")
    print(f"  Exact reconstruction match: {n_locations - n_mismatch}/{n_locations} ({100.0 - mismatch_pct:.1f}%)")
    if n_mismatch > 0:
        print(f"  Fallback used for {n_mismatch} locations ({mismatch_pct:.1f}%): {mismatch_ids[:5]}...")

    if mismatch_pct > 5.0:
        raise RuntimeError(
            f"Raw NDVI reconstruction mismatch exceeds 5% threshold: {n_mismatch}/{n_locations} ({mismatch_pct:.1f}%). "
            f"Check consistency between timeseries_data.csv and features_sequences.npz."
        )

    return raw_ndvi, observed_mask, report_df


# -----------------------------------------------------------------------------
# 3. Deterministic Masking Function
# -----------------------------------------------------------------------------
def get_location_seed(base_seed: int, pattern: str, k: int, draw: int, loc_id: str) -> int:
    """Computes deterministic 32-bit uint seed from condition and location identity."""
    key = f"{base_seed}_{pattern}_{k}_{draw}_{loc_id}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def mask_single_ndvi(
    raw_ndvi_row: np.ndarray,
    obs_mask_row: np.ndarray,
    pattern: str,
    k: int,
    loc_rng: np.random.Generator,
) -> Tuple[np.ndarray, int, int]:
    """
    Masks k months of NDVI for a single location.
    Guarantees:
      - Always keeps at least 2 observed months per location.
      - Block pattern selects a contiguous window.
      - Random pattern only masks currently observed months.
    Returns: (masked_raw_row, k_eff, total_missing_ndvi)
    """
    obs_indices = np.where(obs_mask_row)[0]
    n_obs = len(obs_indices)
    max_maskable = max(0, n_obs - 2)

    if k == 0 or max_maskable == 0:
        return raw_ndvi_row.copy(), 0, 12 - n_obs

    k_target = min(k, max_maskable)
    masked_raw = raw_ndvi_row.copy()

    if pattern == "random":
        chosen = loc_rng.choice(obs_indices, size=k_target, replace=False)
        masked_raw[chosen] = np.nan
        k_eff = k_target
    elif pattern == "block":
        if k >= 12:
            win_indices = np.arange(12)
        else:
            win_start = loc_rng.integers(0, 12 - k + 1)
            win_indices = np.arange(win_start, win_start + k)

        obs_in_window = [idx for idx in win_indices if obs_mask_row[idx]]
        if len(obs_in_window) > max_maskable:
            chosen = obs_in_window[:max_maskable]
        else:
            chosen = obs_in_window

        masked_raw[chosen] = np.nan
        k_eff = len(chosen)
    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    total_missing = 12 - (n_obs - k_eff)
    return masked_raw, k_eff, total_missing


def mask_ndvi(
    raw_ndvi: np.ndarray,
    observed_mask: np.ndarray,
    pattern: str,
    k: int,
    base_seed: int,
    draw: int,
    location_ids: List[str],
    original_X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Masks k months of NDVI across a set of locations, interpolates gaps,
    recomputes derived optical features, and reassembles the full 6 channels.

    Parameters:
      raw_ndvi: (N, 12) un-interpolated NDVI array with NaNs.
      observed_mask: (N, 12) boolean mask of observed months.
      pattern: 'random' or 'block'.
      k: number of months to mask.
      base_seed, draw: deterministic seed components.
      location_ids: (N,) identifiers.
      original_X: (N, 12, 6) original unscaled feature sequence.

    Returns:
      (new_X (N, 12, 6), k_eff_arr (N,), total_missing_ndvi_arr (N,))
    """
    n_locs = len(location_ids)

    # Fast path for k=0: return original X exactly
    if k == 0:
        k_eff_arr = np.zeros(n_locs, dtype=int)
        total_missing_arr = np.array([int((~observed_mask[i]).sum()) for i in range(n_locs)], dtype=int)
        return original_X.copy(), k_eff_arr, total_missing_arr

    new_X = np.zeros_like(original_X)
    k_eff_arr = np.zeros(n_locs, dtype=int)
    total_missing_arr = np.zeros(n_locs, dtype=int)

    for i, lid in enumerate(location_ids):
        loc_seed = get_location_seed(base_seed, pattern, k, draw, str(lid))
        loc_rng = np.random.default_rng(loc_seed)

        masked_raw, k_eff, tot_miss = mask_single_ndvi(
            raw_ndvi[i], observed_mask[i], pattern, k, loc_rng
        )
        k_eff_arr[i] = k_eff
        total_missing_arr[i] = tot_miss

        # Linear interpolation with limit_direction="both" (edge gaps filled with nearest real value)
        s = pd.Series(masked_raw)
        interp_ndvi = s.interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)

        # Recompute derived optical features
        delta_ndvi = compute_deltas(interp_ndvi[:, None])[:, 0]
        roll_ndvi = compute_rolling_mean(interp_ndvi[:, None], window=3)[:, 0]

        # Assemble channels: NDVI channels modified, VH channels copied unchanged
        new_X[i, :, 0] = interp_ndvi
        new_X[i, :, 1] = original_X[i, :, 1]         # vh_backscatter
        new_X[i, :, 2] = delta_ndvi
        new_X[i, :, 3] = original_X[i, :, 3]         # delta_vh_backscatter
        new_X[i, :, 4] = roll_ndvi
        new_X[i, :, 5] = original_X[i, :, 5]         # roll3_vh_backscatter

    return new_X, k_eff_arr, total_missing_arr


# -----------------------------------------------------------------------------
# 4. Augmentation (Training Data Only)
# -----------------------------------------------------------------------------
def generate_training_augmentation(
    raw_ndvi: np.ndarray,
    observed_mask: np.ndarray,
    original_X: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    location_ids: List[str],
    base_seed: int,
    repeat_idx: int = 0,
    fold_idx: int = 0,
    aug_copies: int = 2,
    aug_kmax: int = 4,
    repeat: Optional[int] = None,
    fold: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates augmented training copies strictly from the training indices of the current fold.
    For each copy, a random pattern ('random' or 'block') and k in 0..aug_kmax is drawn.
    Returns: (X_tr_augmented, y_tr_augmented)
    """
    if repeat is not None:
        repeat_idx = repeat
    if fold is not None:
        fold_idx = fold
    tr_loc_ids = [location_ids[i] for i in tr_idx]
    n_tr = len(tr_idx)

    X_aug_list = [original_X[tr_idx]]
    y_aug_list = [y[tr_idx]]

    for copy_idx in range(aug_copies):
        copy_X = np.zeros((n_tr, 12, 6), dtype="float32")

        for i, (orig_i, lid) in enumerate(zip(tr_idx, tr_loc_ids)):
            aug_seed = get_location_seed(base_seed + 1000 * repeat_idx + fold_idx, "aug", copy_idx, 0, str(lid))
            loc_rng = np.random.default_rng(aug_seed)

            pattern = loc_rng.choice(["random", "block"])
            k = loc_rng.integers(0, aug_kmax + 1)

            masked_raw, _, _ = mask_single_ndvi(
                raw_ndvi[orig_i], observed_mask[orig_i], pattern, k, loc_rng
            )
            s = pd.Series(masked_raw)
            interp_ndvi = s.interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)

            delta_ndvi = compute_deltas(interp_ndvi[:, None])[:, 0]
            roll_ndvi = compute_rolling_mean(interp_ndvi[:, None], window=3)[:, 0]

            copy_X[i, :, 0] = interp_ndvi
            copy_X[i, :, 1] = original_X[orig_i, :, 1]
            copy_X[i, :, 2] = delta_ndvi
            copy_X[i, :, 3] = original_X[orig_i, :, 3]
            copy_X[i, :, 4] = roll_ndvi
            copy_X[i, :, 5] = original_X[orig_i, :, 5]

        X_aug_list.append(copy_X)
        y_aug_list.append(y[tr_idx])

    X_tr_full = np.concatenate(X_aug_list, axis=0)
    y_tr_full = np.concatenate(y_aug_list, axis=0)

    return X_tr_full, y_tr_full


# -----------------------------------------------------------------------------
# 5. Efficient Stacked Condition Generation
# -----------------------------------------------------------------------------
def build_stacked_test_conditions(
    raw_ndvi: np.ndarray,
    observed_mask: np.ndarray,
    original_X: np.ndarray,
    te_idx: np.ndarray,
    location_ids: List[str],
    base_seed: int,
    patterns: List[str],
    levels: List[int],
    n_draws: int,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[Tuple[str, int, int]]]:
    """
    Generates and stacks all test conditions into one single array (N_test * N_conditions, 12, 6).
    Enables fitting once and predicting all conditions in one call without retraining.

    Returns:
      (X_te_stacked, metadata_records, conditions_list)
    """
    te_loc_ids = [location_ids[i] for i in te_idx]
    te_raw_ndvi = raw_ndvi[te_idx]
    te_obs_mask = observed_mask[te_idx]
    te_orig_X = original_X[te_idx]
    n_te = len(te_idx)

    stacked_arrays = []
    metadata_records = []
    conditions_list = []

    for pattern in patterns:
        for k in levels:
            draw_count = 1 if k == 0 else n_draws
            for draw in range(draw_count):
                cond_key = (pattern, k, draw)
                conditions_list.append(cond_key)

                X_cond, k_eff_arr, tot_miss_arr = mask_ndvi(
                    raw_ndvi=te_raw_ndvi,
                    observed_mask=te_obs_mask,
                    pattern=pattern,
                    k=k,
                    base_seed=base_seed,
                    draw=draw,
                    location_ids=te_loc_ids,
                    original_X=te_orig_X,
                )
                stacked_arrays.append(X_cond)

                for i, lid in enumerate(te_loc_ids):
                    metadata_records.append({
                        "loc_index": te_idx[i],
                        "location_id": str(lid),
                        "pattern": pattern,
                        "k": k,
                        "draw": draw,
                        "k_eff": int(k_eff_arr[i]),
                        "total_missing_ndvi": int(tot_miss_arr[i]),
                    })

    X_te_stacked = np.concatenate(stacked_arrays, axis=0)
    return X_te_stacked, metadata_records, conditions_list


# -----------------------------------------------------------------------------
# 6. Model Training & Prediction on Stacked Conditions
# -----------------------------------------------------------------------------
def fit_and_predict_stacked(
    model_name: str,
    config: str,
    X_tr_full: np.ndarray,
    y_tr_full: np.ndarray,
    X_te_stacked: np.ndarray,
    seed: int,
    feature_names: List[str],
    quick: bool = False,
) -> np.ndarray:
    """
    Fits model once on training data (with selected channels/features), then predicts
    on the entire stacked test array in a single batch.

    Configs:
      - fused_clean: variant fused_derived, trained on clean
      - ndvi_clean:  variant ndvi_derived, trained on clean
      - vh_clean:    variant vh_derived, trained on clean
      - fused_aug:   variant fused_derived, trained on augmented
    """
    variant_map = {
        "fused_clean": "fused_derived",
        "ndvi_clean": "ndvi_derived",
        "vh_clean": "vh_derived",
        "fused_aug": "fused_derived",
    }
    variant = variant_map[config]

    model_fn = MODEL_REGISTRY[model_name]

    if "Handcrafted" in model_name:
        m03 = _get_m03()
        # Extract handcrafted features from train and stacked test
        X_hc_tr, feat_names_hc = m03.extract_handcrafted_features(X_tr_full)
        X_hc_te, _ = m03.extract_handcrafted_features(X_te_stacked)

        hc_col_map = resolve_handcrafted_columns(feat_names_hc)
        active_cols = hc_col_map[variant]
        col_indices = [feat_names_hc.index(c) for c in active_cols]

        hc_tr_sub = X_hc_tr[:, col_indices]
        hc_te_sub = X_hc_te[:, col_indices]

        # Standardize strictly on training partition
        sc = StandardScaler().fit(hc_tr_sub)
        hc_tr_sc = sc.transform(hc_tr_sub)
        hc_te_sc = sc.transform(hc_te_sub)

        return model_fn(
            X_tr=hc_tr_sc,
            y_tr=y_tr_full,
            X_te=hc_te_sc,
            seed=seed,
            X_hc_tr=hc_tr_sc,
            X_hc_te=hc_te_sc,
            quick=quick,
        )
    else:
        # Sequence models: subset channels then scale on train
        seq_ch_map = resolve_sequence_channels(feature_names)
        active_channels = seq_ch_map[variant]
        ch_indices = [feature_names.index(ch) for ch in active_channels]

        X_tr_sub = X_tr_full[:, :, ch_indices]
        X_te_sub = X_te_stacked[:, :, ch_indices]

        X_tr_sc, X_te_sc, _ = rescale_features(X_tr_sub, X_te_sub)

        return model_fn(
            X_tr=X_tr_sc,
            y_tr=y_tr_full,
            X_te=X_te_sc,
            seed=seed,
            quick=quick,
        )


# -----------------------------------------------------------------------------
# 7. Analyses A-F
# -----------------------------------------------------------------------------
def compute_stage3_summary(
    oof_df: pd.DataFrame,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Computes Degradation Curves (Analysis A) and Robustness Summary (Analysis B).

    Replicate = unique (repeat, draw) combination.
    Location-level cluster bootstrap over locations is averaged across replicates.
    """
    models = sorted(oof_df["model"].unique())
    configs = sorted(oof_df["config"].unique())
    patterns = sorted(oof_df["pattern"].unique())
    levels = sorted(oof_df["k"].unique())

    # Create replicate column = f"{repeat}_{draw}"
    oof_df = oof_df.copy()
    oof_df["replicate"] = oof_df["repeat"].astype(str) + "_" + oof_df["draw"].astype(str)
    replicates = sorted(oof_df["replicate"].unique())

    unique_locations = np.array(sorted(oof_df["location_id"].unique()))
    n_locations = len(unique_locations)
    loc_to_idx = {lid: i for i, lid in enumerate(unique_locations)}

    rng = np.random.default_rng(base_seed)
    boot_indices = rng.choice(n_locations, size=(n_bootstraps, n_locations), replace=True)

    # Pre-structure prediction arrays: data_map[(m, cfg, pat, k)][rep] = (y_t, y_p)
    data_map: Dict[Tuple[str, str, str, int], Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for m in models:
        for cfg in configs:
            for pat in patterns:
                for k in levels:
                    key = (m, cfg, pat, k)
                    data_map[key] = {}
                    sub_key = oof_df[(oof_df["model"] == m) & (oof_df["config"] == cfg) &
                                     (oof_df["pattern"] == pat) & (oof_df["k"] == k)]
                    if len(sub_key) == 0:
                        continue
                    for rep in sub_key["replicate"].unique():
                        sub_rep = sub_key[sub_key["replicate"] == rep]
                        y_t = np.zeros(n_locations, dtype=int)
                        y_p = np.zeros(n_locations, dtype=float)
                        for row in sub_rep.itertuples():
                            idx = loc_to_idx[row.location_id]
                            y_t[idx] = int(row.y_true)
                            y_p[idx] = float(row.y_prob)
                        data_map[key][rep] = (y_t, y_p)

    boot_auc_map: Dict[Tuple[str, str, str, int], np.ndarray] = {}
    degradation_rows = []

    for m in models:
        for cfg in configs:
            for pat in patterns:
                for k in levels:
                    key = (m, cfg, pat, k)
                    rep_dict = data_map.get(key, {})
                    if not rep_dict:
                        continue

                    # Bootstrap distribution of mean AUC across replicates
                    b_aucs = np.zeros(n_bootstraps)
                    for b in range(n_bootstraps):
                        b_idx = boot_indices[b]
                        rep_vals = []
                        for rep in rep_dict:
                            y_t_f, y_p_f = rep_dict[rep]
                            val = _fast_auc(y_t_f[b_idx], y_p_f[b_idx])
                            if not np.isnan(val):
                                rep_vals.append(val)
                        b_aucs[b] = np.mean(rep_vals) if rep_vals else np.nan
                    boot_auc_map[key] = b_aucs

                    # Metrics per replicate
                    rep_metrics = []
                    sub_key = oof_df[(oof_df["model"] == m) & (oof_df["config"] == cfg) &
                                     (oof_df["pattern"] == pat) & (oof_df["k"] == k)]
                    for rep in rep_dict:
                        y_t_f, y_p_f = rep_dict[rep]
                        res = calculate_metrics(y_t_f, y_p_f, threshold=threshold)
                        rep_metrics.append(res)

                    rep_res_df = pd.DataFrame(rep_metrics)
                    mean_auc = float(rep_res_df["roc_auc"].mean())
                    std_auc = float(rep_res_df["roc_auc"].std()) if len(rep_res_df) > 1 else 0.0

                    mean_f1 = float(rep_res_df["f1"].mean())
                    std_f1 = float(rep_res_df["f1"].std()) if len(rep_res_df) > 1 else 0.0

                    valid_b = b_aucs[~np.isnan(b_aucs)]
                    ci_l = float(np.percentile(valid_b, 2.5)) if len(valid_b) > 0 else np.nan
                    ci_u = float(np.percentile(valid_b, 97.5)) if len(valid_b) > 0 else np.nan

                    mean_tot_miss = float(sub_key["total_missing_ndvi"].mean())

                    degradation_rows.append({
                        "model": m,
                        "config": cfg,
                        "pattern": pat,
                        "k": k,
                        "mean_total_missing_ndvi": mean_tot_miss,
                        "roc_auc_mean": mean_auc,
                        "roc_auc_std": std_auc,
                        "roc_auc_ci_lower": ci_l,
                        "roc_auc_ci_upper": ci_u,
                        "roc_auc_display": f"{mean_auc:.3f} [{ci_l:.3f}, {ci_u:.3f}]",
                        "f1_mean": mean_f1,
                        "f1_std": std_f1,
                    })

    degradation_df = pd.DataFrame(degradation_rows)

    # Analysis B: Robustness summary
    robustness_rows = []
    for m in models:
        for cfg in configs:
            for pat in patterns:
                sub_dg = degradation_df[(degradation_df["model"] == m) &
                                        (degradation_df["config"] == cfg) &
                                        (degradation_df["pattern"] == pat)]
                if len(sub_dg) == 0:
                    continue

                row_k0 = sub_dg[sub_dg["k"] == 0]
                row_k4 = sub_dg[sub_dg["k"] == 4]

                auc_k0 = float(row_k0["roc_auc_mean"].values[0]) if len(row_k0) > 0 else np.nan
                auc_k4 = float(row_k4["roc_auc_mean"].values[0]) if len(row_k4) > 0 else np.nan

                auc_drop = auc_k0 - auc_k4 if not np.isnan(auc_k0) and not np.isnan(auc_k4) else np.nan
                retention = (auc_k4 / auc_k0) * 100.0 if not np.isnan(auc_k0) and auc_k0 > 0 else np.nan
                worst_auc = float(sub_dg["roc_auc_mean"].min())

                robustness_rows.append({
                    "model": m,
                    "config": cfg,
                    "pattern": pat,
                    "auc_at_k0": auc_k0,
                    "auc_at_k4": auc_k4,
                    "auc_drop_k0_minus_k4": auc_drop,
                    "retention_pct": retention,
                    "worst_auc_across_levels": worst_auc,
                    "display": f"k0={auc_k0:.3f} -> k4={auc_k4:.3f} (drop {auc_drop:+.3f}, ret {retention:.1f}%)",
                })

    robustness_df = pd.DataFrame(robustness_rows)

    boot_dict = {f"{m}::{cfg}::{pat}::{k}": boot_auc_map[(m, cfg, pat, k)]
                 for (m, cfg, pat, k) in boot_auc_map}

    return degradation_df, robustness_df, boot_dict


def compute_paired_comparisons_at_k(
    boot_dict: Dict[str, np.ndarray],
    degradation_df: pd.DataFrame,
    selected_k: List[int] = [2, 4, 6],
) -> pd.DataFrame:
    """
    Analysis C: Paired bootstrap comparisons at selected k in {2, 4, 6} plus k=0.
    Comparisons:
      - fused_clean vs ndvi_clean
      - fused_clean vs vh_clean
      - fused_aug vs fused_clean
    """
    models = sorted(degradation_df["model"].unique())
    patterns = sorted(degradation_df["pattern"].unique())

    rows = []
    for model in models:
        for pat in patterns:
            # Check k=0 comparison: fused_aug vs fused_clean
            k0_aug_key = f"{model}::fused_aug::{pat}::0"
            k0_clean_key = f"{model}::fused_clean::{pat}::0"

            if k0_aug_key in boot_dict and k0_clean_key in boot_dict:
                b_aug = boot_dict[k0_aug_key]
                b_clean = boot_dict[k0_clean_key]
                diff = b_aug - b_clean
                valid_d = diff[~np.isnan(diff)]
                mean_d = float(np.mean(valid_d)) if len(valid_d) > 0 else np.nan
                ci_l = float(np.percentile(valid_d, 2.5)) if len(valid_d) > 0 else np.nan
                ci_u = float(np.percentile(valid_d, 97.5)) if len(valid_d) > 0 else np.nan
                p_gt = float(np.mean(valid_d > 0)) if len(valid_d) > 0 else np.nan

                verdict = compute_verdict(ci_l, ci_u, positive_label="aug helps clean", negative_label="aug hurts clean")

                rows.append({
                    "model": model,
                    "pattern": pat,
                    "k": 0,
                    "comparison": "fused_aug vs fused_clean",
                    "model_A": "fused_aug",
                    "model_B": "fused_clean",
                    "mean_auc_diff": mean_d,
                    "ci_95_lower": ci_l,
                    "ci_95_upper": ci_u,
                    "prob_A_gt_B": p_gt,
                    "verdict": verdict,
                    "summary_display": f"{mean_d:+.3f} [{ci_l:+.3f}, {ci_u:+.3f}]",
                })

            for k_val in selected_k:
                comps = [
                    ("fused_clean vs ndvi_clean", "fused_clean", "ndvi_clean", "fusion helps", "fusion hurts"),
                    ("fused_clean vs vh_clean", "fused_clean", "vh_clean", "fusion helps", "fusion hurts"),
                    ("fused_aug vs fused_clean", "fused_aug", "fused_clean", "aug helps", "aug hurts"),
                ]

                for comp_label, mod_a, mod_b, pos_v, neg_v in comps:
                    key_a = f"{model}::{mod_a}::{pat}::{k_val}"
                    key_b = f"{model}::{mod_b}::{pat}::{k_val}"

                    if key_a not in boot_dict or key_b not in boot_dict:
                        continue

                    b_a = boot_dict[key_a]
                    b_b = boot_dict[key_b]
                    diff = b_a - b_b
                    valid_d = diff[~np.isnan(diff)]

                    if len(valid_d) > 0:
                        mean_d = float(np.mean(valid_d))
                        ci_l = float(np.percentile(valid_d, 2.5))
                        ci_u = float(np.percentile(valid_d, 97.5))
                        p_gt = float(np.mean(valid_d > 0))
                    else:
                        mean_d, ci_l, ci_u, p_gt = np.nan, np.nan, np.nan, np.nan

                    verdict = compute_verdict(ci_l, ci_u, positive_label=pos_v, negative_label=neg_v)

                    rows.append({
                        "model": model,
                        "pattern": pat,
                        "k": k_val,
                        "comparison": comp_label,
                        "model_A": mod_a,
                        "model_B": mod_b,
                        "mean_auc_diff": mean_d,
                        "ci_95_lower": ci_l,
                        "ci_95_upper": ci_u,
                        "prob_A_gt_B": p_gt,
                        "verdict": verdict,
                        "summary_display": f"{mean_d:+.3f} [{ci_l:+.3f}, {ci_u:+.3f}]",
                    })

    return pd.DataFrame(rows)


def compute_crossover_points(degradation_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analysis D: Finds the first k at which fused_clean mean AUC falls below vh_clean mean AUC.
    Descriptive only (no statistical verdict).
    """
    models = sorted(degradation_df["model"].unique())
    patterns = sorted(degradation_df["pattern"].unique())

    rows = []
    for model in models:
        for pat in patterns:
            sub = degradation_df[(degradation_df["model"] == model) & (degradation_df["pattern"] == pat)]
            fused_sub = sub[sub["config"] == "fused_clean"].set_index("k")["roc_auc_mean"]
            vh_sub = sub[sub["config"] == "vh_clean"].set_index("k")["roc_auc_mean"]

            common_k = sorted(set(fused_sub.index).intersection(set(vh_sub.index)))
            crossover_k = "none"
            fused_val = np.nan
            vh_val = np.nan

            for k in common_k:
                f_auc = fused_sub[k]
                v_auc = vh_sub[k]
                if f_auc < v_auc:
                    crossover_k = str(k)
                    fused_val = float(f_auc)
                    vh_val = float(v_auc)
                    break

            rows.append({
                "model": model,
                "pattern": pat,
                "crossover_k": crossover_k,
                "fused_clean_auc": fused_val,
                "vh_clean_auc": vh_val,
            })

    return pd.DataFrame(rows)


def compute_degradation_by_country(
    oof_df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Analysis E: Per-country view of ROC-AUC at k=0 and k=4 (random pattern).
    """
    models = sorted(oof_df["model"].unique())
    configs = sorted(oof_df["config"].unique())
    countries = sorted([c for c in oof_df["country"].unique() if pd.notna(c) and str(c) != "nan"])

    rows = []
    for model in models:
        for cfg in configs:
            for country in countries:
                sub_c = oof_df[(oof_df["model"] == model) & (oof_df["config"] == cfg) &
                               (oof_df["country"] == country) & (oof_df["pattern"] == "random")]
                if len(sub_c) == 0:
                    continue

                locs = sub_c.drop_duplicates(subset=["location_id"])
                n_mining = int((locs["y_true"] == 1).sum())
                n_nonmining = int((locs["y_true"] == 0).sum())

                # If country has only one class, AUC is undefined (NaN)
                if n_mining == 0 or n_nonmining == 0:
                    auc_k0 = np.nan
                    auc_k4 = np.nan
                else:
                    sub_k0 = sub_c[sub_c["k"] == 0]
                    sub_k4 = sub_c[sub_c["k"] == 4]

                    auc_k0 = calculate_metrics(sub_k0["y_true"].values, sub_k0["y_prob"].values, threshold=threshold)["roc_auc"] if len(sub_k0) > 0 else np.nan
                    auc_k4 = calculate_metrics(sub_k4["y_true"].values, sub_k4["y_prob"].values, threshold=threshold)["roc_auc"] if len(sub_k4) > 0 else np.nan

                auc_drop = auc_k0 - auc_k4 if not np.isnan(auc_k0) and not np.isnan(auc_k4) else np.nan

                rows.append({
                    "model": model,
                    "config": cfg,
                    "country": country,
                    "n_mining": n_mining,
                    "n_nonmining": n_nonmining,
                    "auc_at_k0": auc_k0,
                    "auc_at_k4": auc_k4,
                    "auc_drop": auc_drop,
                })

    return pd.DataFrame(rows)


def compute_real_gap_analyses(
    oof_df: pd.DataFrame,
    reconstruction_report_df: pd.DataFrame,
    input_locations_csv: Optional[str] = None,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str]]:
    """
    Analysis F: Real-gap analysis (no simulation).
      1. Buckets locations by actual original missing NDVI count (0, 1-2, 3-4) and evaluates k=0 AUC.
      2. Evaluates correlation of real missingness with ground-truth label.
      3. Issues warning if missing NDVI counts correlate with mining label.
    """
    if input_locations_csv is None:
        input_locations_csv = os.path.join(DATA_DIR, "input_locations.csv")

    meta_df = pd.read_csv(input_locations_csv)
    loc_meta = dict(zip(meta_df["location_id"].astype(str), meta_df["label"].astype(int)))
    loc_country = dict(zip(meta_df["location_id"].astype(str), meta_df["country"].astype(str)))

    # Merge original missingness
    recon_dict = dict(zip(reconstruction_report_df["location_id"], reconstruction_report_df["original_missing_ndvi"]))

    # 1. Bucket locations: 0, 1-2, 3-4
    def get_bucket(miss_count):
        if miss_count == 0:
            return "0 missing months"
        elif 1 <= miss_count <= 2:
            return "1-2 missing months"
        else:
            return "3-4 missing months"

    oof_k0 = oof_df[oof_df["k"] == 0].copy()
    oof_k0["orig_missing_ndvi"] = oof_k0["location_id"].map(recon_dict).fillna(0).astype(int)
    oof_k0["bucket"] = oof_k0["orig_missing_ndvi"].apply(get_bucket)

    bucket_order = ["0 missing months", "1-2 missing months", "3-4 missing months"]
    bucket_rows = []
    models = sorted(oof_k0["model"].unique())
    configs = sorted(oof_k0["config"].unique())

    for model in models:
        for cfg in configs:
            sub = oof_k0[(oof_k0["model"] == model) & (oof_k0["config"] == cfg)]
            for bkt in bucket_order:
                sub_bkt = sub[sub["bucket"] == bkt]
                locs = sub_bkt.drop_duplicates(subset=["location_id"])
                n_locs = len(locs)
                n_mining = int((locs["y_true"] == 1).sum()) if n_locs > 0 else 0
                n_nonmining = int((locs["y_true"] == 0).sum()) if n_locs > 0 else 0

                if n_mining > 0 and n_nonmining > 0:
                    metrics = calculate_metrics(sub_bkt["y_true"].values, sub_bkt["y_prob"].values, threshold=threshold)
                    auc_val = metrics["roc_auc"]
                    acc_val = metrics["accuracy"]
                else:
                    auc_val = np.nan
                    acc_val = calculate_metrics(sub_bkt["y_true"].values, sub_bkt["y_prob"].values, threshold=threshold)["accuracy"] if n_locs > 0 else np.nan

                bucket_rows.append({
                    "model": model,
                    "config": cfg,
                    "bucket": bkt,
                    "n_locations": n_locs,
                    "n_mining": n_mining,
                    "n_nonmining": n_nonmining,
                    "k0_auc": auc_val,
                    "k0_accuracy": acc_val,
                })

    bucket_df = pd.DataFrame(bucket_rows)

    # 2. Missingness-label check
    check_rows = []
    recon_df = reconstruction_report_df.copy()
    recon_df["label"] = recon_df["location_id"].map(loc_meta)
    recon_df["country"] = recon_df["location_id"].map(loc_country)

    y_all = recon_df["label"].values
    miss_all = recon_df["original_missing_ndvi"].values
    auc_overall = _fast_auc(y_all, miss_all.astype(float))
    r_overall, p_overall = pointbiserialr(y_all, miss_all)

    warning_msg = None
    needs_warning = False

    check_rows.append({
        "cohort": "Overall (All Locations)",
        "n_samples": len(recon_df),
        "missingness_auc": auc_overall,
        "point_biserial_r": r_overall,
        "p_value": p_overall,
    })

    if auc_overall < 0.40 or auc_overall > 0.60:
        needs_warning = True

    for c, grp in recon_df.groupby("country"):
        if len(grp) >= 20 and len(grp["label"].unique()) > 1:
            c_y = grp["label"].values
            c_miss = grp["original_missing_ndvi"].values
            c_auc = _fast_auc(c_y, c_miss.astype(float))
            c_r, c_p = pointbiserialr(c_y, c_miss)
            check_rows.append({
                "cohort": str(c),
                "n_samples": len(grp),
                "missingness_auc": c_auc,
                "point_biserial_r": c_r,
                "p_value": c_p,
            })
            if c_auc < 0.40 or c_auc > 0.60:
                needs_warning = True

    check_df = pd.DataFrame(check_rows)

    if needs_warning:
        warning_msg = (
            "WARNING: Cloud-gap counts correlate with the label. "
            "Models might exploit interpolation artefacts instead of real change."
        )

    return bucket_df, check_df, warning_msg


# -----------------------------------------------------------------------------
# 8. Visualization Generators
# -----------------------------------------------------------------------------
def plot_degradation_curves(
    degradation_df: pd.DataFrame,
    output_path: str,
):
    """
    Plots AUC vs k degradation curves with bootstrap CI bands.
    Two subplots (random pattern, block pattern) per model family.
    """
    import matplotlib.pyplot as plt

    models = sorted(degradation_df["model"].unique())
    patterns = ["random", "block"]
    configs = ["fused_clean", "ndvi_clean", "vh_clean", "fused_aug"]
    colors = {
        "fused_clean": "#1f77b4",  # Blue
        "ndvi_clean": "#2ca02c",   # Green
        "vh_clean": "#ff7f0e",     # Orange
        "fused_aug": "#9467bd",    # Purple
    }

    n_models = len(models)
    fig, axes = plt.subplots(n_models, 2, figsize=(14, 5 * n_models), squeeze=False)

    for row_idx, model in enumerate(models):
        for col_idx, pat in enumerate(patterns):
            ax = axes[row_idx, col_idx]

            for cfg in configs:
                sub = degradation_df[(degradation_df["model"] == model) &
                                     (degradation_df["config"] == cfg) &
                                     (degradation_df["pattern"] == pat)].sort_values("k")
                if len(sub) == 0:
                    continue

                k_vals = sub["k"].values
                means = sub["roc_auc_mean"].values
                ci_l = sub["roc_auc_ci_lower"].values
                ci_u = sub["roc_auc_ci_upper"].values

                ax.plot(k_vals, means, marker="o", label=cfg, color=colors.get(cfg, "gray"), linewidth=2)
                ax.fill_between(k_vals, ci_l, ci_u, color=colors.get(cfg, "gray"), alpha=0.15)

            ax.set_title(f"{model} - {pat.capitalize()} Cloud Outages", fontsize=12, fontweight="bold")
            ax.set_xlabel("Masked Optical Months (k)", fontsize=10, fontweight="bold")
            ax.set_ylabel("ROC-AUC (95% Bootstrap CI)", fontsize=10, fontweight="bold")
            ax.set_ylim(0.40, 0.90)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.axhline(0.5, color="gray", linestyle="--", alpha=0.7)
            if col_idx == 0:
                ax.legend(loc="lower left", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_retention_k4(
    robustness_df: pd.DataFrame,
    output_path: str,
):
    """
    Generates a grouped bar chart of AUC retention percentage at k=4.
    """
    import matplotlib.pyplot as plt

    df_plot = robustness_df[robustness_df["pattern"] == "random"].copy()
    if len(df_plot) == 0:
        return

    models = sorted(df_plot["model"].unique())
    configs = ["fused_clean", "ndvi_clean", "vh_clean", "fused_aug"]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    width = 0.8 / len(configs)

    for i, cfg in enumerate(configs):
        vals = []
        for m in models:
            sub = df_plot[(df_plot["model"] == m) & (df_plot["config"] == cfg)]
            vals.append(sub["retention_pct"].values[0] if len(sub) > 0 else 0.0)

        pos = x - 0.4 + (i + 0.5) * width
        ax.bar(pos, vals, width, label=cfg, color=colors[i % len(colors)], alpha=0.85, edgecolor="black", linewidth=0.8)

    ax.set_ylabel("ROC-AUC Retention at k=4 (%)", fontsize=11, fontweight="bold")
    ax.set_title("Cloud-Loss Retention at k=4 (Random Pattern)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.axhline(100, color="gray", linestyle="--", alpha=0.7)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_missingness_vs_label(
    bucket_df: pd.DataFrame,
    output_path: str,
):
    """
    Plots original missing-NDVI count vs. class share per bucket.
    """
    import matplotlib.pyplot as plt

    # Look at clean fused model's unique buckets
    sub = bucket_df.drop_duplicates(subset=["bucket"]).copy()
    if len(sub) == 0:
        return

    buckets = sub["bucket"].values
    n_mining = sub["n_mining"].values
    n_nonmining = sub["n_nonmining"].values
    total = n_mining + n_nonmining
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_mining = np.where(total > 0, (n_mining / total) * 100.0, 0.0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(buckets, pct_mining, color="#3b528b", alpha=0.85, edgecolor="black", width=0.5)

    for bar, pct, tot in zip(bars, pct_mining, total):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{pct:.1f}%\n(n={tot})", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Mining Site Share (%)", fontsize=10, fontweight="bold")
    ax.set_title("Ground-Truth Mining Prevalence by Natural Cloud Gap Bucket", fontsize=11, fontweight="bold", pad=12)
    ax.set_ylim(0, max(pct_mining.max() + 15, 75))
    ax.axhline(50, color="gray", linestyle="--", alpha=0.7, label="Balanced (50%)")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 9. Rebuild Stage 3 Outputs from OOF Predictions File
# -----------------------------------------------------------------------------
def rebuild_stage3_outputs(
    oof_path: str,
    output_dir: str,
    reconstruction_report_df: Optional[pd.DataFrame] = None,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
    run_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rebuilds all Stage 3 ablation tables and figures directly from oof_predictions.csv.gz.
    """
    if not os.path.exists(oof_path):
        raise FileNotFoundError(f"OOF predictions file not found at {oof_path}")

    os.makedirs(output_dir, exist_ok=True)
    oof_df = pd.read_csv(oof_path, compression="gzip" if oof_path.endswith(".gz") else None)

    # 1. Degradation curves & Robustness summary
    degradation_df, robustness_df, boot_dict = compute_stage3_summary(
        oof_df, n_bootstraps=n_bootstraps, base_seed=base_seed, threshold=threshold
    )
    degradation_df.to_csv(os.path.join(output_dir, "degradation_curve.csv"), index=False)
    robustness_df.to_csv(os.path.join(output_dir, "robustness_summary.csv"), index=False)

    # 2. Paired comparisons at selected k
    paired_df = compute_paired_comparisons_at_k(boot_dict, degradation_df, selected_k=[2, 4, 6])
    paired_df.to_csv(os.path.join(output_dir, "paired_comparisons_at_k.csv"), index=False)

    # 3. Crossover points
    crossover_df = compute_crossover_points(degradation_df)
    crossover_df.to_csv(os.path.join(output_dir, "crossover_points.csv"), index=False)

    # 4. Degradation by country
    country_df = compute_degradation_by_country(oof_df, threshold=threshold)
    country_df.to_csv(os.path.join(output_dir, "degradation_by_country.csv"), index=False)

    # 5. Real-gap analyses
    if reconstruction_report_df is None:
        recon_path = os.path.join(output_dir, "reconstruction_report.csv")
        if os.path.exists(recon_path):
            reconstruction_report_df = pd.read_csv(recon_path)
        else:
            _, _, reconstruction_report_df = reconstruct_raw_gaps()
            reconstruction_report_df.to_csv(recon_path, index=False)

    bucket_df, check_df, warning_msg = compute_real_gap_analyses(
        oof_df, reconstruction_report_df, threshold=threshold
    )
    bucket_df.to_csv(os.path.join(output_dir, "real_gap_buckets.csv"), index=False)
    check_df.to_csv(os.path.join(output_dir, "missingness_label_check.csv"), index=False)

    # 6. Plots
    plot_degradation_curves(degradation_df, os.path.join(output_dir, "degradation_curves.png"))
    plot_retention_k4(robustness_df, os.path.join(output_dir, "retention_k4.png"))
    plot_missingness_vs_label(bucket_df, os.path.join(output_dir, "missingness_vs_label.png"))

    # 7. Config
    if run_config is not None:
        with open(os.path.join(output_dir, "run_config.json"), "w") as f:
            json.dump(run_config, f, indent=2)

    return {
        "degradation": degradation_df,
        "robustness": robustness_df,
        "paired": paired_df,
        "crossover": crossover_df,
        "by_country": country_df,
        "buckets": bucket_df,
        "missingness_check": check_df,
        "warning_msg": warning_msg,
    }

"""
Model/eval_interpret.py
-----------------------
Library for Stage 7: Temporal Attention Interpretability, Faithfulness Testing, and Case Studies.

Why this library exists and key design choices (plain-language guide):
1. Why Attention Weights Are NOT Automatically an Explanation:
   In LSTM + Attention and Transformer + Attention architectures, the sequence encoder mixes
   information across all 12 months BEFORE the TemporalAttention layer scores each month.
   Therefore, a high attention weight on month t only shows where the pooling layer reads from
   the hidden states—not necessarily which month's raw satellite INPUT drove the prediction.
   We must test attention's faithfulness empirically rather than assuming it explains decisions.

2. Why Explanations Must Be Cross-Fitted:
   Inspecting attention or gradient attributions on a model trained on that very same site produces
   overconfident, memorised explanations. By using repeated stratified k-fold cross-validation,
   every site's explanation comes strictly from models that NEVER saw that site during training
   or scaling. Every site is explained once per (repeat, seed) replicate.

3. Why the Deletion Test Needs a Neutral Baseline (and Why Two Baselines):
   To test whether high-attention months truly matter, we progressively mask the top-k ranked months
   and measure how fast predicted confidence collapses. Replacing removed months with arbitrary values
   would push inputs off-manifold; instead we test TWO neutral replacements in scaled space:
     - "interp" (primary): linear interpolation across remaining months (edge-filled), approximating
       how cloud gaps are filled in preprocessing (approximation: derived channels are not recomputed).
     - "mean": replacing masked months with 0.0 (the training-fold mean).
   Comparing both checks whether conclusions depend on the occlusion baseline choice.

4. Why Sanity-Check Models (Adebayo-Style):
   A visual saliency map or attention curve can look plausible even when weights are random or
   learned on noise. Comparing trained attention against an untrained random-initialisation model
   and a label-shuffled model verifies whether attention actually reflects learned mining signal.

5. Why Faithfulness Verdict Thresholds & Case-Study Selection Rules Are Fixed in Advance:
   Fixing `FAITHFULNESS_THRESHOLDS` and deterministic, attention-free case-study rules in code
   BEFORE seeing results prevents cherry-picking flattering examples or shifting criteria post-hoc.
   The thresholds in `FAITHFULNESS_THRESHOLDS` are conventions rather than universal standards.
"""

import hashlib
import json
import os
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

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
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow import keras

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")

from eval_protocol import (
    _fast_auc,
    calculate_metrics,
    load_dataset,
    repeated_stratified_kfold,
    rescale_features,
)
from eval_ablation import compute_verdict
from eval_cloud import reconstruct_raw_gaps
from eval_models import (
    DEFAULT_CONFIGS,
    FAMILY_META,
    _infer_family_from_model_label,
    _stratified_val_tail_order,
    build_neural_model_from_config,
    extract_handcrafted_safe,
    normalize_config,
)

# -----------------------------------------------------------------------------
# Pre-Registered Faithfulness Verdict Thresholds & Supported Models
# -----------------------------------------------------------------------------
# These thresholds are fixed conventions for deciding faithfulness—NOT universal standards.
FAITHFULNESS_THRESHOLDS: Dict[str, Any] = {
    "min_spearman_occlusion_ci_lower": 0.3,
    "require_both_baselines": True,
    "baselines": ("interp", "mean"),
    "attention_required_sentence": (
        "Attention weights describe where the model pools information, "
        "not necessarily which months caused the decision."
    ),
    "note": "Thresholds are pre-registered project conventions, not universal standards.",
}

SUPPORTED_ATTENTION_MODELS = [
    "LSTM + Attention",
    "Transformer + Attention",
    "Hybrid LSTM",
    "Hybrid Transformer",
]

IG_CHANNEL_COLS = [
    "ig_abs_ndvi",
    "ig_abs_vh",
    "ig_abs_delta_ndvi",
    "ig_abs_delta_vh",
    "ig_abs_roll_ndvi",
    "ig_abs_roll_vh",
]


# -----------------------------------------------------------------------------
# 1. Dynamic Channel Resolution & Model/Config Helpers
# -----------------------------------------------------------------------------
def resolve_channel_roles(feature_names: Sequence[str]) -> Dict[str, int]:
    """
    Maps semantic satellite channel roles to column indices using `feature_names` only,
    so nothing in Stage 7 ever depends on hardcoded channel ordering.
    """
    fnames = [str(f).lower().strip() for f in feature_names]
    roles: Dict[str, int] = {}

    for idx, name in enumerate(fnames):
        is_delta = name.startswith("delta_")
        is_roll = name.startswith("roll")
        has_ndvi = "ndvi" in name
        has_vh = "vh" in name

        if has_ndvi and not is_delta and not is_roll and "ndvi" not in roles:
            roles["ndvi"] = idx
        elif has_vh and not is_delta and not is_roll and "vh" not in roles:
            roles["vh"] = idx
        elif has_ndvi and is_delta and "delta_ndvi" not in roles:
            roles["delta_ndvi"] = idx
        elif has_vh and is_delta and "delta_vh" not in roles:
            roles["delta_vh"] = idx
        elif has_ndvi and is_roll and "roll_ndvi" not in roles:
            roles["roll_ndvi"] = idx
        elif has_vh and is_roll and "roll_vh" not in roles:
            roles["roll_vh"] = idx

    required = ["ndvi", "vh", "delta_ndvi", "delta_vh", "roll_ndvi", "roll_vh"]
    missing = [r for r in required if r not in roles]
    if missing:
        raise ValueError(
            f"Could not resolve channel roles {missing} from feature_names={list(feature_names)}"
        )
    return roles


def find_latest_stage4_file(filename: str) -> Optional[str]:
    """Finds the newest Stage 4 artifact (`decision.json` or `best_configs.json`)."""
    s4_root = os.path.join(SCRIPT_DIR, "results", "stage4")
    if not os.path.exists(s4_root):
        return None
    # Newest REAL run by file modification time. Skips smoke_* and _* folders, which
    # would otherwise win a reverse-alphabetical sort ('s' > '2') and shadow real runs.
    hits = []
    for d in os.listdir(s4_root):
        if d.startswith("smoke_") or d.startswith("_"):
            continue
        cand = os.path.join(s4_root, d, filename)
        if os.path.isfile(cand):
            hits.append(cand)
    return max(hits, key=os.path.getmtime) if hits else None


def resolve_stage7_models(
    requested_models: Optional[Sequence[str]] = None,
    decision_json_path: Optional[str] = None,
    config_source: str = "tuned",
    best_configs_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str]]:
    """
    Resolves requested models and hyperparameters from Stage 4 artifacts.
    Rejects models without a TemporalAttention layer cleanly.
    """
    avail_canon = {k.lower(): k for k in FAMILY_META}
    dec_path = decision_json_path if decision_json_path else find_latest_stage4_file("decision.json")

    if requested_models is None or len(requested_models) == 0:
        default_fam = None
        if dec_path and os.path.exists(dec_path):
            with open(dec_path, "r") as f:
                dec = json.load(f)
            rec = dec.get("recommended_deployed", {})
            default_fam = rec.get("family") or (
                _infer_family_from_model_label(str(rec.get("model"))) if rec.get("model") else None
            )
            if default_fam not in FAMILY_META or not FAMILY_META[default_fam].get("exposes_attention", False):
                print(
                    f"[Warning] decision.json recommended '{default_fam}', which does not expose temporal attention. "
                    "Falling back to 'LSTM + Attention'."
                )
                default_fam = "LSTM + Attention"
        else:
            print(
                f"[Warning] Stage 4 decision.json not found (checked: {dec_path}). "
                "Falling back to default model ['LSTM + Attention']."
            )
            dec_path = None
            default_fam = "LSTM + Attention"
        requested_list = [default_fam]
    else:
        requested_list = list(requested_models)

    best_path = best_configs_path if best_configs_path else (
        find_latest_stage4_file("best_configs.json") if config_source == "tuned" else None
    )
    best_map: Dict[str, Any] = {}
    if config_source == "tuned":
        if best_path and os.path.exists(best_path):
            with open(best_path, "r") as f:
                best_map = json.load(f)
        else:
            print(
                f"[Warning] config_source='tuned' requested, but best_configs.json not found "
                f"(checked: {best_path}). Falling back to DEFAULT_CONFIGS."
            )
            best_path = None

    specs: List[Dict[str, Any]] = []
    for req in requested_list:
        req_clean = req.strip()
        for sfx in (" (tuned)", " (default)"):
            if req_clean.endswith(sfx):
                req_clean = req_clean[: -len(sfx)]
        canon = req_clean if req_clean in FAMILY_META else avail_canon.get(req_clean.lower())
        if canon is None:
            raise ValueError(f"Unknown model '{req}'. Supported attention models: {SUPPORTED_ATTENTION_MODELS}")

        meta = FAMILY_META[canon]
        if not meta.get("exposes_attention", False):
            raise ValueError(
                f"Model '{canon}' does not expose a TemporalAttention layer and cannot be used in Stage 7. "
                f"Choose from: {SUPPORTED_ATTENTION_MODELS}."
            )

        if config_source == "tuned" and canon in best_map:
            cfg = normalize_config(canon, best_map[canon].get("hyperparameters", {}))
            c_src = "tuned"
        else:
            if config_source == "tuned" and best_path is not None:
                print(f"[Info] '{canon}' absent from {os.path.basename(best_path)}; using DEFAULT_CONFIGS.")
            cfg = normalize_config(canon, DEFAULT_CONFIGS[canon])
            c_src = "default" if config_source == "default" else "default_fallback"

        specs.append({
            "model": canon,
            "config_source": c_src,
            "config": cfg,
            "config_hash": hashlib.sha256(
                json.dumps({"family": canon, "params": cfg}, sort_keys=True).encode("utf-8")
            ).hexdigest()[:12],
            "is_hybrid": bool(meta.get("is_hybrid", False)),
        })

    return specs, dec_path, best_path


# -----------------------------------------------------------------------------
# 2. Keras Section: Training Wrapper, Attention Extraction & Integrated Gradients
# -----------------------------------------------------------------------------
def train_attention_model(
    family: str,
    config: Dict[str, Any],
    X_seq_tr_sc: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    X_hc_tr_sc: Optional[np.ndarray] = None,
    quick: bool = False,
    epochs_override: Optional[int] = None,
    train_weights: bool = True,
) -> keras.Model:
    """
    Trains an attention-based Keras model (sequence-only or hybrid) using the EXACT
    Stage 4 recipe in `eval_models.fit_and_predict_config` so results align within ~0.03 AUC.
    When `train_weights=False` ("random_init" sanity model), builds the seeded model without fitting.
    """
    keras.backend.clear_session()
    keras.utils.set_random_seed(int(seed))

    t_steps, n_feat = X_seq_tr_sc.shape[1], X_seq_tr_sc.shape[2]
    is_hybrid = bool(FAMILY_META[family]["is_hybrid"])
    n_hc = X_hc_tr_sc.shape[1] if (is_hybrid and X_hc_tr_sc is not None) else 22

    model = build_neural_model_from_config(family, config, t=t_steps, f=n_feat, n_hc=n_hc)
    if not train_weights:
        return model

    n_pos = int(np.sum(y_tr == 1))
    n_neg = len(y_tr) - n_pos
    if n_pos == 0 or n_neg == 0:
        class_weight = {0: 1.0, 1: 1.0}
    else:
        class_weight = {0: len(y_tr) / (2.0 * n_neg), 1: len(y_tr) / (2.0 * n_pos)}

    if epochs_override is not None:
        epochs = int(epochs_override)
    elif quick:
        epochs = 3
    else:
        epochs = 60

    patience = 8 if epochs >= 20 else 2
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", patience=patience, restore_best_weights=True
    )
    batch_size = int(config.get("batch_size", 32))

    order = _stratified_val_tail_order(y_tr, seed=seed, val_frac=0.15)
    y_fit = y_tr[order].astype("float32")
    if is_hybrid:
        if X_hc_tr_sc is None:
            raise ValueError(f"Hybrid model '{family}' requires X_hc_tr_sc.")
        x_fit: Any = [X_seq_tr_sc[order], X_hc_tr_sc[order]]
    else:
        x_fit = X_seq_tr_sc[order]

    model.fit(
        x_fit,
        y_fit,
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[stop],
        verbose=0,
    )
    return model


def make_sequence_predict_fn(
    model: keras.Model,
    X_hc_fixed: Optional[np.ndarray] = None,
    batch_size: int = 256,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Wraps a Keras model into a generic `predict_fn(X_seq) -> probs (n,)` callable.
    For hybrid models, repeats or aligns `X_hc_fixed` automatically when batching
    multiple perturbations per site (e.g., occlusion or deletion variants).
    """
    is_hybrid = isinstance(model.inputs, list) and len(model.inputs) == 2

    def _predict_fn(X_seq: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X_seq, dtype="float32")
        if not is_hybrid:
            return model.predict(X_arr, batch_size=batch_size, verbose=0).ravel().astype("float32")
        if X_hc_fixed is None:
            raise ValueError("Hybrid predict_fn requires X_hc_fixed.")
        n_seq = len(X_arr)
        n_hc = len(X_hc_fixed)
        if n_seq == n_hc:
            hc_in = X_hc_fixed
        elif n_seq % n_hc == 0:
            rep = n_seq // n_hc
            hc_in = np.repeat(X_hc_fixed, rep, axis=0)
        else:
            raise ValueError(f"Cannot align X_seq length {n_seq} with X_hc_fixed length {n_hc}.")
        return model.predict([X_arr, hc_in], batch_size=batch_size, verbose=0).ravel().astype("float32")

    return _predict_fn


def extract_attention_keras(
    model: keras.Model,
    X_seq_sc: np.ndarray,
    X_hc_sc: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts probabilities (n,) and temporal attention weights (n, T) via Stage 4 `get_attention`."""
    from eval_models import get_attention

    is_hybrid = isinstance(model.inputs, list) and len(model.inputs) == 2
    model_in = [X_seq_sc, X_hc_sc] if is_hybrid else X_seq_sc
    probs, weights = get_attention(model, model_in)
    return probs.ravel().astype("float32"), weights.astype("float32")


def _safe_logit_tf(probs: tf.Tensor, eps: float = 1e-6) -> tf.Tensor:
    """Smooth differentiable probability->logit transform avoiding flat clipping gradients."""
    p_safe = probs * (1.0 - 2.0 * eps) + eps
    return tf.math.log(p_safe / (1.0 - p_safe))


def _safe_logit_np(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_safe = np.asarray(probs, dtype=np.float64) * (1.0 - 2.0 * eps) + eps
    return np.log(p_safe / (1.0 - p_safe))


def compute_integrated_gradients(
    model: keras.Model,
    X_seq_sc: np.ndarray,
    X_hc_sc: Optional[np.ndarray] = None,
    ig_steps: int = 50,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Computes Integrated Gradients (midpoint Riemann quadrature) on the model's LOGIT
    against the all-zero baseline (training mean in standardized space) using tf.GradientTape.

    For hybrid models, gradients are taken wrt BOTH inputs jointly so completeness holds across
    (sequence + handcrafted features), and branch mass shares are returned for limitation reporting.
    """
    n_samples, t_steps, n_feat = X_seq_sc.shape
    is_hybrid = isinstance(model.inputs, list) and len(model.inputs) == 2
    base_seq = np.zeros_like(X_seq_sc, dtype="float32")

    if is_hybrid:
        if X_hc_sc is None:
            raise ValueError("Hybrid model requires X_hc_sc for Integrated Gradients.")
        base_hc = np.zeros_like(X_hc_sc, dtype="float32")
    else:
        base_hc = None

    alphas = (np.arange(ig_steps, dtype="float32") + 0.5) / float(ig_steps)

    # Accumulate gradients over mini-batches to keep memory bounded
    attr_seq = np.zeros((n_samples, t_steps, n_feat), dtype="float32")
    attr_hc = np.zeros_like(X_hc_sc, dtype="float32") if is_hybrid else None
    sum_grad_seq = np.zeros((n_samples, t_steps, n_feat), dtype="float32")
    sum_grad_hc = np.zeros_like(X_hc_sc, dtype="float32") if is_hybrid else None

    for start in range(0, n_samples, batch_size):
        end = min(n_samples, start + batch_size)
        x_s_b = X_seq_sc[start:end]
        b_s_b = base_seq[start:end]
        diff_s = x_s_b - b_s_b

        if is_hybrid:
            x_h_b = X_hc_sc[start:end]
            b_h_b = base_hc[start:end]
            diff_h = x_h_b - b_h_b

        acc_s = np.zeros_like(x_s_b, dtype="float32")
        acc_h = np.zeros_like(x_h_b, dtype="float32") if is_hybrid else None

        for alpha in alphas:
            step_s = tf.convert_to_tensor(b_s_b + float(alpha) * diff_s, dtype=tf.float32)
            if is_hybrid:
                step_h = tf.convert_to_tensor(b_h_b + float(alpha) * diff_h, dtype=tf.float32)
                with tf.GradientTape() as tape:
                    tape.watch([step_s, step_h])
                    preds = model([step_s, step_h], training=False)
                    target = _safe_logit_tf(tf.reshape(preds, (-1,)))
                gs, gh = tape.gradient(target, [step_s, step_h])
                if gs is not None:
                    acc_s += gs.numpy()
                if gh is not None:
                    acc_h += gh.numpy()
            else:
                with tf.GradientTape() as tape:
                    tape.watch(step_s)
                    preds = model(step_s, training=False)
                    target = _safe_logit_tf(tf.reshape(preds, (-1,)))
                gs = tape.gradient(target, step_s)
                if gs is not None:
                    acc_s += gs.numpy()

        avg_gs = acc_s / float(ig_steps)
        sum_grad_seq[start:end] = avg_gs
        attr_seq[start:end] = diff_s * avg_gs
        if is_hybrid and sum_grad_hc is not None and attr_hc is not None:
            avg_gh = acc_h / float(ig_steps)
            sum_grad_hc[start:end] = avg_gh
            attr_hc[start:end] = diff_h * avg_gh

    # Completeness verification against logit(x) - logit(baseline)
    if is_hybrid:
        p_x = model([X_seq_sc, X_hc_sc], training=False).numpy().ravel()
        p_b = model([base_seq, base_hc], training=False).numpy().ravel()
        attr_sum = attr_seq.sum(axis=(1, 2)) + attr_hc.sum(axis=1)
        seq_abs_mass = float(np.abs(attr_seq).sum())
        hc_abs_mass = float(np.abs(attr_hc).sum())
        tot_abs = seq_abs_mass + hc_abs_mass
        hc_share = float(hc_abs_mass / tot_abs) if tot_abs > 0 else 0.0
    else:
        p_x = model(X_seq_sc, training=False).numpy().ravel()
        p_b = model(base_seq, training=False).numpy().ravel()
        attr_sum = attr_seq.sum(axis=(1, 2))
        seq_abs_mass = float(np.abs(attr_seq).sum())
        hc_abs_mass = 0.0
        hc_share = 0.0

    delta_logit = _safe_logit_np(p_x) - _safe_logit_np(p_b)
    rel_errors = np.abs(attr_sum - delta_logit) / np.maximum(np.abs(delta_logit), 1e-4)
    mean_rel_error = float(np.mean(rel_errors)) if len(rel_errors) > 0 else 0.0

    return {
        "attr_seq": attr_seq,
        "attr_hc": attr_hc,
        "rel_errors": rel_errors,
        "mean_rel_error": mean_rel_error,
        "seq_abs_mass": seq_abs_mass,
        "hc_abs_mass": hc_abs_mass,
        "hc_branch_share": hc_share,
    }


# -----------------------------------------------------------------------------
# 3. Model-Agnostic Explanation Primitives (Occlusion, Baselines, Deletion, Perm)
# -----------------------------------------------------------------------------
def apply_baseline_replacement(
    X_seq: np.ndarray,
    remove_mask: np.ndarray,
    baseline: str = "interp",
) -> np.ndarray:
    """
    Replaces removed months (`remove_mask == True`) with a neutral baseline in SCALED space.

    Parameters:
      X_seq: array of shape (N, T, F) or (T, F).
      remove_mask: boolean array of shape (N, T) or (T,) where True marks months to remove.
      baseline:
        - "interp": linear interpolation across kept months per channel separately, with
          limit_direction='both' edge extrapolation (nearest remaining month). At least 1 month
          must remain kept; if all T are masked, falls back to zeros.
        - "mean": replaces removed months with 0.0 (training mean in standardized space).
    """
    is_single = X_seq.ndim == 2
    X_in = X_seq[np.newaxis, :, :] if is_single else np.asarray(X_seq, dtype="float32")
    mask_in = remove_mask[np.newaxis, :] if remove_mask.ndim == 1 else np.asarray(remove_mask, dtype=bool)

    out = X_in.copy()
    if baseline == "mean":
        out[mask_in] = 0.0
        return out[0] if is_single else out
    elif baseline != "interp":
        raise ValueError(f"Unknown baseline '{baseline}'. Must be 'interp' or 'mean'.")

    n, t_steps, n_feat = out.shape
    t_grid = np.arange(t_steps, dtype=float)
    for i in range(n):
        keep = ~mask_in[i]
        if keep.all():
            continue
        if not keep.any():
            out[i] = 0.0
            continue
        xp = np.flatnonzero(keep).astype(float)
        miss = np.flatnonzero(mask_in[i])
        for f_idx in range(n_feat):
            fp = out[i, keep, f_idx]
            out[i, miss, f_idx] = np.interp(miss.astype(float), xp, fp)

    return out[0] if is_single else out


def compute_occlusion_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_seq_sc: np.ndarray,
    orig_probs: Optional[np.ndarray] = None,
    baseline: str = "interp",
) -> np.ndarray:
    """
    Computes single-month leave-one-out occlusion importance for every site and month:
      drop_t = p_class(original) - p_class(month t replaced by baseline)
    where p_class is the predicted probability of the class predicted at 0.5.
    """
    n_samples, t_steps, n_feat = X_seq_sc.shape
    p0 = np.asarray(orig_probs if orig_probs is not None else predict_fn(X_seq_sc), dtype=float).ravel()
    pred_cls = (p0 >= 0.5).astype(int)
    p0_class = np.where(pred_cls == 1, p0, 1.0 - p0)

    # Construct all (t_steps * n_samples) perturbed inputs in month-major order -> 1 batched call
    perturbed_list = []
    for t_idx in range(t_steps):
        mask = np.zeros((n_samples, t_steps), dtype=bool)
        mask[:, t_idx] = True
        perturbed_list.append(apply_baseline_replacement(X_seq_sc, mask, baseline=baseline))

    X_batch = np.concatenate(perturbed_list, axis=0)
    p_batch = np.asarray(predict_fn(X_batch), dtype=float).ravel().reshape(t_steps, n_samples).T

    p_occ_class = np.where(pred_cls[:, np.newaxis] == 1, p_batch, 1.0 - p_batch)
    drops = p0_class[:, np.newaxis] - p_occ_class
    return drops.astype("float32")


def compute_change_magnitude(
    X_seq_sc: np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    """Model-free heuristic: |z(delta_ndvi)| + |z(delta_vh)| per site and month in scaled space."""
    roles = resolve_channel_roles(feature_names)
    d_ndvi = np.abs(X_seq_sc[:, :, roles["delta_ndvi"]])
    d_vh = np.abs(X_seq_sc[:, :, roles["delta_vh"]])
    return (d_ndvi + d_vh).astype("float32")


def _ranking_order_indices(scores: np.ndarray, ascending: bool = False) -> np.ndarray:
    """Deterministic month indices sorted by importance score for a single vector of length T."""
    s = np.asarray(scores, dtype=float)
    return np.argsort(s, kind="mergesort") if ascending else np.argsort(-s, kind="mergesort")


def compute_deletion_curves(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_seq_sc: np.ndarray,
    orig_probs: np.ndarray,
    rankings_scores: Dict[str, np.ndarray],
    baseline: str = "interp",
    n_random_orders: int = 20,
    seed: int = 42,
    include_reversed_attention: bool = True,
) -> pd.DataFrame:
    """
    Evaluates progressive deletion curves (k = 0..T-1 months removed; minimum 1 month kept)
    for every ranking method using the requested baseline replacement.
    Returns long DataFrame with columns: ['site_idx', 'baseline', 'ranking', 'k', 'p_class'].
    """
    n_samples, t_steps, _ = X_seq_sc.shape
    p0 = np.asarray(orig_probs, dtype=float).ravel()
    pred_cls = (p0 >= 0.5).astype(int)
    p0_class = np.where(pred_cls == 1, p0, 1.0 - p0)
    k_max = max(0, t_steps - 1)  # At least 1 month remains unmasked

    orders_by_ranking: Dict[str, np.ndarray] = {}
    for rname, score_mat in rankings_scores.items():
        ords = np.zeros((n_samples, t_steps), dtype=int)
        for i in range(n_samples):
            ords[i] = _ranking_order_indices(score_mat[i], ascending=False)
        orders_by_ranking[rname] = ords

    if include_reversed_attention and "attention" in rankings_scores:
        att = rankings_scores["attention"]
        rev_ords = np.zeros((n_samples, t_steps), dtype=int)
        for i in range(n_samples):
            rev_ords[i] = _ranking_order_indices(att[i], ascending=True)
        orders_by_ranking["attention_reversed"] = rev_ords

    rows = []

    # Deterministic rankings: batch k=1..k_max per ranking into one predict_fn call
    for rname, ord_mat in orders_by_ranking.items():
        for i in range(n_samples):
            rows.append((i, baseline, rname, 0, float(p0_class[i])))
        if k_max == 0:
            continue
        masked_list = []
        for k in range(1, k_max + 1):
            mask = np.zeros((n_samples, t_steps), dtype=bool)
            for i in range(n_samples):
                mask[i, ord_mat[i, :k]] = True
            masked_list.append(apply_baseline_replacement(X_seq_sc, mask, baseline=baseline))
        X_batch = np.concatenate(masked_list, axis=0)
        p_batch = np.asarray(predict_fn(X_batch), dtype=float).ravel().reshape(k_max, n_samples)
        for k_idx in range(k_max):
            k_val = k_idx + 1
            p_k = np.where(pred_cls == 1, p_batch[k_idx], 1.0 - p_batch[k_idx])
            for i in range(n_samples):
                rows.append((i, baseline, rname, k_val, float(p_k[i])))

    # Random baseline ranking: average over `n_random_orders` deterministic permutations
    rng = np.random.default_rng(int(seed))
    rand_p_accum = np.zeros((k_max + 1, n_samples), dtype=float)
    rand_p_accum[0] = p0_class

    if k_max > 0 and n_random_orders > 0:
        rand_masked_list = []
        for draw in range(n_random_orders):
            perm_mat = np.array([rng.permutation(t_steps) for _ in range(n_samples)])
            for k in range(1, k_max + 1):
                mask = np.zeros((n_samples, t_steps), dtype=bool)
                for i in range(n_samples):
                    mask[i, perm_mat[i, :k]] = True
                rand_masked_list.append(apply_baseline_replacement(X_seq_sc, mask, baseline=baseline))

        X_rand = np.concatenate(rand_masked_list, axis=0)
        p_rand = np.asarray(predict_fn(X_rand), dtype=float).ravel().reshape(n_random_orders, k_max, n_samples)
        p_rand_cls = np.where(
            pred_cls[np.newaxis, np.newaxis, :] == 1,
            p_rand,
            1.0 - p_rand,
        )
        rand_p_accum[1:] = np.mean(p_rand_cls, axis=0)

    for k_val in range(k_max + 1):
        for i in range(n_samples):
            rows.append((i, baseline, "random", k_val, float(rand_p_accum[k_val, i])))

    return pd.DataFrame(rows, columns=["site_idx", "baseline", "ranking", "k", "p_class"])


def compute_fold_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_seq_te_sc: np.ndarray,
    y_te: np.ndarray,
    feature_names: Sequence[str],
    perm_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Computes global fold-level permutation ROC-AUC drop on the held-out test fold:
      - By month t (all channels at month t shuffled jointly across test sites)
      - By channel c (all months of channel c shuffled jointly across test sites)
    Returns empty DataFrame if `y_te` contains fewer than 2 classes.
    """
    y_arr = np.asarray(y_te).astype(int)
    if len(np.unique(y_arr)) < 2:
        return pd.DataFrame(columns=["kind", "name", "auc_drop"])

    n_te, t_steps, n_feat = X_seq_te_sc.shape
    base_probs = np.asarray(predict_fn(X_seq_te_sc), dtype=float).ravel()
    base_auc = _fast_auc(y_arr, base_probs)
    if np.isnan(base_auc):
        return pd.DataFrame(columns=["kind", "name", "auc_drop"])

    rng = np.random.default_rng(int(seed))
    rows = []

    # Month permutations
    for t_idx in range(t_steps):
        drops = []
        for _ in range(perm_repeats):
            perm = rng.permutation(n_te)
            X_shuf = X_seq_te_sc.copy()
            X_shuf[:, t_idx, :] = X_seq_te_sc[perm, t_idx, :]
            p_s = np.asarray(predict_fn(X_shuf), dtype=float).ravel()
            drops.append(base_auc - _fast_auc(y_arr, p_s))
        rows.append({"kind": "month", "name": str(t_idx + 1), "auc_drop": float(np.mean(drops))})

    # Channel permutations
    for c_idx in range(n_feat):
        drops = []
        for _ in range(perm_repeats):
            perm = rng.permutation(n_te)
            X_shuf = X_seq_te_sc.copy()
            X_shuf[:, :, c_idx] = X_seq_te_sc[perm, :, c_idx]
            p_s = np.asarray(predict_fn(X_shuf), dtype=float).ravel()
            drops.append(base_auc - _fast_auc(y_arr, p_s))
        rows.append({"kind": "channel", "name": str(feature_names[c_idx]), "auc_drop": float(np.mean(drops))})

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 4. Cross-Fitted Runner & Persistence
# -----------------------------------------------------------------------------
def _derive_seed(base_seed: int, repeat_idx: int, fold_idx: int, seed_idx: int) -> int:
    """Deterministic Stage 1 seed rule extended cleanly with `seed_idx`."""
    return int(base_seed + seed_idx * 100000 + repeat_idx * 1000 + fold_idx)


def _append_csv(df: pd.DataFrame, path: str, gzip_compress: bool = False) -> None:
    if len(df) == 0:
        return
    write_header = not os.path.exists(path)
    df.to_csv(
        path,
        mode="a",
        header=write_header,
        index=False,
        compression="gzip" if gzip_compress else None,
    )


def _read_csv_auto(path: str) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip" if path.endswith(".gz") else None)


def align_reconstruction_to_dataset(
    timeseries_csv: Optional[str],
    dataset: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calls Stage 3 `reconstruct_raw_gaps()` and aligns `(raw_ndvi, observed_mask)` rows
    strictly to `dataset["location_ids"]` (safe when `--exclude_ids_file` filters sites).
    """
    feat_npz = dataset.get("npz_path") or os.path.join(DATA_DIR, "features_sequences.npz")
    ts_path = timeseries_csv or os.path.join(DATA_DIR, "timeseries_data.csv")
    raw_ndvi, obs_mask, _ = reconstruct_raw_gaps(
        timeseries_csv=ts_path,
        features_npz_path=feat_npz,
    )
    npz_lids = [str(x) for x in np.load(feat_npz, allow_pickle=True)["location_ids"]]
    lid_map = {lid: i for i, lid in enumerate(npz_lids)}
    ds_lids = [str(x) for x in dataset["location_ids"]]
    if ds_lids == npz_lids:
        return raw_ndvi, obs_mask
    sel_idx = [lid_map[lid] for lid in ds_lids]
    return raw_ndvi[sel_idx], obs_mask[sel_idx]


def explain_cross_fitted(
    dataset: Dict[str, Any],
    model_specs: List[Dict[str, Any]],
    output_dir: str,
    timeseries_csv: Optional[str] = None,
    n_repeats: int = 3,
    n_splits: int = 5,
    n_seeds: int = 1,
    base_seed: int = 42,
    ig_steps: int = 50,
    perm_repeats: int = 10,
    n_random_orders: int = 20,
    skip_sanity: bool = False,
    quick: bool = False,
    epochs_override: Optional[int] = None,
    _precomputed_obs_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Runs cross-fitted explanation generation for all models across repeated stratified
    k-fold splits, persisting OOF predictions, monthly explanations, deletion curves,
    permutation importance, IG completeness, and sanity-check models with full resume support.
    """
    os.makedirs(output_dir, exist_ok=True)
    X = dataset["X"]
    y = dataset["y"]
    location_ids = dataset["location_ids"]
    countries = dataset["countries"]
    land_cover_classes = dataset["land_cover_classes"]
    batches = dataset["batches"]
    feature_names = dataset["feature_names"]
    roles = resolve_channel_roles(feature_names)

    n_locations, t_steps, n_feat = X.shape
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    # Reconstruct raw NDVI observed_mask using Stage 3 (eval_cloud.py)
    if _precomputed_obs_mask is not None:
        observed_mask = np.asarray(_precomputed_obs_mask, dtype=bool)
    else:
        _, observed_mask = align_reconstruction_to_dataset(timeseries_csv, dataset)

    # Pre-extract UNSCALED handcrafted features once (zero cross-location leakage)
    need_hc = any(spec["is_hybrid"] for spec in model_specs)
    X_hc_all = None
    if need_hc:
        X_hc_all, _ = extract_handcrafted_safe(X, feature_names=feature_names)
        print(
            "[Hybrid Note] For hybrid models: attention comes from the sequence branch; "
            "occlusion, deletion curves, and permutation importance perturb the sequence branch "
            "with handcrafted features held fixed; IG attributions cover both inputs jointly."
        )

    # Estimate model fits & forward passes up front
    n_main_fits = len(model_specs) * n_repeats * n_splits * n_seeds
    n_sanity_fits = 0 if skip_sanity else len(model_specs) * n_splits
    avg_te = max(1.0, n_locations / float(n_splits))
    per_fold_fwd = int(
        avg_te
        * (
            1  # attention+prob
            + 2 * t_steps  # occlusion (2 baselines)
            + 2 * (5 + n_random_orders) * max(0, t_steps - 1)  # deletion curves
            + ig_steps  # IG steps
        )
        + (t_steps + n_feat) * perm_repeats * avg_te
    )
    est_total_fwd = (n_main_fits + (0 if skip_sanity else len(model_specs) * 2 * n_splits)) * per_fold_fwd
    print(
        f"[Estimate] Model fits: {n_main_fits} main + {n_sanity_fits} label-shuffled sanity "
        f"(plus {0 if skip_sanity else len(model_specs) * n_splits} untrained random_init) | "
        f"Approx. forward passes/sample-evals: ~{est_total_fwd:,}"
    )

    # Paths
    oof_path = os.path.join(output_dir, "oof_predictions.csv.gz")
    exp_path = os.path.join(output_dir, "explanations_by_month.csv.gz")
    del_path = os.path.join(output_dir, "deletion_curves.csv.gz")
    perm_path = os.path.join(output_dir, "permutation_importance.csv")
    ig_path = os.path.join(output_dir, "ig_completeness.csv")
    san_exp_path = os.path.join(output_dir, "sanity_explanations.csv.gz")
    san_del_path = os.path.join(output_dir, "sanity_deletion.csv.gz")

    # Detect already-completed (model, repeat, fold, seed) combinations for resume
    done_main = set()
    if os.path.exists(oof_path) and os.path.exists(exp_path) and os.path.exists(del_path):
        try:
            prev_oof = _read_csv_auto(oof_path)
            done_main = set(zip(prev_oof["model"], prev_oof["repeat"], prev_oof["fold"], prev_oof["seed"]))
            valid_loc_keys = set(zip(prev_oof["model"], prev_oof["repeat"], prev_oof["seed"], prev_oof["location_id"].astype(str)))
            # Prune any half-written rows from crashed folds not recorded in oof_predictions
            for p_clean, is_gz, has_loc in [
                (exp_path, True, True),
                (del_path, True, True),
                (perm_path, False, False),
                (ig_path, False, False),
            ]:
                if os.path.exists(p_clean):
                    dfc = _read_csv_auto(p_clean)
                    if has_loc:
                        keep = [k in valid_loc_keys for k in zip(dfc["model"], dfc["repeat"], dfc["seed"], dfc["location_id"].astype(str))]
                    else:
                        keep = [k in done_main for k in zip(dfc["model"], dfc["repeat"], dfc["fold"], dfc["seed"])]
                    if not all(keep):
                        dfc[keep].to_csv(p_clean, index=False, compression="gzip" if is_gz else None)
            print(f"[Resume] Found {len(done_main)} completed main (model, repeat, fold, seed) tasks.")
        except Exception as e:
            print(f"[Resume Warning] Could not inspect previous files ({e}); restarting cleanly.")
            done_main = set()

    done_sanity = set()
    if not skip_sanity and os.path.exists(san_exp_path) and os.path.exists(san_del_path):
        try:
            prev_san = _read_csv_auto(san_exp_path)
            done_sanity = set(zip(prev_san["model"], prev_san["sanity_model"], prev_san["fold"]))
        except Exception:
            done_sanity = set()

    # Main CV loop
    for seed_idx in range(n_seeds):
        for repeat_idx, fold_idx, tr_idx, te_idx in repeated_stratified_kfold(
            y=y, strata=strata, n_splits=n_splits, n_repeats=n_repeats, base_seed=base_seed
        ):
            run_seed = _derive_seed(base_seed, repeat_idx, fold_idx, seed_idx)
            X_seq_tr_sc, X_seq_te_sc, _ = rescale_features(X[tr_idx], X[te_idx])
            y_tr, y_te = y[tr_idx], y[te_idx]

            hc_tr_sc = hc_te_sc = None
            if X_hc_all is not None:
                hc_scaler = StandardScaler().fit(X_hc_all[tr_idx])
                hc_tr_sc = hc_scaler.transform(X_hc_all[tr_idx]).astype("float32")
                hc_te_sc = hc_scaler.transform(X_hc_all[te_idx]).astype("float32")

            chg_mag_te = compute_change_magnitude(X_seq_te_sc, feature_names)

            for spec in model_specs:
                m_name = spec["model"]
                is_hybrid = spec["is_hybrid"]
                cfg = spec["config"]
                hc_tr_arg = hc_tr_sc if is_hybrid else None
                hc_te_arg = hc_te_sc if is_hybrid else None

                if (m_name, repeat_idx, fold_idx, seed_idx) not in done_main:
                    model = train_attention_model(
                        family=m_name,
                        config=cfg,
                        X_seq_tr_sc=X_seq_tr_sc,
                        y_tr=y_tr,
                        seed=run_seed,
                        X_hc_tr_sc=hc_tr_arg,
                        quick=quick,
                        epochs_override=epochs_override,
                        train_weights=True,
                    )
                    probs, attn = extract_attention_keras(model, X_seq_te_sc, hc_te_arg)
                    pred_fn = make_sequence_predict_fn(model, X_hc_fixed=hc_te_arg)

                    occ_interp = compute_occlusion_importance(pred_fn, X_seq_te_sc, orig_probs=probs, baseline="interp")
                    occ_mean = compute_occlusion_importance(pred_fn, X_seq_te_sc, orig_probs=probs, baseline="mean")
                    ig_res = compute_integrated_gradients(
                        model, X_seq_te_sc, X_hc_sc=hc_te_arg, ig_steps=ig_steps
                    )

                    if ig_res["mean_rel_error"] > 0.10:
                        print(
                            f"[WARNING] High IG completeness error ({ig_res['mean_rel_error']:.1%}) for "
                            f"{m_name} rep={repeat_idx} fold={fold_idx}. Consider increasing --ig_steps."
                        )

                    attr_seq = ig_res["attr_seq"]
                    ig_signed_m = attr_seq.sum(axis=-1)
                    ig_abs_seq = np.abs(attr_seq)
                    ig_abs_m = ig_abs_seq.sum(axis=-1)

                    # Save IG completeness
                    _append_csv(
                        pd.DataFrame([{
                            "model": m_name,
                            "repeat": repeat_idx,
                            "fold": fold_idx,
                            "seed": seed_idx,
                            "mean_rel_completeness_error": ig_res["mean_rel_error"],
                            "max_rel_completeness_error": float(np.max(ig_res["rel_errors"])) if len(ig_res["rel_errors"]) else 0.0,
                            "seq_abs_mass": ig_res["seq_abs_mass"],
                            "hc_abs_mass": ig_res["hc_abs_mass"],
                            "hc_branch_share": ig_res["hc_branch_share"],
                        }]),
                        ig_path,
                        gzip_compress=False,
                    )

                    # Save monthly explanations
                    exp_rows = []
                    for i_te, g_idx in enumerate(te_idx):
                        lid = location_ids[g_idx]
                        for t_idx in range(t_steps):
                            exp_rows.append({
                                "model": m_name,
                                "repeat": repeat_idx,
                                "fold": fold_idx,
                                "seed": seed_idx,
                                "location_id": lid,
                                "month": t_idx + 1,
                                "attention": float(attn[i_te, t_idx]),
                                "occlusion": float(occ_interp[i_te, t_idx]),
                                "occlusion_mean": float(occ_mean[i_te, t_idx]),
                                "ig_signed": float(ig_signed_m[i_te, t_idx]),
                                "ig_abs": float(ig_abs_m[i_te, t_idx]),
                                "ig_abs_ndvi": float(ig_abs_seq[i_te, t_idx, roles["ndvi"]]),
                                "ig_abs_vh": float(ig_abs_seq[i_te, t_idx, roles["vh"]]),
                                "ig_abs_delta_ndvi": float(ig_abs_seq[i_te, t_idx, roles["delta_ndvi"]]),
                                "ig_abs_delta_vh": float(ig_abs_seq[i_te, t_idx, roles["delta_vh"]]),
                                "ig_abs_roll_ndvi": float(ig_abs_seq[i_te, t_idx, roles["roll_ndvi"]]),
                                "ig_abs_roll_vh": float(ig_abs_seq[i_te, t_idx, roles["roll_vh"]]),
                                "observed_ndvi": bool(observed_mask[g_idx, t_idx]),
                                "change_magnitude": float(chg_mag_te[i_te, t_idx]),
                            })
                    _append_csv(pd.DataFrame(exp_rows), exp_path, gzip_compress=True)

                    # Save deletion curves for both baselines
                    del_frames = []
                    for b_name, occ_arr in [("interp", occ_interp), ("mean", occ_mean)]:
                        dc = compute_deletion_curves(
                            pred_fn,
                            X_seq_te_sc,
                            orig_probs=probs,
                            rankings_scores={
                                "attention": attn,
                                "occlusion": occ_arr,
                                "ig_abs": ig_abs_m,
                                "change_magnitude": chg_mag_te,
                            },
                            baseline=b_name,
                            n_random_orders=n_random_orders,
                            seed=run_seed + (0 if b_name == "interp" else 1),
                            include_reversed_attention=True,
                        )
                        dc["model"] = m_name
                        dc["repeat"] = repeat_idx
                        dc["seed"] = seed_idx
                        dc["location_id"] = dc["site_idx"].map(lambda idx: location_ids[te_idx[int(idx)]])
                        del_frames.append(
                            dc[["model", "repeat", "seed", "location_id", "baseline", "ranking", "k", "p_class"]]
                        )
                    _append_csv(pd.concat(del_frames, ignore_index=True), del_path, gzip_compress=True)

                    # Save fold permutation importance
                    perm_df = compute_fold_permutation_importance(
                        pred_fn,
                        X_seq_te_sc,
                        y_te,
                        feature_names=feature_names,
                        perm_repeats=perm_repeats,
                        seed=run_seed + 77,
                    )
                    if len(perm_df) > 0:
                        perm_df["model"] = m_name
                        perm_df["repeat"] = repeat_idx
                        perm_df["fold"] = fold_idx
                        perm_df["seed"] = seed_idx
                        _append_csv(
                            perm_df[["model", "repeat", "fold", "seed", "kind", "name", "auc_drop"]],
                            perm_path,
                            gzip_compress=False,
                        )

                    # Save OOF predictions LAST so oof_predictions acts as the commit marker per fold
                    oof_rows = []
                    for i_te, g_idx in enumerate(te_idx):
                        oof_rows.append({
                            "model": m_name,
                            "repeat": repeat_idx,
                            "fold": fold_idx,
                            "seed": seed_idx,
                            "location_id": location_ids[g_idx],
                            "y_true": int(y[g_idx]),
                            "y_prob": float(probs[i_te]),
                            "country": str(countries[g_idx]),
                            "land_cover_class": str(land_cover_classes[g_idx]) if land_cover_classes[g_idx] is not None else "",
                            "batch": str(batches[g_idx]),
                        })
                    _append_csv(pd.DataFrame(oof_rows), oof_path, gzip_compress=True)

                    done_main.add((m_name, repeat_idx, fold_idx, seed_idx))
                    print(
                        f"  [Explain] {m_name} Rep {repeat_idx+1}/{n_repeats} "
                        f"Fold {fold_idx+1}/{n_splits} Seed {seed_idx+1}/{n_seeds} "
                        f"(n_te={len(te_idx)}, IG err={ig_res['mean_rel_error']:.2%})"
                    )

                # Sanity-check models (Adebayo-style): repeat 0, seed 0 only
                if not skip_sanity and repeat_idx == 0 and seed_idx == 0:
                    for san_name, do_train, shuffle_y in [
                        ("random_init", False, False),
                        ("label_shuffled", True, True),
                    ]:
                        if (m_name, san_name, fold_idx) in done_sanity:
                            continue
                        san_seed = run_seed + (5555 if san_name == "random_init" else 6666)
                        if shuffle_y:
                            rng_s = np.random.default_rng(san_seed)
                            y_tr_fit = rng_s.permutation(y_tr)
                        else:
                            y_tr_fit = y_tr

                        s_model = train_attention_model(
                            family=m_name,
                            config=cfg,
                            X_seq_tr_sc=X_seq_tr_sc,
                            y_tr=y_tr_fit,
                            seed=san_seed,
                            X_hc_tr_sc=hc_tr_arg,
                            quick=quick,
                            epochs_override=epochs_override,
                            train_weights=do_train,
                        )
                        s_probs, s_attn = extract_attention_keras(s_model, X_seq_te_sc, hc_te_arg)
                        s_pred_fn = make_sequence_predict_fn(s_model, X_hc_fixed=hc_te_arg)

                        s_rows = []
                        for i_te, g_idx in enumerate(te_idx):
                            lid = location_ids[g_idx]
                            for t_idx in range(t_steps):
                                s_rows.append({
                                    "model": m_name,
                                    "sanity_model": san_name,
                                    "repeat": 0,
                                    "fold": fold_idx,
                                    "seed": 0,
                                    "location_id": lid,
                                    "y_true": int(y[g_idx]),
                                    "y_prob": float(s_probs[i_te]),
                                    "month": t_idx + 1,
                                    "attention": float(s_attn[i_te, t_idx]),
                                    "observed_ndvi": bool(observed_mask[g_idx, t_idx]),
                                    "change_magnitude": float(chg_mag_te[i_te, t_idx]),
                                })
                        _append_csv(pd.DataFrame(s_rows), san_exp_path, gzip_compress=True)

                        # Deletion AUC of sanity attention using the sanity model itself (both baselines)
                        s_del_frames = []
                        for b_name in ("interp", "mean"):
                            sdc = compute_deletion_curves(
                                s_pred_fn,
                                X_seq_te_sc,
                                orig_probs=s_probs,
                                rankings_scores={"attention": s_attn},
                                baseline=b_name,
                                n_random_orders=n_random_orders,
                                seed=san_seed + 9,
                                include_reversed_attention=False,
                            )
                            sdc["model"] = m_name
                            sdc["sanity_model"] = san_name
                            sdc["repeat"] = 0
                            sdc["seed"] = 0
                            sdc["location_id"] = sdc["site_idx"].map(lambda idx: location_ids[te_idx[int(idx)]])
                            s_del_frames.append(
                                sdc[["model", "sanity_model", "repeat", "seed", "location_id", "baseline", "ranking", "k", "p_class"]]
                            )
                        _append_csv(pd.concat(s_del_frames, ignore_index=True), san_del_path, gzip_compress=True)
                        done_sanity.add((m_name, san_name, fold_idx))

    return {
        "oof_path": oof_path,
        "explanations_path": exp_path,
        "deletion_path": del_path,
        "permutation_path": perm_path,
        "ig_completeness_path": ig_path,
        "sanity_explanations_path": san_exp_path,
        "sanity_deletion_path": san_del_path,
    }


# -----------------------------------------------------------------------------
# 5. Bootstrap & Statistical Helpers
# -----------------------------------------------------------------------------
def _bootstrap_mean_ci(
    values: np.ndarray,
    boot_indices: np.ndarray,
) -> Tuple[float, float, float]:
    """Computes (mean, ci_lower, ci_upper) over pre-generated paired location resamples."""
    arr = np.asarray(values, dtype=float)
    valid = ~np.isnan(arr)
    if not valid.any():
        return np.nan, np.nan, np.nan
    mean_val = float(np.mean(arr[valid]))
    sampled = arr[boot_indices]
    # Handle any NaNs safely along axis 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        b_means = np.nanmean(sampled, axis=1)
    b_valid = b_means[~np.isnan(b_means)]
    if len(b_valid) == 0:
        return mean_val, np.nan, np.nan
    return mean_val, float(np.percentile(b_valid, 2.5)), float(np.percentile(b_valid, 97.5))


def _paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    boot_indices: np.ndarray,
) -> Tuple[float, float, float]:
    """Paired bootstrap of `(a - b)` using identical location resamples."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return _bootstrap_mean_ci(diff, boot_indices)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x_a = np.asarray(x, dtype=float)
    y_a = np.asarray(y, dtype=float)
    if len(x_a) < 2 or np.allclose(x_a, x_a[0]) or np.allclose(y_a, y_a[0]):
        return np.nan
    res = spearmanr(x_a, y_a)
    val = float(res.statistic)
    return val if not np.isnan(val) else np.nan


def _safe_kendall(x: np.ndarray, y: np.ndarray) -> float:
    x_a = np.asarray(x, dtype=float)
    y_a = np.asarray(y, dtype=float)
    if len(x_a) < 2 or np.allclose(x_a, x_a[0]) or np.allclose(y_a, y_a[0]):
        return np.nan
    res = kendalltau(x_a, y_a)
    val = float(res.statistic)
    return val if not np.isnan(val) else np.nan


def compute_attention_concentration_metrics(weights: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Computes per-site concentration summaries from attention weight vectors (N, T):
      - normalized_entropy: H(w) / log(T), in [0, 1] (1 = uniform, 0 = one-hot)
      - effective_months: exp(H(w)), in [1, T]
      - max_weight: max_t w_t
      - top3_mass: sum of top-3 weights
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        w = w[np.newaxis, :]
    t_steps = w.shape[1]
    w_clip = np.clip(w, 1e-12, 1.0)
    w_clip = w_clip / w_clip.sum(axis=1, keepdims=True)

    entropy = -np.sum(w_clip * np.log(w_clip), axis=1)
    max_ent = np.log(float(t_steps)) if t_steps > 1 else 1.0
    norm_ent = entropy / max_ent if t_steps > 1 else np.zeros(len(w_clip))
    eff_months = np.exp(entropy)
    max_w = np.max(w_clip, axis=1)
    top3_k = min(3, t_steps)
    top3_mass = np.sum(np.sort(w_clip, axis=1)[:, -top3_k:], axis=1)

    return {
        "normalized_entropy": np.clip(norm_ent, 0.0, 1.0),
        "effective_months": eff_months,
        "max_weight": max_w,
        "top3_mass": top3_mass,
    }


def _cv_attention_discriminability(
    attn_matrix: np.ndarray,
    y: np.ndarray,
    boot_indices: np.ndarray,
    base_seed: int = 42,
    n_splits: int = 5,
    n_repeats: int = 5,
) -> Dict[str, Any]:
    """
    Analysis C: Cross-validated Logistic Regression predicting label from the 12
    attention weights ALONE. Computes mean ROC-AUC across repeats and paired bootstrap CI.
    """
    n = len(y)
    unique_y, counts = np.unique(y, return_counts=True)
    if len(unique_y) < 2 or counts.min() < 2:
        return {"roc_auc_mean": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}

    eff_splits = min(n_splits, int(counts.min()))
    rep_preds = []
    rep_aucs = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=base_seed + r)
        oof_p = np.zeros(n, dtype=float)
        for tr, te in skf.split(attn_matrix, y):
            sc = StandardScaler().fit(attn_matrix[tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=base_seed + r)
            clf.fit(sc.transform(attn_matrix[tr]), y[tr])
            oof_p[te] = clf.predict_proba(sc.transform(attn_matrix[te]))[:, 1]
        rep_preds.append(oof_p)
        rep_aucs.append(_fast_auc(y, oof_p))

    mean_auc = float(np.nanmean(rep_aucs))
    # Paired cluster bootstrap across sites
    n_boot = len(boot_indices)
    b_aucs = np.zeros(n_boot, dtype=float)
    for b in range(n_boot):
        b_idx = boot_indices[b]
        vals = [_fast_auc(y[b_idx], p[b_idx]) for p in rep_preds]
        vals = [v for v in vals if not np.isnan(v)]
        b_aucs[b] = float(np.mean(vals)) if vals else np.nan
    valid_b = b_aucs[~np.isnan(b_aucs)]
    ci_l = float(np.percentile(valid_b, 2.5)) if len(valid_b) else np.nan
    ci_u = float(np.percentile(valid_b, 97.5)) if len(valid_b) else np.nan
    return {"roc_auc_mean": mean_auc, "ci_lower": ci_l, "ci_upper": ci_u}


# -----------------------------------------------------------------------------
# 6. Pre-Registered Faithfulness Verdict Rule (`interpret_faithfulness`)
# -----------------------------------------------------------------------------
def interpret_faithfulness(
    deletion_paired_df: pd.DataFrame,
    rank_agreement_df: pd.DataFrame,
    deletion_summary_df: Optional[pd.DataFrame] = None,
    sanity_checks_df: Optional[pd.DataFrame] = None,
    thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pre-registered decision rule for Stage 7 faithfulness and website display method.
    Uses `FAITHFULNESS_THRESHOLDS` fixed before viewing empirical results.

    Verdicts:
      - "faithful": on BOTH baselines (all sites), attention is significantly better than random
        in deletion AND mean Spearman(attention, occlusion) CI lower bound > 0.3 AND sanity models
        are significantly worse than trained attention.
      - "partially faithful": significantly better than random on both baselines, but Spearman CI
        lower bound <= 0.3 OR a sanity check fails.
      - "not faithful": otherwise (not significantly better than random on at least one baseline).
    """
    th = thresholds if thresholds is not None else FAITHFULNESS_THRESHOLDS
    min_sp_lo = float(th.get("min_spearman_occlusion_ci_lower", 0.3))
    baselines = list(th.get("baselines", ("interp", "mean")))

    # 1. Check attention vs random across both baselines on all_sites
    rand_verdicts = {}
    for b in baselines:
        sub = deletion_paired_df[
            (deletion_paired_df["subset"] == "all_sites")
            & (deletion_paired_df["baseline"] == b)
            & (deletion_paired_df["comparison"] == "attention vs random")
        ]
        rand_verdicts[b] = str(sub["verdict"].iloc[0]) if len(sub) > 0 else "inconclusive"

    both_beat_random = all(v == "helps" for v in rand_verdicts.values())

    # 2. Check Spearman(attention, occlusion) CI lower bound > 0.3
    ra_sub = rank_agreement_df[
        (rank_agreement_df["subset"] == "all_sites")
        & (rank_agreement_df["pair"] == "attention vs occlusion")
    ]
    sp_lo = float(ra_sub["spearman_ci_lower"].iloc[0]) if len(ra_sub) > 0 else np.nan
    sp_mean = float(ra_sub["spearman_mean"].iloc[0]) if len(ra_sub) > 0 else np.nan
    spearman_ok = bool(not np.isnan(sp_lo) and sp_lo > min_sp_lo)

    # 3. Check sanity models (must be significantly worse than trained attention)
    sanity_passed = True
    sanity_details: Dict[str, str] = {}
    if sanity_checks_df is not None and len(sanity_checks_df) > 0:
        del_san = sanity_checks_df[sanity_checks_df["check_type"] == "deletion_vs_trained"]
        if len(del_san) == 0:
            sanity_passed = False
        else:
            for row in del_san.itertuples():
                key = f"{row.sanity_model}_{row.baseline}"
                v = str(row.verdict)
                sanity_details[key] = v
                if v != "helps":
                    sanity_passed = False
    else:
        # If sanity checks were skipped, mark sanity as unverified -> cannot conclude "faithful"
        sanity_passed = False
        sanity_details["status"] = "skipped_or_missing"

    if not both_beat_random:
        verdict = "not faithful"
    elif spearman_ok and sanity_passed:
        verdict = "faithful"
    else:
        verdict = "partially faithful"

    # Recommended display method for the website
    ig_comp_sub = deletion_paired_df[
        (deletion_paired_df["subset"] == "all_sites")
        & (deletion_paired_df["baseline"] == baselines[0])
        & (deletion_paired_df["comparison"] == "attention vs ig_abs")
    ]
    attn_worse_than_ig = len(ig_comp_sub) > 0 and str(ig_comp_sub["verdict"].iloc[0]) == "hurts"

    if verdict == "faithful" and not attn_worse_than_ig:
        rec_method = "attention"
        rec_reason = (
            "Attention passed faithfulness, Spearman>0.3, and sanity checks, and did not lag behind ig_abs."
        )
    else:
        # Choose lower deletion AUC among ('occlusion', 'ig_abs') on primary baseline
        best_alt = "occlusion"
        if deletion_summary_df is not None and len(deletion_summary_df) > 0:
            sub_ds = deletion_summary_df[
                (deletion_summary_df["subset"] == "all_sites")
                & (deletion_summary_df["baseline"] == baselines[0])
                & (deletion_summary_df["ranking"].isin(["occlusion", "ig_abs"]))
            ].sort_values("deletion_auc_mean", ascending=True)
            if len(sub_ds) > 0:
                best_alt = str(sub_ds["ranking"].iloc[0])
        rec_method = best_alt
        rec_reason = (
            f"Selected '{best_alt}' (lowest primary-baseline deletion AUC among occlusion and ig_abs). "
            "Note: leave-one-month-out occlusion costs only 12 extra forward passes per query at inference time, "
            "making it cheap to compute live on a backend."
        )

    plain_sentence = (
        f"Faithfulness verdict: '{verdict}' "
        f"(attention vs random verdicts={rand_verdicts}; "
        f"Spearman(attention, occlusion)={sp_mean:.3f}, 95% CI lower={sp_lo:.3f} vs >{min_sp_lo}; "
        f"sanity_passed={sanity_passed}). "
        f"Recommended display method: '{rec_method}'. {rec_reason} "
        + th["attention_required_sentence"]
    )

    return {
        "verdict": verdict,
        "recommended_display_method": rec_method,
        "attention_vs_random": rand_verdicts,
        "spearman_occlusion_mean": sp_mean,
        "spearman_occlusion_ci_lower": sp_lo,
        "spearman_ok": spearman_ok,
        "sanity_passed": sanity_passed,
        "sanity_details": sanity_details,
        "plain_sentence": plain_sentence,
        "thresholds": th,
    }


# -----------------------------------------------------------------------------
# 7. Analyses A-F Builder (`analyze` / `--from_files`)
# -----------------------------------------------------------------------------
def run_analyses_from_files(
    run_dir: str,
    dataset: Dict[str, Any],
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
    confident_margin: float = 0.2,
    run_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rebuilds ALL Stage 7 analyses (A through F), summary CSVs, and figures strictly from saved
    Stage 7 artifact files in `run_dir`, with zero model retraining.
    """
    oof_path = os.path.join(run_dir, "oof_predictions.csv.gz")
    exp_path = os.path.join(run_dir, "explanations_by_month.csv.gz")
    del_path = os.path.join(run_dir, "deletion_curves.csv.gz")
    perm_path = os.path.join(run_dir, "permutation_importance.csv")
    san_exp_path = os.path.join(run_dir, "sanity_explanations.csv.gz")
    san_del_path = os.path.join(run_dir, "sanity_deletion.csv.gz")

    for p in (oof_path, exp_path, del_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required Stage 7 output missing: {p}")

    oof_df = _read_csv_auto(oof_path)
    exp_df = _read_csv_auto(exp_path)
    del_df = _read_csv_auto(del_path)
    perm_df = _read_csv_auto(perm_path) if os.path.exists(perm_path) else pd.DataFrame()
    san_exp_df = _read_csv_auto(san_exp_path) if os.path.exists(san_exp_path) else pd.DataFrame()
    san_del_df = _read_csv_auto(san_del_path) if os.path.exists(san_del_path) else pd.DataFrame()

    oof_df["location_id"] = oof_df["location_id"].astype(str)
    exp_df["location_id"] = exp_df["location_id"].astype(str)
    del_df["location_id"] = del_df["location_id"].astype(str)

    # Enforce dataset scope (e.g., if --exclude_ids_file was passed)
    valid_lids = set(str(x) for x in dataset["location_ids"])
    oof_df = oof_df[oof_df["location_id"].isin(valid_lids)].copy()
    exp_df = exp_df[exp_df["location_id"].isin(valid_lids)].copy()
    del_df = del_df[del_df["location_id"].isin(valid_lids)].copy()

    models = sorted(oof_df["model"].unique())
    X = dataset["X"]
    feature_names = dataset["feature_names"]
    roles = resolve_channel_roles(feature_names)
    lid_to_global_idx = {str(lid): i for i, lid in enumerate(dataset["location_ids"])}

    # Build deterministic site metadata & paired bootstrap indices
    site_meta = (
        oof_df.drop_duplicates(subset=["location_id"])
        .sort_values("location_id")
        .set_index("location_id")
    )
    site_ids = list(site_meta.index)
    n_sites = len(site_ids)
    site_idx_map = {lid: i for i, lid in enumerate(site_ids)}
    y_sites = site_meta["y_true"].astype(int).values
    country_sites = site_meta["country"].astype(str).values

    rng_boot = np.random.default_rng(int(base_seed))
    boot_indices = rng_boot.choice(n_sites, size=(n_bootstraps, n_sites), replace=True)

    # Physical |delta| matrices aligned to site_ids (for Analysis D)
    t_steps = int(exp_df["month"].max())
    phys_abs_d_ndvi = np.zeros((n_sites, t_steps), dtype=float)
    phys_abs_d_vh = np.zeros((n_sites, t_steps), dtype=float)
    for lid, s_i in site_idx_map.items():
        if lid in lid_to_global_idx:
            g_i = lid_to_global_idx[lid]
            phys_abs_d_ndvi[s_i] = np.abs(X[g_i, :, roles["delta_ndvi"]])
            phys_abs_d_vh[s_i] = np.abs(X[g_i, :, roles["delta_vh"]])

    # Outputs accumulators across models
    all_a_rows, all_b_rows, all_c_rows, all_d_rows, all_e_rows = [], [], [], [], []
    all_f1_sum, all_f1_pair, all_f2_rows, all_f3_perm, all_f3_glob, all_f4_rows, all_f5_rows = [], [], [], [], [], [], []
    interpretations = {}
    warnings_list: List[str] = []

    for m_name in models:
        oof_m = oof_df[oof_df["model"] == m_name].copy()
        exp_m = exp_df[exp_df["model"] == m_name].copy()
        del_m = del_df[del_df["model"] == m_name].copy()

        # Per-site mean probability and confident subset flag
        site_prob_mean = oof_m.groupby("location_id")["y_prob"].mean().reindex(site_ids).values
        confident_mask = np.abs(site_prob_mean - 0.5) >= float(confident_margin)

        # Average per-(location, month) across replicates
        exp_site_month = (
            exp_m.groupby(["location_id", "month"], as_index=False)
            .agg({
                "attention": "mean",
                "occlusion": "mean",
                "ig_abs": "mean",
                "ig_signed": "mean",
                "change_magnitude": "mean",
                "observed_ndvi": "first",
                **{c: "mean" for c in IG_CHANNEL_COLS if c in exp_m.columns},
            })
        )

        # Dense (n_sites, T) arrays
        attn_mat = np.zeros((n_sites, t_steps), dtype=float)
        occ_mat = np.zeros((n_sites, t_steps), dtype=float)
        ig_abs_mat = np.zeros((n_sites, t_steps), dtype=float)
        chg_mat = np.zeros((n_sites, t_steps), dtype=float)
        obs_mat = np.ones((n_sites, t_steps), dtype=bool)
        for row in exp_site_month.itertuples():
            s_i = site_idx_map.get(str(row.location_id))
            if s_i is None:
                continue
            m_i = int(row.month) - 1
            attn_mat[s_i, m_i] = float(row.attention)
            occ_mat[s_i, m_i] = float(row.occlusion)
            ig_abs_mat[s_i, m_i] = float(row.ig_abs)
            chg_mat[s_i, m_i] = float(row.change_magnitude)
            obs_mat[s_i, m_i] = bool(row.observed_ndvi)

        # ---------------- Analysis A: Attention by month, class, country, outcome ----------------
        # Note: descriptive only; countries lie in different hemispheres/climates.
        def _append_a_group(group_type: str, group_name: str, sub_mask: np.ndarray):
            sub_idx = np.flatnonzero(sub_mask)
            if len(sub_idx) == 0:
                return
            sub_rng = np.random.default_rng(int(base_seed))
            sub_boot = sub_rng.choice(len(sub_idx), size=(n_bootstraps, len(sub_idx)), replace=True)
            for t_i in range(t_steps):
                mean_v, ci_l, ci_u = _bootstrap_mean_ci(attn_mat[sub_idx, t_i], sub_boot)
                all_a_rows.append({
                    "model": m_name,
                    "group_type": group_type,
                    "group_name": group_name,
                    "month": t_i + 1,
                    "n_sites": int(len(sub_idx)),
                    "attention_mean": mean_v,
                    "ci_lower": ci_l,
                    "ci_upper": ci_u,
                    "uniform_ref": 1.0 / float(t_steps),
                    "note": "Descriptive only; no multiple-testing claim. Countries span hemispheres/climates.",
                })

        _append_a_group("class", "mining", y_sites == 1)
        _append_a_group("class", "non_mining", y_sites == 0)

        # Paired/unpaired difference (mining - non_mining) using pooled site bootstrap
        pos_flag = y_sites == 1
        neg_flag = y_sites == 0
        for t_i in range(t_steps):
            col_v = attn_mat[:, t_i]
            b_diffs = np.zeros(n_bootstraps)
            for b in range(n_bootstraps):
                bi = boot_indices[b]
                yp = y_sites[bi]
                va = col_v[bi]
                p_vals = va[yp == 1]
                n_vals = va[yp == 0]
                b_diffs[b] = (np.mean(p_vals) - np.mean(n_vals)) if (len(p_vals) > 0 and len(n_vals) > 0) else np.nan
            vld = b_diffs[~np.isnan(b_diffs)]
            mean_d = float(np.mean(col_v[pos_flag]) - np.mean(col_v[neg_flag])) if (pos_flag.any() and neg_flag.any()) else np.nan
            all_a_rows.append({
                "model": m_name,
                "group_type": "class_diff",
                "group_name": "mining_minus_non_mining",
                "month": t_i + 1,
                "n_sites": int(n_sites),
                "attention_mean": mean_d,
                "ci_lower": float(np.percentile(vld, 2.5)) if len(vld) else np.nan,
                "ci_upper": float(np.percentile(vld, 97.5)) if len(vld) else np.nan,
                "uniform_ref": 0.0,
                "note": "Descriptive only; no multiple-testing claim.",
            })

        for c_name in sorted(np.unique(country_sites)):
            _append_a_group("country_class", f"{c_name}_mining", (country_sites == c_name) & (y_sites == 1))
            _append_a_group("country_class", f"{c_name}_non_mining", (country_sites == c_name) & (y_sites == 0))

        pred_bin = (site_prob_mean >= threshold).astype(int)
        _append_a_group("outcome", "TP", (y_sites == 1) & (pred_bin == 1))
        _append_a_group("outcome", "FN", (y_sites == 1) & (pred_bin == 0))
        _append_a_group("outcome", "TN", (y_sites == 0) & (pred_bin == 0))
        _append_a_group("outcome", "FP", (y_sites == 0) & (pred_bin == 1))

        # ---------------- Analysis B: Attention concentration ----------------
        conc_real = compute_attention_concentration_metrics(attn_mat)
        for cls_lbl, c_mask in [("all", np.ones(n_sites, dtype=bool)), ("mining", y_sites == 1), ("non_mining", y_sites == 0)]:
            sub_idx = np.flatnonzero(c_mask)
            if len(sub_idx) == 0:
                continue
            sub_boot = np.random.default_rng(int(base_seed)).choice(len(sub_idx), size=(n_bootstraps, len(sub_idx)), replace=True)
            for met_name, vec in conc_real.items():
                mv, cl, cu = _bootstrap_mean_ci(vec[sub_idx], sub_boot)
                u_ref = {"normalized_entropy": 1.0, "effective_months": float(t_steps), "max_weight": 1.0 / t_steps, "top3_mass": min(3, t_steps) / float(t_steps)}[met_name]
                all_b_rows.append({
                    "model": m_name, "source": "trained", "subset": cls_lbl,
                    "metric": met_name, "mean": mv, "ci_lower": cl, "ci_upper": cu, "uniform_ref": u_ref,
                })

        # Also random_init for B & C if present
        san_attn_mats: Dict[str, np.ndarray] = {}
        if len(san_exp_df) > 0:
            for san_name in sorted(san_exp_df["sanity_model"].unique()):
                sub_s = san_exp_df[(san_exp_df["model"] == m_name) & (san_exp_df["sanity_model"] == san_name)]
                if len(sub_s) == 0:
                    continue
                s_mat = np.zeros((n_sites, t_steps), dtype=float)
                for row in sub_s.itertuples():
                    si = site_idx_map.get(str(row.location_id))
                    if si is not None:
                        s_mat[si, int(row.month) - 1] = float(row.attention)
                san_attn_mats[san_name] = s_mat
                if san_name == "random_init":
                    conc_san = compute_attention_concentration_metrics(s_mat)
                    for met_name, vec in conc_san.items():
                        mv, cl, cu = _bootstrap_mean_ci(vec, boot_indices)
                        u_ref = {"normalized_entropy": 1.0, "effective_months": float(t_steps), "max_weight": 1.0 / t_steps, "top3_mass": min(3, t_steps) / float(t_steps)}[met_name]
                        all_b_rows.append({
                            "model": m_name, "source": "random_init", "subset": "all",
                            "metric": met_name, "mean": mv, "ci_lower": cl, "ci_upper": cu, "uniform_ref": u_ref,
                        })

        # ---------------- Analysis C: Attention discriminability ----------------
        c_res = _cv_attention_discriminability(attn_mat, y_sites, boot_indices, base_seed=base_seed)
        all_c_rows.append({"model": m_name, "source": "trained", **c_res})
        for san_name, s_mat in san_attn_mats.items():
            sc_res = _cv_attention_discriminability(s_mat, y_sites, boot_indices, base_seed=base_seed + 11)
            all_c_rows.append({"model": m_name, "source": san_name, **sc_res})

        # ---------------- Analysis D: Attention vs physical |delta| data ----------------
        rng_perm_d = np.random.default_rng(int(base_seed) + 33)
        for label_d, d_mat in [("|delta_ndvi|", phys_abs_d_ndvi), ("|delta_vh|", phys_abs_d_vh)]:
            sp_vec = np.array([_safe_spearman(attn_mat[i], d_mat[i]) for i in range(n_sites)])
            sp_m, sp_l, sp_u = _bootstrap_mean_ci(sp_vec, boot_indices)

            att_arg = np.argmax(attn_mat, axis=1)
            dat_arg = np.argmax(d_mat, axis=1)
            hits = (np.abs(att_arg - dat_arg) <= 1).astype(float)
            obs_hit = float(np.mean(hits))

            # Vectorized 1000-permutation null (random month placement preserves peak uniformity in ~1ms)
            shuf_arg = rng_perm_d.integers(0, t_steps, size=(1000, n_sites))
            null_hits = np.mean(np.abs(shuf_arg - dat_arg[np.newaxis, :]) <= 1, axis=1)
            null_mean = float(np.mean(null_hits))
            p_val = float(np.mean(null_hits >= obs_hit))
            lift = float(obs_hit / null_mean) if null_mean > 0 else np.nan

            all_d_rows.append({
                "model": m_name,
                "signal": label_d,
                "spearman_mean": sp_m,
                "spearman_ci_lower": sp_l,
                "spearman_ci_upper": sp_u,
                "hit_rate_pm1_month": obs_hit,
                "null_hit_rate": null_mean,
                "lift_over_chance": lift,
                "permutation_p_value": p_val,
                "note": "Descriptive only; a peak hit does not prove causal faithfulness.",
            })

        # ---------------- Analysis E: Attention vs interpolated NDVI months ----------------
        interp_mask = ~obs_mat
        n_interp_site = interp_mask.sum(axis=1)
        attn_on_interp = np.sum(attn_mat * interp_mask, axis=1)
        expected_interp = n_interp_site / float(t_steps)
        interp_excess = attn_on_interp - expected_interp

        for grp_name, mask_g in [("all", np.ones(n_sites, dtype=bool)), ("mining", y_sites == 1), ("non_mining", y_sites == 0)]:
            sub_idx = np.flatnonzero(mask_g)
            # Restrict conditional interpolation check to sites that actually have interpolated months for mass comparison
            has_interp_idx = np.flatnonzero(mask_g & (n_interp_site > 0) & (n_interp_site < t_steps))
            if len(sub_idx) > 0:
                sb = np.random.default_rng(int(base_seed)).choice(len(sub_idx), size=(n_bootstraps, len(sub_idx)), replace=True)
                obs_m, _, _ = _bootstrap_mean_ci(attn_on_interp[sub_idx], sb)
                exp_m, _, _ = _bootstrap_mean_ci(expected_interp[sub_idx], sb)
                dif_m, dif_l, dif_u = _bootstrap_mean_ci(interp_excess[sub_idx], sb)
                flag_warn = bool(not np.isnan(dif_l) and dif_l > 0.0)
                if flag_warn and grp_name == "all":
                    wmsg = f"WARNING ({m_name}): Attention may be reacting to interpolation artefacts (excess={dif_m:+.4f}, 95% CI [{dif_l:+.4f}, {dif_u:+.4f}])."
                    print(wmsg)
                    warnings_list.append(wmsg)
                all_e_rows.append({
                    "model": m_name, "subset": grp_name, "n_sites": int(len(sub_idx)),
                    "n_sites_with_partial_gaps": int(len(has_interp_idx)),
                    "attn_mass_on_interpolated": obs_m,
                    "expected_uniform_share": exp_m,
                    "excess_mean": dif_m,
                    "excess_ci_lower": dif_l,
                    "excess_ci_upper": dif_u,
                    "interpolation_artefact_warning": flag_warn,
                })

        # ---------------- Analysis F1: Deletion Test & Paired Verdicts ----------------
        # Compute per-(location_id, baseline, ranking) mean across replicates of deletion_auc and drop_at_k3
        del_rep_metrics = (
            del_m.groupby(["repeat", "seed", "location_id", "baseline", "ranking"], as_index=False)
            .agg(deletion_auc=("p_class", "mean"))
        )
        # drop_at_k3 = p_class(0) - p_class(min(3, k_max))
        k3_target = min(3, int(del_m["k"].max()))
        p_k0 = del_m[del_m["k"] == 0].set_index(["repeat", "seed", "location_id", "baseline", "ranking"])["p_class"]
        p_k3 = del_m[del_m["k"] == k3_target].set_index(["repeat", "seed", "location_id", "baseline", "ranking"])["p_class"]
        drop3_s = (p_k0 - p_k3).rename("drop_at_k3").reset_index()
        del_rep_metrics = del_rep_metrics.merge(drop3_s, on=["repeat", "seed", "location_id", "baseline", "ranking"], how="left")

        del_site = (
            del_rep_metrics.groupby(["location_id", "baseline", "ranking"], as_index=False)
            .agg(deletion_auc=("deletion_auc", "mean"), drop_at_k3=("drop_at_k3", "mean"))
        )

        baselines_avail = sorted(del_site["baseline"].unique())
        rankings_avail = sorted(del_site["ranking"].unique())
        del_auc_vectors: Dict[Tuple[str, str], np.ndarray] = {}
        for b_name in baselines_avail:
            for r_name in rankings_avail:
                sub_br = del_site[(del_site["baseline"] == b_name) & (del_site["ranking"] == r_name)].set_index("location_id")
                vec_auc = sub_br.reindex(site_ids)["deletion_auc"].values
                vec_d3 = sub_br.reindex(site_ids)["drop_at_k3"].values
                del_auc_vectors[(b_name, r_name)] = vec_auc

                for sub_label, sub_mask in [("all_sites", np.ones(n_sites, dtype=bool)), ("confident", confident_mask)]:
                    s_idx = np.flatnonzero(sub_mask)
                    if len(s_idx) == 0:
                        continue
                    s_boot = boot_indices if sub_label == "all_sites" else np.random.default_rng(int(base_seed)).choice(len(s_idx), size=(n_bootstraps, len(s_idx)), replace=True)
                    am, al, au = _bootstrap_mean_ci(vec_auc[s_idx], s_boot)
                    dm, dl, du = _bootstrap_mean_ci(vec_d3[s_idx], s_boot)
                    all_f1_sum.append({
                        "model": m_name, "subset": sub_label, "n_sites": int(len(s_idx)),
                        "baseline": b_name, "ranking": r_name,
                        "deletion_auc_mean": am, "deletion_auc_ci_lower": al, "deletion_auc_ci_upper": au,
                        "drop_at_k3_mean": dm, "drop_at_k3_ci_lower": dl, "drop_at_k3_ci_upper": du,
                    })

        # Paired deletion comparisons: improvement = auc(B) - auc(A) (> 0 means A found important months faster -> "helps")
        pair_defs = [
            ("attention", "random"),
            ("attention", "attention_reversed"),
            ("attention", "change_magnitude"),
            ("attention", "ig_abs"),
            ("attention", "occlusion"),
            ("occlusion", "random"),
            ("ig_abs", "random"),
        ]
        f1_pair_m = []
        for sub_label, sub_mask in [("all_sites", np.ones(n_sites, dtype=bool)), ("confident", confident_mask)]:
            s_idx = np.flatnonzero(sub_mask)
            if len(s_idx) == 0:
                continue
            s_boot = boot_indices if sub_label == "all_sites" else np.random.default_rng(int(base_seed)).choice(len(s_idx), size=(n_bootstraps, len(s_idx)), replace=True)
            for b_name in baselines_avail:
                for ra, rb in pair_defs:
                    if (b_name, ra) not in del_auc_vectors or (b_name, rb) not in del_auc_vectors:
                        continue
                    # improvement = auc(rb) - auc(ra): positive => ra has LOWER deletion AUC ("helps")
                    imp_m, imp_l, imp_u = _paired_bootstrap_diff(
                        del_auc_vectors[(b_name, rb)][s_idx],
                        del_auc_vectors[(b_name, ra)][s_idx],
                        s_boot,
                    )
                    verdict = compute_verdict(imp_l, imp_u, positive_label="helps", negative_label="hurts")
                    row_p = {
                        "model": m_name, "subset": sub_label, "baseline": b_name,
                        "comparison": f"{ra} vs {rb}",
                        "diff_auc_A_minus_B": -imp_m if not np.isnan(imp_m) else np.nan,
                        "improvement_B_minus_A": imp_m,
                        "ci_95_lower": imp_l,
                        "ci_95_upper": imp_u,
                        "verdict": verdict,
                        "note": "Occlusion shares single-month removal with deletion; IG/permutation are less biased comparators.",
                    }
                    all_f1_pair.append(row_p)
                    f1_pair_m.append(row_p)

        # ---------------- Analysis F2: Rank Agreement & Top-3 Overlap ----------------
        pair_mats = [
            ("attention vs occlusion", attn_mat, occ_mat),
            ("attention vs ig_abs", attn_mat, ig_abs_mat),
            ("attention vs change_magnitude", attn_mat, chg_mat),
            ("occlusion vs ig_abs", occ_mat, ig_abs_mat),
        ]
        f2_m = []
        top3_k = min(3, t_steps)
        chance_top3 = float(top3_k) / float(t_steps)
        for sub_label, sub_mask in [("all_sites", np.ones(n_sites, dtype=bool)), ("confident", confident_mask)]:
            s_idx = np.flatnonzero(sub_mask)
            if len(s_idx) == 0:
                continue
            s_boot = boot_indices if sub_label == "all_sites" else np.random.default_rng(int(base_seed)).choice(len(s_idx), size=(n_bootstraps, len(s_idx)), replace=True)
            for pname, mat_a, mat_b in pair_mats:
                sp_arr = np.array([_safe_spearman(mat_a[i], mat_b[i]) for i in s_idx])
                kd_arr = np.array([_safe_kendall(mat_a[i], mat_b[i]) for i in s_idx])
                ov_arr = np.zeros(len(s_idx))
                for k_i, orig_i in enumerate(s_idx):
                    t3_a = set(_ranking_order_indices(mat_a[orig_i])[:top3_k])
                    t3_b = set(_ranking_order_indices(mat_b[orig_i])[:top3_k])
                    ov_arr[k_i] = len(t3_a & t3_b) / float(top3_k)

                sm, sl, su = _bootstrap_mean_ci(sp_arr, s_boot)
                km, kl, ku = _bootstrap_mean_ci(kd_arr, s_boot)
                om, ol, ou = _bootstrap_mean_ci(ov_arr, s_boot)
                row_ra = {
                    "model": m_name, "subset": sub_label, "pair": pname,
                    "spearman_mean": sm, "spearman_ci_lower": sl, "spearman_ci_upper": su,
                    "kendall_mean": km, "kendall_ci_lower": kl, "kendall_ci_upper": ku,
                    "top3_overlap_mean": om, "top3_overlap_ci_lower": ol, "top3_overlap_ci_upper": ou,
                    "top3_chance_level": chance_top3,
                    "top3_overlap_lift": (om / chance_top3) if chance_top3 > 0 else np.nan,
                }
                all_f2_rows.append(row_ra)
                f2_m.append(row_ra)

        # ---------------- Analysis F3: Permutation & Global Agreement ----------------
        perm_m = perm_df[perm_df["model"] == m_name].copy() if len(perm_df) > 0 else pd.DataFrame()
        if len(perm_m) > 0:
            rng_p = np.random.default_rng(int(base_seed) + 51)
            for (k_kind, nm), grp in perm_m.groupby(["kind", "name"]):
                vals = grp["auc_drop"].values.astype(float)
                p_boot = rng_p.choice(len(vals), size=(n_bootstraps, len(vals)), replace=True)
                pm, pl, pu = _bootstrap_mean_ci(vals, p_boot)
                all_f3_perm.append({
                    "model": m_name, "kind": k_kind, "name": str(nm),
                    "n_fold_evals": len(vals), "auc_drop_mean": pm,
                    "ci_lower": pl, "ci_upper": pu,
                })

            month_perm = perm_m[perm_m["kind"] == "month"].copy()
            month_perm["month_int"] = month_perm["name"].astype(int)
            m_imp = month_perm.groupby("month_int")["auc_drop"].mean().reindex(range(1, t_steps + 1)).values
            for cls_lbl, cls_mask in [("all", np.ones(n_sites, dtype=bool)), ("mining", y_sites == 1), ("non_mining", y_sites == 0)]:
                if not cls_mask.any():
                    continue
                for mth_name, mat_v in [("attention", attn_mat), ("occlusion", occ_mat), ("ig_abs", ig_abs_mat)]:
                    mean_curve = np.mean(mat_v[cls_mask], axis=0)
                    all_f3_glob.append({
                        "model": m_name, "subset": cls_lbl, "method": mth_name,
                        "spearman_with_perm_month": _safe_spearman(m_imp, mean_curve),
                    })

        # Channel-level IG share per class
        avail_ch_cols = [c for c in IG_CHANNEL_COLS if c in exp_site_month.columns]
        if avail_ch_cols:
            site_ch_sum = exp_site_month.groupby("location_id")[avail_ch_cols].sum().reindex(site_ids)
            for cls_lbl, cls_mask in [("all", np.ones(n_sites, dtype=bool)), ("mining", y_sites == 1), ("non_mining", y_sites == 0)]:
                if not cls_mask.any():
                    continue
                sub_s = site_ch_sum.iloc[np.flatnonzero(cls_mask)]
                tot = float(sub_s.values.sum())
                for col_c in avail_ch_cols:
                    all_f3_glob.append({
                        "model": m_name, "subset": cls_lbl, "method": f"ig_share_{col_c}",
                        "spearman_with_perm_month": float(sub_s[col_c].sum() / tot) if tot > 0 else np.nan,
                    })

        # ---------------- Analysis F4: Within-Site Replicate Stability ----------------
        replicates_list = sorted(oof_m.groupby(["repeat", "seed"]).groups.keys())
        if len(replicates_list) >= 2:
            for col_name in ("attention", "occlusion", "ig_abs"):
                rep_mats = []
                for rep_r, rep_s in replicates_list:
                    sub_r = exp_m[(exp_m["repeat"] == rep_r) & (exp_m["seed"] == rep_s)]
                    rmat = np.full((n_sites, t_steps), np.nan)
                    for row in sub_r.itertuples():
                        si = site_idx_map.get(str(row.location_id))
                        if si is not None:
                            rmat[si, int(row.month) - 1] = float(getattr(row, col_name))
                    rep_mats.append(rmat)

                site_stabs = np.full(n_sites, np.nan)
                for si in range(n_sites):
                    pair_vals = []
                    for r1 in range(len(rep_mats)):
                        for r2 in range(r1 + 1, len(rep_mats)):
                            if not np.isnan(rep_mats[r1][si]).any() and not np.isnan(rep_mats[r2][si]).any():
                                sv = _safe_spearman(rep_mats[r1][si], rep_mats[r2][si])
                                if not np.isnan(sv):
                                    pair_vals.append(sv)
                    if pair_vals:
                        site_stabs[si] = float(np.mean(pair_vals))

                sm, sl, su = _bootstrap_mean_ci(site_stabs, boot_indices)
                all_f4_rows.append({
                    "model": m_name, "method": col_name, "n_replicates": len(replicates_list),
                    "spearman_stability_mean": sm, "ci_lower": sl, "ci_upper": su,
                })
        else:
            all_f4_rows.append({
                "model": m_name, "method": "all", "n_replicates": len(replicates_list),
                "spearman_stability_mean": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                "note": "Skipped: requires >= 2 replicates.",
            })

        # ---------------- Analysis F5: Sanity Checks ----------------
        f5_m = []
        if "random_init" in san_attn_mats:
            sp_ri = np.array([_safe_spearman(attn_mat[i], san_attn_mats["random_init"][i]) for i in range(n_sites)])
            rm, rl, ru = _bootstrap_mean_ci(sp_ri, boot_indices)
            r_row = {
                "model": m_name, "sanity_model": "random_init", "check_type": "spearman_with_trained",
                "baseline": "none", "mean_diff": rm, "ci_lower": rl, "ci_upper": ru, "verdict": "descriptive",
            }
            all_f5_rows.append(r_row)
            f5_m.append(r_row)

        if len(san_del_df) > 0:
            sub_sd = san_del_df[san_del_df["model"] == m_name]
            if len(sub_sd) > 0:
                s_auc_df = sub_sd.groupby(["sanity_model", "location_id", "baseline"], as_index=False).agg(deletion_auc=("p_class", "mean"))
                for s_mod in sorted(s_auc_df["sanity_model"].unique()):
                    for b_name in baselines_avail:
                        ss = s_auc_df[(s_auc_df["sanity_model"] == s_mod) & (s_auc_df["baseline"] == b_name)].set_index("location_id")
                        if (b_name, "attention") not in del_auc_vectors or len(ss) == 0:
                            continue
                        san_vec = ss.reindex(site_ids)["deletion_auc"].values
                        tr_vec = del_auc_vectors[(b_name, "attention")]
                        # Positive (san_vec - tr_vec) means trained attention has lower deletion AUC ("helps")
                        dm, dl, du = _paired_bootstrap_diff(san_vec, tr_vec, boot_indices)
                        verd = compute_verdict(dl, du, positive_label="helps", negative_label="hurts")
                        r_row = {
                            "model": m_name, "sanity_model": s_mod, "check_type": "deletion_vs_trained",
                            "baseline": b_name, "mean_diff": dm, "ci_lower": dl, "ci_upper": du, "verdict": verd,
                        }
                        all_f5_rows.append(r_row)
                        f5_m.append(r_row)

        # ---------------- Analysis F6: Verdict Rule ----------------
        f1_sum_m_df = pd.DataFrame([r for r in all_f1_sum if r["model"] == m_name])
        interp_res = interpret_faithfulness(
            pd.DataFrame(f1_pair_m),
            pd.DataFrame(f2_m),
            deletion_summary_df=f1_sum_m_df,
            sanity_checks_df=pd.DataFrame(f5_m),
        )
        interpretations[m_name] = interp_res

    # Assemble DataFrames & Save CSVs
    a_df = pd.DataFrame(all_a_rows)
    b_df = pd.DataFrame(all_b_rows)
    c_df = pd.DataFrame(all_c_rows)
    d_df = pd.DataFrame(all_d_rows)
    e_df = pd.DataFrame(all_e_rows)
    f1_sum_df = pd.DataFrame(all_f1_sum)
    f1_pair_df = pd.DataFrame(all_f1_pair)
    f2_df = pd.DataFrame(all_f2_rows)
    f3_perm_df = pd.DataFrame(all_f3_perm)
    f3_glob_df = pd.DataFrame(all_f3_glob)
    f4_df = pd.DataFrame(all_f4_rows)
    f5_df = pd.DataFrame(all_f5_rows)

    a_df.to_csv(os.path.join(run_dir, "attention_by_class_month.csv"), index=False)
    b_df.to_csv(os.path.join(run_dir, "attention_concentration.csv"), index=False)
    c_df.to_csv(os.path.join(run_dir, "attention_discriminability.csv"), index=False)
    d_df.to_csv(os.path.join(run_dir, "attention_vs_data.csv"), index=False)
    e_df.to_csv(os.path.join(run_dir, "attention_vs_interpolation.csv"), index=False)
    f1_sum_df.to_csv(os.path.join(run_dir, "faithfulness_deletion.csv"), index=False)
    f1_pair_df.to_csv(os.path.join(run_dir, "faithfulness_deletion_paired.csv"), index=False)
    f2_df.to_csv(os.path.join(run_dir, "rank_agreement.csv"), index=False)
    f3_perm_df.to_csv(os.path.join(run_dir, "permutation_summary.csv"), index=False)
    f3_glob_df.to_csv(os.path.join(run_dir, "global_agreement.csv"), index=False)
    f4_df.to_csv(os.path.join(run_dir, "stability.csv"), index=False)
    f5_df.to_csv(os.path.join(run_dir, "sanity_checks.csv"), index=False)

    with open(os.path.join(run_dir, "interpretation.json"), "w") as f:
        json.dump(interpretations, f, indent=2)
    with open(os.path.join(run_dir, "interpretation.txt"), "w") as f:
        for m_name, ir in interpretations.items():
            f.write(f"=== {m_name} ===\n{ir['plain_sentence']}\n\n")

    # Also compute overall ROC-AUC table for Stage 4 consistency verification
    oof_aucs = []
    for m_name in models:
        sub_m = oof_df[oof_df["model"] == m_name]
        rep_aucs = [
            _fast_auc(rg["y_true"].values, rg["y_prob"].values)
            for _, rg in sub_m.groupby(["repeat", "seed"])
        ]
        oof_aucs.append({"model": m_name, "roc_auc_mean": float(np.nanmean(rep_aucs))})
    auc_summary_df = pd.DataFrame(oof_aucs)

    # Generate required summary figures for primary model (first model)
    primary_model = models[0] if models else None
    if primary_model:
        _plot_stage7_figures(
            run_dir=run_dir,
            primary_model=primary_model,
            a_df=a_df,
            del_df=del_df,
            f1_sum_df=f1_sum_df,
            f2_df=f2_df,
            exp_df=exp_df,
            f3_perm_df=f3_perm_df,
            san_exp_df=san_exp_df,
            t_steps=t_steps,
        )

    if run_config is not None:
        with open(os.path.join(run_dir, "run_config.json"), "w") as f:
            json.dump(run_config, f, indent=2)

    return {
        "a": a_df,
        "b": b_df,
        "c": c_df,
        "d": d_df,
        "e": e_df,
        "f1_summary": f1_sum_df,
        "f1_paired": f1_pair_df,
        "f2": f2_df,
        "f3_perm": f3_perm_df,
        "f3_global": f3_glob_df,
        "f4": f4_df,
        "f5": f5_df,
        "interpretations": interpretations,
        "auc_summary": auc_summary_df,
        "warnings": warnings_list,
    }


def _plot_stage7_figures(
    run_dir: str,
    primary_model: str,
    a_df: pd.DataFrame,
    del_df: pd.DataFrame,
    f1_sum_df: pd.DataFrame,
    f2_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    f3_perm_df: pd.DataFrame,
    san_exp_df: pd.DataFrame,
    t_steps: int,
) -> None:
    """Generates the 6 core Stage 7 figures into `run_dir`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. attention_by_month.png
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sub_a = a_df[(a_df["model"] == primary_model) & (a_df["group_type"] == "class")]
    for gname, col in [("mining", "#d62728"), ("non_mining", "#1f77b4")]:
        g = sub_a[sub_a["group_name"] == gname].sort_values("month")
        if len(g) > 0:
            ax.plot(g["month"], g["attention_mean"], marker="o", color=col, label=f"{gname} (n={int(g['n_sites'].iloc[0])})")
            ax.fill_between(g["month"], g["ci_lower"], g["ci_upper"], color=col, alpha=0.18)
    ax.axhline(1.0 / t_steps, color="gray", linestyle="--", label=f"Uniform (1/{t_steps})")
    ax.set_xticks(range(1, t_steps + 1))
    ax.set_xlabel("Month (1-12)")
    ax.set_ylabel("Mean Attention Weight")
    ax.set_title(f"Attention by Month & Class (Descriptive Only) — {primary_model}")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "attention_by_month.png"), dpi=150)
    plt.close(fig)

    # 2. attention_by_month_country.png
    sub_ac = a_df[(a_df["model"] == primary_model) & (a_df["group_type"] == "country_class")]
    countries_found = sorted({gn.rsplit("_", 1)[0] if gn.endswith("_mining") else gn.replace("_non_mining", "") for gn in sub_ac["group_name"]})
    if countries_found:
        ncols = min(3, len(countries_found))
        nrows = int(np.ceil(len(countries_found) / float(ncols)))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows), squeeze=False, sharex=True, sharey=True)
        for idx, c_name in enumerate(countries_found):
            ax = axes[idx // ncols, idx % ncols]
            for suf, col in [("mining", "#d62728"), ("non_mining", "#1f77b4")]:
                g = sub_ac[sub_ac["group_name"] == f"{c_name}_{suf}"].sort_values("month")
                if len(g) > 0:
                    ax.plot(g["month"], g["attention_mean"], marker="o", markersize=3.5, color=col, label=suf)
                    ax.fill_between(g["month"], g["ci_lower"], g["ci_upper"], color=col, alpha=0.15)
            ax.axhline(1.0 / t_steps, color="gray", linestyle="--", linewidth=1)
            ax.set_title(c_name)
            ax.grid(True, linestyle=":", alpha=0.5)
            if idx == 0:
                ax.legend(fontsize=8)
        for j in range(len(countries_found), nrows * ncols):
            axes[j // ncols, j % ncols].axis("off")
        fig.suptitle(f"Attention by Country (Northern/Southern Hemispheres Differ) — {primary_model}", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "attention_by_month_country.png"), dpi=150)
        plt.close(fig)

    # 3. deletion_curves.png
    sub_del = del_df[del_df["model"] == primary_model]
    baselines = sorted(sub_del["baseline"].unique())
    if baselines:
        fig, axes = plt.subplots(1, len(baselines), figsize=(6.2 * len(baselines), 4.6), squeeze=False, sharey=True)
        agg = sub_del.groupby(["baseline", "ranking", "k", "location_id"], as_index=False)["p_class"].mean()
        for bi, b_name in enumerate(baselines):
            ax = axes[0, bi]
            sb = agg[agg["baseline"] == b_name]
            for rname in sorted(sb["ranking"].unique()):
                sr = sb[sb["ranking"] == rname]
                g = sr.groupby("k")["p_class"].agg(["mean", "std", "count"]).reset_index()
                se = 1.96 * g["std"].fillna(0.0) / np.sqrt(np.maximum(g["count"], 1))
                ax.plot(g["k"], g["mean"], marker="o", markersize=3.5, label=rname)
                ax.fill_between(g["k"], g["mean"] - se, g["mean"] + se, alpha=0.12)
            ax.set_title(f"Baseline: {b_name}")
            ax.set_xlabel("Months Removed (k)")
            if bi == 0:
                ax.set_ylabel("Predicted Class Probability p_class(k)")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=8)
        fig.suptitle(f"Deletion Faithfulness Curves (Lower Curve = More Faithful) — {primary_model}", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "deletion_curves.png"), dpi=150)
        plt.close(fig)

    # 4. faithfulness_summary.png (forest plot of deletion AUC)
    sub_f1 = f1_sum_df[(f1_sum_df["model"] == primary_model) & (f1_sum_df["subset"] == "all_sites")]
    if len(sub_f1) > 0:
        fig, axes = plt.subplots(1, len(baselines), figsize=(6.0 * len(baselines), 4.2), squeeze=False, sharey=True)
        for bi, b_name in enumerate(baselines):
            ax = axes[0, bi]
            sb = sub_f1[sub_f1["baseline"] == b_name].sort_values("deletion_auc_mean", ascending=True)
            y_pos = np.arange(len(sb))
            mvals = sb["deletion_auc_mean"].values
            elo = np.maximum(0.0, mvals - sb["deletion_auc_ci_lower"].values)
            ehi = np.maximum(0.0, sb["deletion_auc_ci_upper"].values - mvals)
            ax.errorbar(mvals, y_pos, xerr=[elo, ehi], fmt="o", capsize=4, elinewidth=2, color="#1f77b4")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sb["ranking"].values)
            ax.set_title(f"Deletion AUC ({b_name})")
            ax.set_xlabel("Mean Deletion AUC (Lower = Better)")
            ax.grid(axis="x", linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "faithfulness_summary.png"), dpi=150)
        plt.close(fig)

    # 5. rank_agreement.png
    sub_exp = exp_df[exp_df["model"] == primary_model].groupby(["location_id", "month"], as_index=False)[["attention", "occlusion", "ig_abs", "change_magnitude"]].mean()
    lids_u = sorted(sub_exp["location_id"].unique())
    pairs_dist: Dict[str, List[float]] = {
        "attention vs occlusion": [], "attention vs ig_abs": [], "attention vs change_magnitude": [], "occlusion vs ig_abs": []
    }
    for lid in lids_u:
        sl = sub_exp[sub_exp["location_id"] == lid].sort_values("month")
        a, o, g, c = sl["attention"].values, sl["occlusion"].values, sl["ig_abs"].values, sl["change_magnitude"].values
        pairs_dist["attention vs occlusion"].append(_safe_spearman(a, o))
        pairs_dist["attention vs ig_abs"].append(_safe_spearman(a, g))
        pairs_dist["attention vs change_magnitude"].append(_safe_spearman(a, c))
        pairs_dist["occlusion vs ig_abs"].append(_safe_spearman(o, g))
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    labels = list(pairs_dist.keys())
    clean_data = [[v for v in pairs_dist[k] if not np.isnan(v)] or [0.0] for k in labels]
    ax.boxplot(clean_data, tick_labels=labels, orientation="horizontal")
    ax.axvline(0.0, color="gray", linestyle="--")
    ax.axvline(0.3, color="green", linestyle=":", label="Threshold 0.30")
    ax.set_xlabel("Per-Site Spearman Rank Correlation")
    ax.set_title(f"Rank Agreement Across Explanation Methods — {primary_model}")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "rank_agreement.png"), dpi=150)
    plt.close(fig)

    # 6. global_importance.png
    sub_perm = f3_perm_df[f3_perm_df["model"] == primary_model]
    if len(sub_perm) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        pm = sub_perm[sub_perm["kind"] == "month"].copy()
        pm["m"] = pm["name"].astype(int)
        pm = pm.sort_values("m")
        axes[0].bar(pm["m"], pm["auc_drop_mean"], color="#2ca02c", alpha=0.8)
        ax0_t = axes[0].twinx()
        att_mean_m = sub_exp.groupby("month")["attention"].mean().reindex(range(1, t_steps + 1)).values
        ax0_t.plot(range(1, t_steps + 1), att_mean_m, color="#d62728", marker="o", label="Mean attention")
        axes[0].set_title("Global Month Permutation AUC Drop vs Attention")
        axes[0].set_xlabel("Month")
        axes[0].set_ylabel("AUC Drop")
        ax0_t.set_ylabel("Mean Attention")

        pc = sub_perm[sub_perm["kind"] == "channel"].sort_values("auc_drop_mean", ascending=True)
        axes[1].barh(pc["name"], pc["auc_drop_mean"], color="#1f77b4", alpha=0.85)
        axes[1].set_title("Global Channel Permutation Importance")
        axes[1].set_xlabel("Mean ROC-AUC Drop")
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "global_importance.png"), dpi=150)
        plt.close(fig)

    # 7. sanity_checks.png
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    att_tr = sub_exp.groupby("month")["attention"].mean().reindex(range(1, t_steps + 1))
    ax.plot(att_tr.index, att_tr.values, marker="o", linewidth=2, color="#1f77b4", label="Trained model")
    if len(san_exp_df) > 0:
        sub_san = san_exp_df[san_exp_df["model"] == primary_model]
        for s_mod, col, ls in [("random_init", "#ff7f0e", "--"), ("label_shuffled", "#d62728", ":")]:
            ss = sub_san[sub_san["sanity_model"] == s_mod]
            if len(ss) > 0:
                sm_m = ss.groupby("month")["attention"].mean().reindex(range(1, t_steps + 1))
                ax.plot(sm_m.index, sm_m.values, marker="s", linestyle=ls, color=col, label=s_mod)
    ax.axhline(1.0 / t_steps, color="gray", linestyle="--", alpha=0.6, label="Uniform")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean Attention Weight")
    ax.set_title(f"Sanity Checks: Trained vs Untrained/Shuffled Attention — {primary_model}")
    ax.legend(loc="best")
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "sanity_checks.png"), dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 8. Case Study Selection (Strictly Attention-Free Rules) & Candidate Figures
# -----------------------------------------------------------------------------
def select_case_studies(
    oof_df: pd.DataFrame,
    dataset: Dict[str, Any],
    observed_mask: np.ndarray,
    locations_df: pd.DataFrame,
    n_candidates: int = 3,
    cropland_match: str = "crop",
    failure_prefer_genuine: bool = True,
    hard_sites_df: Optional[pd.DataFrame] = None,
    label_audit_df: Optional[pd.DataFrame] = None,
    threshold: float = 0.5,
    seed: int = 42,
    case_ids_override: Optional[Sequence[str]] = None,
    model_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Deterministically selects case-study candidates using fixed criteria that NEVER inspect
    attention weights, occlusion drops, or IG attributions.
    """
    # Filter to a single model when multiple exist (never touches explanation columns)
    if model_name is None and len(oof_df) > 0:
        model_name = sorted(oof_df["model"].unique())[0]
    oof_sub = oof_df[oof_df["model"] == model_name].copy() if model_name else oof_df.copy()
    oof_sub["location_id"] = oof_sub["location_id"].astype(str)

    valid_lids = set(str(x) for x in dataset["location_ids"])
    oof_sub = oof_sub[oof_sub["location_id"].isin(valid_lids)].copy()

    X = dataset["X"]
    roles = resolve_channel_roles(dataset["feature_names"])
    ndvi_ch = roles["ndvi"]
    lid_to_idx = {str(lid): i for i, lid in enumerate(dataset["location_ids"])}

    # Precompute replicate-level summary strictly from predictions & input data
    agg = (
        oof_sub.groupby("location_id", as_index=False)
        .agg(
            y_true=("y_true", "first"),
            mean_p=("y_prob", "mean"),
            std_p=("y_prob", lambda s: float(np.std(s, ddof=0))),
            min_p=("y_prob", "min"),
            max_p=("y_prob", "max"),
            n_reps=("y_prob", "count"),
        )
    )
    agg["pred_label"] = (agg["mean_p"] >= threshold).astype(int)
    agg["consistent_error_score"] = np.abs(agg["y_true"].astype(float) - agg["mean_p"].astype(float))

    # Attach metadata (country, land_cover_class, maps_link)
    loc_meta = locations_df.copy()
    loc_meta["location_id"] = loc_meta["location_id"].astype(str)
    for col in ("country", "land_cover_class", "maps_link"):
        if col not in loc_meta.columns:
            loc_meta[col] = ""
    loc_meta = loc_meta[["location_id", "country", "land_cover_class", "maps_link"]].drop_duplicates("location_id")
    meta_df = agg.merge(loc_meta, on="location_id", how="left")
    meta_df["country"] = meta_df["country"].fillna("unknown").astype(str)
    meta_df["land_cover_class"] = meta_df["land_cover_class"].fillna("").astype(str)
    meta_df["maps_link"] = meta_df["maps_link"].fillna("").astype(str)

    # Interpolated NDVI months and NDVI amplitude (p95 - p5) from UNSCALED NDVI
    n_interps = []
    ndvi_amps = []
    for lid in meta_df["location_id"]:
        g_i = lid_to_idx[str(lid)]
        n_interps.append(int((~observed_mask[g_i]).sum()))
        ndvi_vals = X[g_i, :, ndvi_ch]
        ndvi_amps.append(float(np.percentile(ndvi_vals, 95) - np.percentile(ndvi_vals, 5)))
    meta_df["n_interp_ndvi"] = n_interps
    meta_df["ndvi_amplitude_p95_p5"] = ndvi_amps

    # Optional Stage 6 annotations
    audit_map: Dict[str, str] = {}
    if label_audit_df is not None and len(label_audit_df) > 0:
        la = label_audit_df.copy()
        la["location_id"] = la["location_id"].astype(str)
        if "audit_category" in la.columns:
            audit_map = dict(zip(la["location_id"], la["audit_category"].astype(str)))
    meta_df["audit_category"] = meta_df["location_id"].map(lambda lid: audit_map.get(lid, "not audited"))

    hard_rank_map: Dict[str, int] = {}
    if hard_sites_df is not None and len(hard_sites_df) > 0:
        hs = hard_sites_df.copy()
        hs["location_id"] = hs["location_id"].astype(str)
        if "consistent_error_score" in hs.columns:
            hs = hs.sort_values("consistent_error_score", ascending=False).reset_index(drop=True)
        for rk, r_row in enumerate(hs.itertuples(), start=1):
            hard_rank_map[str(r_row.location_id)] = rk
    meta_df["hard_site_rank"] = meta_df["location_id"].map(lambda lid: hard_rank_map.get(lid, np.nan))

    # Deterministic seeded tie-breaker per location_id (never changes unless seed changes)
    rng = np.random.default_rng(int(seed))
    tie_scores = {lid: float(rng.random()) for lid in sorted(meta_df["location_id"])}
    meta_df["_tie"] = meta_df["location_id"].map(tie_scores)

    # Override with manual case IDs if requested
    if case_ids_override is not None and len(case_ids_override) > 0:
        ov_rows = []
        meta_idx = meta_df.set_index("location_id")
        for rank_i, lid in enumerate(case_ids_override, start=1):
            lid_s = str(lid).strip()
            if lid_s not in meta_idx.index:
                raise ValueError(f"--case_ids location '{lid_s}' not found in predictions/dataset.")
            rec = meta_idx.loc[lid_s].to_dict()
            rec["location_id"] = lid_s
            rec["case_type"] = "hand_chosen"
            rec["sub_type"] = "hand_chosen"
            rec["rank"] = rank_i
            rec["selection_note"] = "Hand-chosen via --case_ids"
            ov_rows.append(rec)
        out_ov = pd.DataFrame(ov_rows)
        return out_ov.drop(columns=["_tie"], errors="ignore")

    selected_rows: List[Dict[str, Any]] = []

    def _emit(df_sub: pd.DataFrame, case_type: str, sub_type: str, note: str):
        for rk, d in enumerate(df_sub.head(n_candidates).to_dict(orient="records"), start=1):
            d.pop("_tie", None)
            d["case_type"] = case_type
            d["sub_type"] = sub_type
            d["rank"] = rk
            d["selection_note"] = note
            selected_rows.append(d)

    # 1. clear_mine
    cm_base = meta_df[
        (meta_df["y_true"] == 1)
        & (meta_df["min_p"] >= threshold)
        & (meta_df["n_interp_ndvi"] <= 1)
    ].copy()
    cm_strict = cm_base[cm_base["std_p"] <= 0.05]
    if len(cm_strict) >= n_candidates:
        cm_pool = cm_strict.sort_values(["mean_p", "_tie"], ascending=[False, True])
        _emit(cm_pool, "clear_mine", "clear_mine", "std_p <= 0.05, all reps correct, <=1 interp")
    else:
        cm_pool = cm_base.sort_values(["std_p", "mean_p", "_tie"], ascending=[True, False, True])
        _emit(cm_pool, "clear_mine", "clear_mine", "Relaxed std_p > 0.05 preference to fill candidates")

    # 2. harvest_drop_cropland (label=0, land_cover matches cropland_match, top quintile amplitude)
    neg_df = meta_df[meta_df["y_true"] == 0].copy()
    pat = str(cropland_match).strip().lower()
    matching_classes = sorted({
        lc for lc in neg_df["land_cover_class"]
        if lc and lc.lower() != "nan" and pat in lc.lower()
    })
    print(f"[Case Studies] Cropland match '{cropland_match}' matched land_cover_classes: {matching_classes}")
    if not matching_classes:
        avail_lc = sorted({lc for lc in neg_df["land_cover_class"] if lc and lc.lower() != "nan"})
        raise ValueError(
            f"No negative land_cover_class matched --cropland_match '{cropland_match}'. "
            f"Available classes: {avail_lc}"
        )

    crop_df = neg_df[neg_df["land_cover_class"].isin(matching_classes)].copy()
    q80 = float(np.percentile(crop_df["ndvi_amplitude_p95_p5"].values, 80))
    crop_top = crop_df[crop_df["ndvi_amplitude_p95_p5"] >= q80].copy()

    crop_corr = crop_top[crop_top["mean_p"] < threshold].sort_values(["mean_p", "_tie"], ascending=[True, True])
    crop_fool = crop_top[crop_top["mean_p"] >= threshold].sort_values(["mean_p", "_tie"], ascending=[False, True])
    _emit(crop_corr, "harvest_drop_cropland", "2a_correct_not_fooled", f"Top quintile NDVI amp (>= {q80:.3f}), lowest mean_p")
    _emit(crop_fool, "harvest_drop_cropland", "2b_fooled_fp", f"Top quintile NDVI amp (>= {q80:.3f}), highest mean_p FP")

    # 3. cloud_heavy (per class: >= 3 interp NDVI months, relax to >= 2 if none)
    for cls_val, stype in [(1, "cloud_heavy_mining"), (0, "cloud_heavy_nonmining")]:
        c_pool = meta_df[
            (meta_df["y_true"] == cls_val)
            & (meta_df["pred_label"] == cls_val)
        ].copy()
        c_3 = c_pool[c_pool["n_interp_ndvi"] >= 3]
        note_c = "n_interp_ndvi >= 3"
        if len(c_3) == 0:
            c_3 = c_pool[c_pool["n_interp_ndvi"] >= 2]
            note_c = "Relaxed to n_interp_ndvi >= 2 (none had >= 3)"
            print(f"[Notice] No {stype} sites had >=3 interpolated NDVI months; relaxed to >=2.")
        sort_asc = (cls_val == 0)
        c_sorted = c_3.sort_values(["mean_p", "_tie"], ascending=[sort_asc, True])
        _emit(c_sorted, stype, stype, note_c)

    # 4. failure (largest consistent error score, split FN vs FP)
    bad_audit = {"label_suspect", "time_mismatch"}
    for cls_val, stype in [(1, "failure_fn"), (0, "failure_fp")]:
        f_pool = meta_df[(meta_df["y_true"] == cls_val) & (meta_df["pred_label"] != cls_val)].copy()
        if failure_prefer_genuine and audit_map:
            genuine = f_pool[~f_pool["audit_category"].isin(bad_audit)]
            if len(genuine) >= n_candidates:
                f_pool = genuine
                note_f = "Genuine errors preferred (excluded label_suspect/time_mismatch)"
            else:
                f_pool = f_pool.assign(_is_bad=f_pool["audit_category"].isin(bad_audit).astype(int)).sort_values(
                    ["_is_bad", "consistent_error_score", "_tie"], ascending=[True, False, True]
                )
                _emit(f_pool.drop(columns=["_is_bad"]), stype, stype, "Preferred genuine; supplemented from audited pool")
                continue
        else:
            note_f = "Largest consistent error score"
        f_sorted = f_pool.sort_values(["consistent_error_score", "_tie"], ascending=[False, True])
        _emit(f_sorted, stype, stype, note_f)

    return pd.DataFrame(selected_rows)


def plot_case_studies(
    candidates_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    ig_mat_by_lid: Optional[Dict[str, np.ndarray]],
    dataset: Dict[str, Any],
    raw_ndvi: np.ndarray,
    observed_mask: np.ndarray,
    output_dir: str,
    model_name: Optional[str] = None,
) -> List[str]:
    """
    Renders one 3-panel figure per selected candidate plus `case_summary.png` (2x2 grid).
    Never downloads imagery; prints `maps_link` as text.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(candidates_df) == 0:
        return []

    if model_name is None:
        model_name = sorted(exp_df["model"].unique())[0]
    exp_m = exp_df[exp_df["model"] == model_name].copy()
    exp_m["location_id"] = exp_m["location_id"].astype(str)

    X = dataset["X"]
    feature_names = dataset["feature_names"]
    roles = resolve_channel_roles(feature_names)
    lid_to_idx = {str(lid): i for i, lid in enumerate(dataset["location_ids"])}
    t_steps = X.shape[1]
    months = np.arange(1, t_steps + 1)
    saved_paths: List[str] = []

    def _draw_panel_a(ax, lid_s: str, title_str: str):
        g_i = lid_to_idx[lid_s]
        ndvi_series = X[g_i, :, roles["ndvi"]]
        vh_series = X[g_i, :, roles["vh"]]
        obs_row = observed_mask[g_i]

        sub_l = exp_m[exp_m["location_id"] == lid_s]
        att_grp = sub_l.groupby("month")["attention"].agg(["mean", "min", "max"]).reindex(months)

        for t_i in range(t_steps):
            if not obs_row[t_i]:
                ax.axvspan(t_i + 0.5, t_i + 1.5, color="#cccccc", alpha=0.35, label="Interp NDVI" if t_i == np.flatnonzero(~obs_row)[0] else None)

        ax_att = ax.twinx()
        ax_att.bar(months, att_grp["mean"].fillna(0.0), width=0.5, color="#ff7f0e", alpha=0.28, label="Attention")
        ax_att.fill_between(months, att_grp["min"].fillna(0.0), att_grp["max"].fillna(0.0), color="#ff7f0e", alpha=0.15)
        ax_att.set_ylabel("Attention", color="#d95f02", fontsize=8.5)

        l1, = ax.plot(months, ndvi_series, marker="o", color="#2ca02c", linewidth=2, label="NDVI")
        ax.set_ylabel("NDVI", color="#2ca02c", fontsize=8.5)
        ax_vh = ax.twinx()
        ax_vh.spines["right"].set_position(("axes", 1.13))
        l2, = ax_vh.plot(months, vh_series, marker="s", linestyle="--", color="#1f77b4", linewidth=1.6, label="VH (dB)")
        ax_vh.set_ylabel("VH (dB)", color="#1f77b4", fontsize=8.5)

        ax.set_xticks(months)
        ax.set_title(title_str, fontsize=9.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(handles=[l1, l2], loc="upper left", fontsize=7.5)

    for row in candidates_df.itertuples():
        lid_s = str(row.location_id)
        if lid_s not in lid_to_idx:
            continue
        sub_l = exp_m[exp_m["location_id"] == lid_s]
        site_m = sub_l.groupby("month")[["attention", "occlusion", "ig_abs"]].mean().reindex(months).fillna(0.0)
        att_v = site_m["attention"].values
        occ_v = site_m["occlusion"].values
        ig_v = site_m["ig_abs"].values

        # Signed IG heatmap matrix (12 x 6) if passed, else approximate using signed/channel columns
        if ig_mat_by_lid is not None and lid_s in ig_mat_by_lid:
            hm = ig_mat_by_lid[lid_s]
        else:
            hm = np.zeros((t_steps, len(feature_names)))
            # Use channel |IG| scaled by overall sign of ig_signed per month as fallback
            signed_m = sub_l.groupby("month")["ig_signed"].mean().reindex(months).fillna(0.0).values
            signs = np.where(signed_m >= 0, 1.0, -1.0)
            col_map = {
                roles["ndvi"]: "ig_abs_ndvi", roles["vh"]: "ig_abs_vh",
                roles["delta_ndvi"]: "ig_abs_delta_ndvi", roles["delta_vh"]: "ig_abs_delta_vh",
                roles["roll_ndvi"]: "ig_abs_roll_ndvi", roles["roll_vh"]: "ig_abs_roll_vh",
            }
            for c_i, cname in col_map.items():
                if cname in sub_l.columns:
                    hm[:, c_i] = signs * sub_l.groupby("month")[cname].mean().reindex(months).fillna(0.0).values

        fig, axes = plt.subplots(3, 1, figsize=(10.5, 11.2))
        hdr = (
            f"{row.sub_type} #{row.rank} | {lid_s} | {row.country} | "
            f"lc={row.land_cover_class or 'N/A'} | y={row.y_true} | "
            f"p={row.mean_p:.3f}+-{row.std_p:.3f} | audit={row.audit_category}\n"
            f"Maps: {row.maps_link} ({row.selection_note})"
        )
        fig.suptitle(hdr, fontsize=10, fontweight="bold")

        _draw_panel_a(axes[0], lid_s, "Panel (a): Raw Satellite Series (Interpolated NDVI Shaded) & Attention")

        # Panel (b): IG heatmap (channel x month for wide readability)
        vmax = float(np.max(np.abs(hm))) if np.max(np.abs(hm)) > 0 else 1.0
        im = axes[1].imshow(hm.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1].set_yticks(range(len(feature_names)))
        axes[1].set_yticklabels(feature_names, fontsize=8.5)
        axes[1].set_xticks(range(t_steps))
        axes[1].set_xticklabels(months)
        axes[1].set_title("Panel (b): Integrated Gradients Heatmap (Red = Mining, Blue = Non-Mining)")
        fig.colorbar(im, ax=axes[1], fraction=0.025, pad=0.02)

        # Panel (c): 3 normalized bar series per month
        def _norm1(v: np.ndarray, pos_only: bool = False) -> np.ndarray:
            arr = np.maximum(v, 0.0) if pos_only else np.abs(v)
            s = float(np.sum(arr))
            return (arr / s) if s > 0 else np.zeros_like(arr)

        a_n = _norm1(att_v)
        o_n = _norm1(occ_v, pos_only=True)
        g_n = _norm1(ig_v)
        w = 0.26
        axes[2].bar(months - w, a_n, width=w, color="#ff7f0e", label="Attention (norm)")
        axes[2].bar(months, o_n, width=w, color="#1f77b4", label="Occlusion+ (norm)")
        axes[2].bar(months + w, g_n, width=w, color="#2ca02c", label="|IG| (norm)")
        sp_ao = _safe_spearman(att_v, occ_v)
        sp_ag = _safe_spearman(att_v, ig_v)
        axes[2].set_xticks(months)
        axes[2].set_xlabel("Month (1-12)")
        axes[2].set_ylabel("Normalized Share")
        axes[2].set_title(
            f"Panel (c): Normalized Attribution Comparison | Spearman(attn,occ)={sp_ao:.2f}, Spearman(attn,ig)={sp_ag:.2f}"
        )
        axes[2].legend(loc="best", fontsize=8.5)
        axes[2].grid(True, linestyle=":", alpha=0.45)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fname = f"case_{row.sub_type}_{row.rank}_{lid_s}.png"
        out_p = os.path.join(output_dir, fname)
        plt.savefig(out_p, dpi=150)
        plt.close(fig)
        saved_paths.append(out_p)

    # 2x2 case_summary.png picking top rank=1 across main types
    main_types = ["clear_mine", "harvest_drop_cropland", "cloud_heavy_mining", "failure_fn"]
    picks = []
    for mt in main_types:
        sub_p = candidates_df[candidates_df["case_type"] == mt]
        if len(sub_p) == 0 and mt == "failure_fn":
            sub_p = candidates_df[candidates_df["case_type"] == "failure_fp"]
        if len(sub_p) > 0:
            picks.append(sub_p.iloc[0])
    if picks:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
        for idx in range(4):
            ax = axes[idx // 2, idx % 2]
            if idx < len(picks):
                r = picks[idx]
                _draw_panel_a(ax, str(r["location_id"]), f"{r['sub_type']}: {r['location_id']} ({r['country']}, p={r['mean_p']:.2f})")
            else:
                ax.axis("off")
        fig.suptitle(f"Stage 7 Case-Study Top Candidates Summary — {model_name}", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        sum_p = os.path.join(output_dir, "case_summary.png")
        plt.savefig(sum_p, dpi=150)
        plt.close(fig)
        saved_paths.append(sum_p)

    return saved_paths

"""
Model/eval_models.py
--------------------
Library for Stage 4: Model Selection, Hybrid Models, Ensembles, and Pre-Registered Decision Rule.

Why this library exists and key design choices:
1. Two-Phase Hyperparameter Search (Avoiding Selection Optimism):
   If you pick the winning hyperparameter config and evaluate its final score on the exact same
   cross-validation splits, you introduce selection bias ("winner's curse" — a config can look
   good merely by getting lucky on those splits). Therefore:
     - Phase 1 (Search) screens many random configurations cheaply (1 repeat x 5 folds).
     - Phase 2 (Confirm) re-evaluates only the top-K per family (plus defaults) on FRESH splits
       using a different random seed (`base_seed_confirm != base_seed_search`) and full repeats.
   All model comparisons and final decisions use Phase 2 results only.

2. Unscaled Handcrafted Features + Leak-Free Per-Fold Scaling:
   The 22 domain summary features (NDVI/VH mean, min, slope, largest monthly drop, delta stats)
   only make physical sense when computed on UNSCALED satellite sequences. Each fold therefore
   computes handcrafted features from the unscaled arrays, then fits TWO independent StandardScalers
   strictly on the fold's training partition: one for sequence channels, one for handcrafted features.
   No test-set statistics ever leak into scaling or feature extraction.

3. Hybrid Late-Fusion Architectures + Exposed Temporal Attention:
   Hybrid LSTM and Hybrid Transformer combine two branches:
     - Sequence branch: LSTM or Transformer encoder + TemporalAttention pooling -> context vector
     - Tabular branch: 22 standardized handcrafted features -> Dense(feature_units, relu) -> Dropout
   Concatenated -> Dense(16, relu) -> Sigmoid output.
   Every attention model (families 2-5) exposes per-month attention weights via `get_attention(model, X)`
   summing to 1.0 across months, enabling downstream interpretability and web visualization.

4. Leak-Free Ensembles (E1 Averaging & E2 Inner-CV Stacking):
   - E1 (Averaging) averages out-of-fold probabilities from fixed pre-declared sets of best models
     for the same (repeat, fold, location). Because each member was trained strictly on that fold's
     training set, averaging them is zero-leakage and needs no retraining.
   - E2 (Stacking) trains a logistic-regression meta-learner on logits of base predictions. To avoid
     overfitting on outer training data, the meta-learner is trained ONLY on inner out-of-fold
     predictions generated inside each outer training partition, then applied to outer test predictions.

5. Pre-Registered Decision Rule (`decide`):
   Written in code BEFORE inspecting results on the full dataset, preventing post-hoc storytelling.
   Combines ROC-AUC ranking, the one-standard-error parsimony rule, attention-interpretability
   constraints, and paired bootstrap CIs to classify the scientific outcome into Scenario A, B, or C.
"""

import hashlib
import json
import os
import sys
import time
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
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow import keras
from tensorflow.keras import layers

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")

from eval_protocol import (
    MODEL_REGISTRY,
    _fast_auc,
    _get_m03,
    _load_module,
    calculate_metrics,
    compute_breakdowns,
    compute_metrics_per_repeat,
    compute_summary_table,
    plot_auc_with_ci,
    rebuild_all_outputs,
    register_model,
    repeated_stratified_kfold,
    rescale_features,
)
from eval_ablation import compute_verdict


# -----------------------------------------------------------------------------
# 1. Model Family Definitions, Complexity Order & Pre-Registered Search Spaces
# -----------------------------------------------------------------------------
BASELINE_FAMILIES = ["Dummy (prior)"]
SKLEARN_FAMILIES = ["LR (Handcrafted)", "RF (Handcrafted)", "GBM (Handcrafted)"]
NEURAL_FAMILIES = [
    "Plain LSTM",
    "LSTM + Attention",
    "Transformer + Attention",
    "Hybrid LSTM",
    "Hybrid Transformer",
]
ALL_FAMILIES = BASELINE_FAMILIES + SKLEARN_FAMILIES + NEURAL_FAMILIES

# Complexity order (simple -> complex):
# Dummy < LR (Handcrafted) < RF/GBM (Handcrafted) < Plain LSTM < LSTM + Attention
# < Hybrid LSTM < Transformer + Attention < Hybrid Transformer
FAMILY_META: Dict[str, Dict[str, Any]] = {
    "Dummy (prior)": {
        "group": "baseline",
        "exposes_attention": False,
        "complexity_rank": 1,
        "is_neural": False,
        "is_hybrid": False,
    },
    "LR (Handcrafted)": {
        "group": "handcrafted",
        "exposes_attention": False,
        "complexity_rank": 2,
        "is_neural": False,
        "is_hybrid": False,
    },
    "RF (Handcrafted)": {
        "group": "handcrafted",
        "exposes_attention": False,
        "complexity_rank": 3,
        "is_neural": False,
        "is_hybrid": False,
    },
    "GBM (Handcrafted)": {
        "group": "handcrafted",
        "exposes_attention": False,
        "complexity_rank": 3,
        "is_neural": False,
        "is_hybrid": False,
    },
    "Plain LSTM": {
        "group": "deep",
        "exposes_attention": False,
        "complexity_rank": 4,
        "is_neural": True,
        "is_hybrid": False,
    },
    "LSTM + Attention": {
        "group": "deep",
        "exposes_attention": True,
        "complexity_rank": 5,
        "is_neural": True,
        "is_hybrid": False,
    },
    "Hybrid LSTM": {
        "group": "hybrid",
        "exposes_attention": True,
        "complexity_rank": 6,
        "is_neural": True,
        "is_hybrid": True,
    },
    "Transformer + Attention": {
        "group": "deep",
        "exposes_attention": True,
        "complexity_rank": 7,
        "is_neural": True,
        "is_hybrid": False,
    },
    "Hybrid Transformer": {
        "group": "hybrid",
        "exposes_attention": True,
        "complexity_rank": 8,
        "is_neural": True,
        "is_hybrid": True,
    },
}

DEFAULT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "Dummy (prior)": {},
    "LR (Handcrafted)": {
        "C": 1.0,
        "penalty": "l2",
        "l1_ratio": None,
        "class_weight": "balanced",
    },
    "RF (Handcrafted)": {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    "GBM (Handcrafted)": {
        "learning_rate": 0.1,
        "max_depth": None,
        "max_leaf_nodes": 31,
        "l2_regularization": 0.0,
        "min_samples_leaf": 20,
    },
    "Plain LSTM": {
        "units": 32,
        "n_lstm_layers": 1,
        "dropout": 0.3,
        "lr": 1e-3,
        "batch_size": 16,
        "l2": 0.0,
    },
    "LSTM + Attention": {
        "units": 32,
        "n_lstm_layers": 1,
        "dropout": 0.3,
        "lr": 1e-3,
        "batch_size": 16,
        "l2": 0.0,
        "attention_units": 32,
    },
    "Transformer + Attention": {
        "d_model": 32,
        "num_heads": 2,
        "num_layers": 1,
        "ffn_mult": 2,
        "dropout": 0.2,
        "lr": 1e-3,
        "batch_size": 32,
        "pos_encoding": "learned",
    },
    "Hybrid LSTM": {
        "units": 32,
        "n_lstm_layers": 1,
        "dropout": 0.3,
        "lr": 1e-3,
        "batch_size": 16,
        "l2": 0.0,
        "attention_units": 32,
        "feature_units": 32,
    },
    "Hybrid Transformer": {
        "d_model": 32,
        "num_heads": 2,
        "num_layers": 1,
        "ffn_mult": 2,
        "dropout": 0.2,
        "lr": 1e-3,
        "batch_size": 32,
        "pos_encoding": "learned",
        "feature_units": 32,
    },
}

# Single centralized search-space specification (easy to edit/inspect)
_LSTM_SPACE = {
    "units": {"type": "choice", "values": [16, 32, 64, 128]},
    "n_lstm_layers": {"type": "choice", "values": [1, 2]},
    "dropout": {"type": "choice", "values": [0.2, 0.3, 0.5]},
    "lr": {"type": "log_uniform", "low": 3e-4, "high": 3e-3},
    "batch_size": {"type": "choice", "values": [16, 32, 64]},
    "l2": {"type": "log_uniform", "low": 1e-6, "high": 1e-3},
}

_TRANSFORMER_SPACE = {
    "d_model": {"type": "choice", "values": [16, 32, 64]},
    "num_heads": {"type": "choice", "values": [2, 4]},
    "num_layers": {"type": "choice", "values": [1, 2, 3]},
    "ffn_mult": {"type": "choice", "values": [2, 4]},
    "dropout": {"type": "choice", "values": [0.1, 0.2, 0.3]},
    "lr": {"type": "log_uniform", "low": 3e-4, "high": 3e-3},
    "batch_size": {"type": "choice", "values": [16, 32, 64]},
    "pos_encoding": {"type": "choice", "values": ["learned", "sinusoidal"]},
}

SEARCH_SPACES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Dummy (prior)": {},
    "Plain LSTM": dict(_LSTM_SPACE),
    "LSTM + Attention": {
        **_LSTM_SPACE,
        "attention_units": {"type": "choice", "values": [16, 32]},
    },
    "Transformer + Attention": dict(_TRANSFORMER_SPACE),
    "Hybrid LSTM": {
        **_LSTM_SPACE,
        "attention_units": {"type": "choice", "values": [16, 32]},
        "feature_units": {"type": "choice", "values": [16, 32, 64]},
    },
    "Hybrid Transformer": {
        **_TRANSFORMER_SPACE,
        "feature_units": {"type": "choice", "values": [16, 32, 64]},
    },
    "RF (Handcrafted)": {
        "n_estimators": {"type": "choice", "values": [200, 500, 1000]},
        "max_depth": {"type": "choice", "values": [None, 4, 6, 8, 12]},
        "min_samples_leaf": {"type": "choice", "values": [1, 2, 4, 8]},
        "max_features": {"type": "choice", "values": ["sqrt", "log2", 0.5]},
        "class_weight": {"type": "choice", "values": [None, "balanced"]},
    },
    "LR (Handcrafted)": {
        "C": {"type": "log_uniform", "low": 1e-3, "high": 1e2},
        "penalty": {"type": "choice", "values": ["l1", "l2", "elasticnet"]},
        "l1_ratio": {"type": "choice", "values": [0.2, 0.5, 0.8]},
        "class_weight": {"type": "choice", "values": [None, "balanced"]},
    },
    "GBM (Handcrafted)": {
        "learning_rate": {"type": "log_uniform", "low": 0.01, "high": 0.3},
        "max_depth": {"type": "choice", "values": [None, 3, 5, 8]},
        "max_leaf_nodes": {"type": "choice", "values": [8, 16, 31]},
        "l2_regularization": {"type": "log_uniform", "low": 1e-6, "high": 1.0},
        "min_samples_leaf": {"type": "choice", "values": [5, 10, 20, 40]},
    },
}

# Pre-declared equal-weight averaging ensemble sets (E1)
ENSEMBLE_SETS: Dict[str, Dict[str, Any]] = {
    "Ensemble: All Best (Mean)": {
        "description": "Equal-weight probability mean across all best-per-family models",
        "kind": "all_best",
        "method": "mean",
    },
    "Ensemble: All Best (Rank Avg)": {
        "description": "Percentile rank average across all best-per-family models",
        "kind": "all_best",
        "method": "rank_avg",
    },
    "Ensemble: All Deep (Mean)": {
        "description": "Equal-weight mean across best sequence-only deep models",
        "kind": "all_deep",
        "method": "mean",
    },
    "Ensemble: All Handcrafted (Mean)": {
        "description": "Equal-weight mean across best handcrafted tabular models",
        "kind": "all_handcrafted",
        "method": "mean",
    },
    "Ensemble: Deep Attn + Handcrafted": {
        "description": "Heterogeneous mean of best deep attention model + best handcrafted model",
        "kind": "best_deep_attn_plus_hc",
        "method": "mean",
    },
    "Ensemble: Hybrid + Handcrafted": {
        "description": "Heterogeneous mean of best hybrid model + best handcrafted model",
        "kind": "best_hybrid_plus_hc",
        "method": "mean",
    },
}


# -----------------------------------------------------------------------------
# 2. TemporalAttention & Positional Encoding Layers
# -----------------------------------------------------------------------------
_m04 = None


def _get_m04():
    global _m04
    if _m04 is None:
        _m04 = _load_module("m04_tune", os.path.join(SCRIPT_DIR, "04_tune_attention_model.py"))
    return _m04


class SinusoidalPositionalEncoding(layers.Layer):
    """Fixed Vaswani-style sinusoidal positional encoding added to sequence embeddings."""

    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)

        positions = np.arange(self.seq_len)[:, np.newaxis]
        div_terms = np.exp(
            np.arange(0, self.d_model, 2) * (-np.log(10000.0) / max(1, self.d_model))
        )
        pe = np.zeros((self.seq_len, self.d_model), dtype="float32")
        pe[:, 0::2] = np.sin(positions * div_terms)
        if self.d_model > 1:
            cos_terms = div_terms[: self.d_model // 2]
            pe[:, 1::2] = np.cos(positions * cos_terms)
        self.pe = tf.constant(pe[np.newaxis, :, :], dtype="float32")

    def call(self, x):
        return x + self.pe[:, : tf.shape(x)[1], :]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg


class LearnedPositionalEncoding(layers.Layer):
    """Learned positional embedding layer safe across dynamic batch sizes in Keras 3."""

    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.pos_emb = layers.Embedding(input_dim=self.seq_len, output_dim=self.d_model)

    def call(self, x):
        t = tf.shape(x)[1]
        positions = tf.range(t)
        return x + self.pos_emb(positions)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg


# -----------------------------------------------------------------------------
# 3. Channel-Order-Independent Unscaled Handcrafted Feature Extractor
# -----------------------------------------------------------------------------
def _resolve_core_4_indices(feature_names: Optional[Sequence[str]]) -> List[int]:
    """
    Finds channel indices for [ndvi, vh_backscatter, delta_ndvi, delta_vh_backscatter]
    by name, ensuring handcrafted feature extraction never depends on channel order.
    """
    if feature_names is None:
        return [0, 1, 2, 3]

    fnames = [str(f).lower() for f in feature_names]

    def _find(pred: Callable[[str], bool], fallback: int) -> int:
        for idx, name in enumerate(fnames):
            if pred(name):
                return idx
        return fallback

    i_ndvi = _find(lambda s: s == "ndvi" or ("ndvi" in s and not s.startswith("delta_") and not s.startswith("roll")), 0)
    i_vh = _find(lambda s: s in ("vh_backscatter", "vh") or ("vh" in s and not s.startswith("delta_") and not s.startswith("roll")), 1)
    i_d_ndvi = _find(lambda s: s == "delta_ndvi" or (s.startswith("delta_") and "ndvi" in s), 2)
    i_d_vh = _find(lambda s: s in ("delta_vh_backscatter", "delta_vh") or (s.startswith("delta_") and "vh" in s), 3)
    return [i_ndvi, i_vh, i_d_ndvi, i_d_vh]


def extract_handcrafted_safe(
    X_seq_unscaled: np.ndarray,
    feature_names: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts the 22 handcrafted summary features from UNSCALED sequences regardless of
    channel ordering or timestep count T. Uses Model/03 directly when T == 12.
    """
    indices = _resolve_core_4_indices(feature_names)
    X_reordered = X_seq_unscaled[:, :, indices]
    m03 = _get_m03()

    if X_reordered.shape[1] == 12:
        return m03.extract_handcrafted_features(X_reordered)

    # Dynamic-T fallback matching Model/03 exact formulas for any T != 12
    n, t_len, _ = X_reordered.shape
    t = np.arange(t_len)
    half = max(1, t_len // 2)
    feat_names = [
        "ndvi_mean", "ndvi_std", "ndvi_min", "ndvi_max", "ndvi_range",
        "ndvi_month_of_min", "ndvi_half_diff", "ndvi_slope", "ndvi_largest_drop",
        "vh_mean", "vh_std", "vh_min", "vh_max", "vh_range",
        "vh_month_of_min", "vh_half_diff", "vh_slope", "vh_largest_drop",
        "delta_ndvi_std", "delta_ndvi_min", "delta_vh_std", "delta_vh_min",
    ]
    feats = []
    for i in range(n):
        ndvi = X_reordered[i, :, 0]
        vh = X_reordered[i, :, 1]
        d_ndvi = X_reordered[i, :, 2]
        d_vh = X_reordered[i, :, 3]
        feats.append([
            float(ndvi.mean()), float(ndvi.std()), float(ndvi.min()), float(ndvi.max()),
            float(ndvi.max() - ndvi.min()), float(np.argmin(ndvi) + 1),
            float(ndvi[:half].mean() - ndvi[half:].mean()),
            float(np.polyfit(t, ndvi, 1)[0]) if t_len > 1 else 0.0,
            float(np.max(ndvi[:-1] - ndvi[1:])) if t_len > 1 else 0.0,
            float(vh.mean()), float(vh.std()), float(vh.min()), float(vh.max()),
            float(vh.max() - vh.min()), float(np.argmin(vh) + 1),
            float(vh[:half].mean() - vh[half:].mean()),
            float(np.polyfit(t, vh, 1)[0]) if t_len > 1 else 0.0,
            float(np.max(vh[:-1] - vh[1:])) if t_len > 1 else 0.0,
            float(d_ndvi[1:].std()) if t_len > 1 else 0.0,
            float(d_ndvi[1:].min()) if t_len > 1 else 0.0,
            float(d_vh[1:].std()) if t_len > 1 else 0.0,
            float(d_vh[1:].min()) if t_len > 1 else 0.0,
        ])
    return np.array(feats, dtype="float32"), feat_names


# -----------------------------------------------------------------------------
# 4. Model Builders & `get_attention(model, X)`
# -----------------------------------------------------------------------------
def _compile_binary_model(model: keras.Model, lr: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(lr)),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def _build_lstm_encoder(
    inputs: keras.layers.Layer,
    units: int = 32,
    n_lstm_layers: int = 1,
    dropout: float = 0.3,
    l2: float = 0.0,
    return_sequences: bool = True,
):
    reg = keras.regularizers.l2(float(l2)) if l2 and float(l2) > 0 else None
    x = inputs
    for layer_idx in range(int(n_lstm_layers)):
        is_last = layer_idx == int(n_lstm_layers) - 1
        ret_seq = True if (not is_last or return_sequences) else False
        x = layers.LSTM(
            int(units),
            return_sequences=ret_seq,
            kernel_regularizer=reg,
            name=f"lstm_{layer_idx}",
        )(x)
        if not is_last:
            x = layers.Dropout(float(dropout), name=f"lstm_drop_{layer_idx}")(x)
    return x


def _build_transformer_encoder(
    inputs: keras.layers.Layer,
    t: int,
    d_model: int = 32,
    num_heads: int = 2,
    num_layers: int = 1,
    ffn_mult: int = 2,
    dropout: float = 0.2,
    pos_encoding: str = "learned",
):
    d_model = int(d_model)
    num_heads = int(num_heads)
    key_dim = max(1, d_model // num_heads)

    x = layers.Dense(d_model, name="projection")(inputs)
    if pos_encoding == "sinusoidal":
        x = SinusoidalPositionalEncoding(seq_len=t, d_model=d_model, name="pos_encoding")(x)
    else:
        x = LearnedPositionalEncoding(seq_len=t, d_model=d_model, name="pos_encoding")(x)

    for i in range(int(num_layers)):
        attn = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=key_dim, name=f"mha_{i}"
        )(x, x)
        x = layers.LayerNormalization(epsilon=1e-6, name=f"ln1_{i}")(
            x + layers.Dropout(float(dropout), name=f"mha_drop_{i}")(attn)
        )
        ffn = layers.Dense(d_model * int(ffn_mult), activation="relu", name=f"ffn1_{i}")(x)
        ffn = layers.Dropout(float(dropout), name=f"ffn_drop_{i}")(ffn)
        ffn = layers.Dense(d_model, name=f"ffn2_{i}")(ffn)
        x = layers.LayerNormalization(epsilon=1e-6, name=f"ln2_{i}")(x + ffn)
    return x


def build_plain_lstm(
    t: int,
    f: int,
    units: int = 32,
    n_lstm_layers: int = 1,
    dropout: float = 0.3,
    lr: float = 1e-3,
    l2: float = 0.0,
    **kwargs,
) -> keras.Model:
    inputs = keras.Input(shape=(t, f), name="seq_inputs")
    x = _build_lstm_encoder(
        inputs, units=units, n_lstm_layers=n_lstm_layers,
        dropout=dropout, l2=l2, return_sequences=False,
    )
    reg = keras.regularizers.l2(float(l2)) if l2 and float(l2) > 0 else None
    x = layers.Dropout(float(dropout))(x)
    x = layers.Dense(16, activation="relu", kernel_regularizer=reg)(x)
    out = layers.Dense(1, activation="sigmoid", name="verdict")(x)
    return _compile_binary_model(keras.Model(inputs, out, name="plain_lstm"), lr)


def build_lstm_attention(
    t: int,
    f: int,
    units: int = 32,
    n_lstm_layers: int = 1,
    dropout: float = 0.3,
    lr: float = 1e-3,
    l2: float = 0.0,
    attention_units: int = 32,
    **kwargs,
) -> keras.Model:
    TemporalAttention = _get_m04().TemporalAttention
    inputs = keras.Input(shape=(t, f), name="seq_inputs")
    encoded = _build_lstm_encoder(
        inputs, units=units, n_lstm_layers=n_lstm_layers,
        dropout=dropout, l2=l2, return_sequences=True,
    )
    context, _ = TemporalAttention(int(attention_units), name="temporal_attention")(encoded)
    reg = keras.regularizers.l2(float(l2)) if l2 and float(l2) > 0 else None
    x = layers.Dropout(float(dropout))(context)
    x = layers.Dense(16, activation="relu", kernel_regularizer=reg)(x)
    out = layers.Dense(1, activation="sigmoid", name="verdict")(x)
    return _compile_binary_model(keras.Model(inputs, out, name="lstm_attention"), lr)


def build_transformer_attention(
    t: int,
    f: int,
    d_model: int = 32,
    num_heads: int = 2,
    num_layers: int = 1,
    ffn_mult: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    pos_encoding: str = "learned",
    **kwargs,
) -> keras.Model:
    TemporalAttention = _get_m04().TemporalAttention
    inputs = keras.Input(shape=(t, f), name="seq_inputs")
    x = _build_transformer_encoder(
        inputs, t=t, d_model=d_model, num_heads=num_heads,
        num_layers=num_layers, ffn_mult=ffn_mult, dropout=dropout,
        pos_encoding=pos_encoding,
    )
    context, _ = TemporalAttention(int(d_model), name="temporal_attention")(x)
    h = layers.Dropout(float(dropout))(context)
    h = layers.Dense(16, activation="relu")(h)
    out = layers.Dense(1, activation="sigmoid", name="verdict")(h)
    return _compile_binary_model(keras.Model(inputs, out, name="transformer_attention"), lr)


def build_hybrid_lstm(
    t: int,
    f: int,
    n_hc: int = 22,
    units: int = 32,
    n_lstm_layers: int = 1,
    dropout: float = 0.3,
    lr: float = 1e-3,
    l2: float = 0.0,
    attention_units: int = 32,
    feature_units: int = 32,
    **kwargs,
) -> keras.Model:
    """Two-branch late-fusion Hybrid LSTM: sequence attention context + handcrafted branch."""
    TemporalAttention = _get_m04().TemporalAttention
    seq_in = keras.Input(shape=(t, f), name="seq_inputs")
    feat_in = keras.Input(shape=(n_hc,), name="feat_inputs")

    encoded = _build_lstm_encoder(
        seq_in, units=units, n_lstm_layers=n_lstm_layers,
        dropout=dropout, l2=l2, return_sequences=True,
    )
    context, _ = TemporalAttention(int(attention_units), name="temporal_attention")(encoded)
    seq_vec = layers.Dropout(float(dropout), name="seq_dropout")(context)

    reg = keras.regularizers.l2(float(l2)) if l2 and float(l2) > 0 else None
    feat_vec = layers.Dense(int(feature_units), activation="relu", kernel_regularizer=reg, name="feat_dense")(feat_in)
    feat_vec = layers.Dropout(float(dropout), name="feat_dropout")(feat_vec)

    merged = layers.Concatenate(name="late_fusion")([seq_vec, feat_vec])
    h = layers.Dense(16, activation="relu", kernel_regularizer=reg, name="fusion_hidden")(merged)
    out = layers.Dense(1, activation="sigmoid", name="verdict")(h)
    return _compile_binary_model(keras.Model([seq_in, feat_in], out, name="hybrid_lstm"), lr)


def build_hybrid_transformer(
    t: int,
    f: int,
    n_hc: int = 22,
    d_model: int = 32,
    num_heads: int = 2,
    num_layers: int = 1,
    ffn_mult: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    pos_encoding: str = "learned",
    feature_units: int = 32,
    **kwargs,
) -> keras.Model:
    """Two-branch late-fusion Hybrid Transformer: transformer attention + handcrafted branch."""
    TemporalAttention = _get_m04().TemporalAttention
    seq_in = keras.Input(shape=(t, f), name="seq_inputs")
    feat_in = keras.Input(shape=(n_hc,), name="feat_inputs")

    x = _build_transformer_encoder(
        seq_in, t=t, d_model=d_model, num_heads=num_heads,
        num_layers=num_layers, ffn_mult=ffn_mult, dropout=dropout,
        pos_encoding=pos_encoding,
    )
    context, _ = TemporalAttention(int(d_model), name="temporal_attention")(x)
    seq_vec = layers.Dropout(float(dropout), name="seq_dropout")(context)

    feat_vec = layers.Dense(int(feature_units), activation="relu", name="feat_dense")(feat_in)
    feat_vec = layers.Dropout(float(dropout), name="feat_dropout")(feat_vec)

    merged = layers.Concatenate(name="late_fusion")([seq_vec, feat_vec])
    h = layers.Dense(16, activation="relu", name="fusion_hidden")(merged)
    out = layers.Dense(1, activation="sigmoid", name="verdict")(h)
    return _compile_binary_model(keras.Model([seq_in, feat_in], out, name="hybrid_transformer"), lr)


def get_attention(
    model: keras.Model,
    X: Union[np.ndarray, List[np.ndarray], Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts predicted probabilities (n, 1) and per-timestep temporal attention weights (n, T)
    from any trained attention-based model (families 2-5). Each row of weights sums to 1.0.
    """
    try:
        attn_layer = model.get_layer("temporal_attention")
    except ValueError as e:
        raise ValueError("Model does not expose a 'temporal_attention' layer.") from e

    if not hasattr(model, "_attn_extractor") or model._attn_extractor is None:
        _, attn_weights_tensor = attn_layer.output
        model._attn_extractor = keras.Model(
            inputs=model.inputs,
            outputs=[model.output, attn_weights_tensor],
        )

    probs, weights = model._attn_extractor.predict(X, verbose=0)
    probs = np.asarray(probs, dtype="float32").reshape(-1, 1)
    weights = np.asarray(weights, dtype="float32")
    if weights.ndim == 1:
        weights = weights[np.newaxis, :]
    return probs, weights


def build_neural_model_from_config(
    family: str,
    config: Dict[str, Any],
    t: int,
    f: int,
    n_hc: int = 22,
) -> keras.Model:
    """Dispatches a family name and hyperparameter dict to the corresponding Keras builder."""
    if family == "Plain LSTM":
        return build_plain_lstm(t=t, f=f, **config)
    elif family == "LSTM + Attention":
        return build_lstm_attention(t=t, f=f, **config)
    elif family == "Transformer + Attention":
        return build_transformer_attention(t=t, f=f, **config)
    elif family == "Hybrid LSTM":
        return build_hybrid_lstm(t=t, f=f, n_hc=n_hc, **config)
    elif family == "Hybrid Transformer":
        return build_hybrid_transformer(t=t, f=f, n_hc=n_hc, **config)
    else:
        raise ValueError(f"Unknown neural family: {family}")


# -----------------------------------------------------------------------------
# 5. Config Hashing, Validation/Repair & Deterministic Random Sampler
# -----------------------------------------------------------------------------
def _canonical_json_scalar(val: Any) -> Any:
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(f"{float(val):.8g}")
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def normalize_config(family: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes scalar types and deterministically repairs invalid combinations."""
    out = {k: _canonical_json_scalar(v) for k, v in cfg.items()}

    # Rule 1: Transformer num_heads must divide d_model
    if "d_model" in out and "num_heads" in out:
        d_model = int(out["d_model"])
        num_heads = int(out["num_heads"])
        if d_model % num_heads != 0:
            # Repair deterministically: pick largest divisor <= num_heads, or smallest > 1 divisor, else 1
            divisors = [h for h in range(1, d_model + 1) if d_model % h == 0]
            smaller = [h for h in divisors if h <= num_heads]
            out["num_heads"] = smaller[-1] if smaller else 1

    # Rule 2: LR l1_ratio is only applicable when penalty == 'elasticnet'
    if family == "LR (Handcrafted)":
        if out.get("penalty") != "elasticnet":
            out["l1_ratio"] = None
        elif out.get("l1_ratio") is None:
            out["l1_ratio"] = 0.5

    return out


def compute_config_hash(family: str, cfg: Dict[str, Any]) -> str:
    """Returns a stable 12-char SHA-256 hash identifying (family, normalized config)."""
    clean = normalize_config(family, cfg)
    payload = json.dumps({"family": family, "params": clean}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _draw_param(spec: Dict[str, Any], rng: np.random.Generator) -> Any:
    ptype = spec["type"]
    if ptype == "choice":
        vals = spec["values"]
        idx = int(rng.integers(0, len(vals)))
        return vals[idx]
    elif ptype == "log_uniform":
        low = float(spec["low"])
        high = float(spec["high"])
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))
    elif ptype == "uniform":
        return float(rng.uniform(float(spec["low"]), float(spec["high"])))
    else:
        raise ValueError(f"Unsupported parameter spec type: {ptype}")


def sample_configs(
    family: str,
    n_configs: int,
    seed: int,
    search_spaces: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Deterministically samples configs for `family`.
    Guarantees:
      - The family's default config is ALWAYS included first (`is_default=True`).
      - Identical (family, seed) yields identical configs.
      - Invalid hyperparameter combinations are deterministically repaired/skipped.
      - Duplicate configs (same config_hash) are deduplicated where the search space allows.
    """
    spaces = search_spaces if search_spaces is not None else SEARCH_SPACES
    if family not in spaces:
        raise ValueError(f"Unknown model family '{family}'. Available: {list(spaces.keys())}")

    space = spaces[family]
    default_params = normalize_config(family, DEFAULT_CONFIGS.get(family, {}))
    default_hash = compute_config_hash(family, default_params)

    results: List[Dict[str, Any]] = [{
        "family": family,
        "config_hash": default_hash,
        "is_default": True,
        "params": default_params,
    }]
    seen_hashes = {default_hash}

    if not space or n_configs <= 1:
        return results

    # Seed derived per (seed, family) so sampling one family never perturbs another
    fam_seed_bytes = hashlib.sha256(f"{seed}::{family}".encode("utf-8")).digest()
    fam_seed = int.from_bytes(fam_seed_bytes[:8], "little")
    rng = np.random.default_rng(fam_seed)

    max_attempts = max(n_configs * 10, 50)
    attempts = 0
    while len(results) < n_configs and attempts < max_attempts:
        attempts += 1
        raw_cfg = {k: _draw_param(spec, rng) for k, spec in space.items()}
        clean_cfg = normalize_config(family, raw_cfg)
        chash = compute_config_hash(family, clean_cfg)
        if chash in seen_hashes:
            continue
        seen_hashes.add(chash)
        results.append({
            "family": family,
            "config_hash": chash,
            "is_default": False,
            "params": clean_cfg,
        })

    return results


# -----------------------------------------------------------------------------
# 6. Unified Fold Fit & Predict Helper (Leak-Free Training, Exact Recipe)
# -----------------------------------------------------------------------------
def _stratified_val_tail_order(y_tr: np.ndarray, seed: int, val_frac: float = 0.15) -> np.ndarray:
    """
    Places a stratified 15% validation slice at the tail of the training arrays so Keras
    `validation_split=0.15` sees balanced classes even when `features_sequences.npz` is class-sorted.
    Strictly touches training indices only (zero test leakage).
    """
    n = len(y_tr)
    indices = np.arange(n)
    rng = np.random.default_rng(seed)

    unique_y, counts = np.unique(y_tr, return_counts=True)
    if len(unique_y) >= 2 and counts.min() >= 2 and int(round(n * val_frac)) >= 2:
        try:
            tr_sub, val_sub = train_test_split(
                indices, test_size=val_frac, stratify=y_tr, random_state=int(seed % (2**31 - 1))
            )
            tr_sub = rng.permutation(tr_sub)
            val_sub = rng.permutation(val_sub)
            return np.concatenate([tr_sub, val_sub])
        except ValueError:
            pass

    return rng.permutation(indices)


def fit_and_predict_config(
    family: str,
    config: Dict[str, Any],
    X_seq_tr_unscaled: np.ndarray,
    y_tr: np.ndarray,
    X_seq_te_unscaled: np.ndarray,
    seed: int,
    feature_names: Optional[Sequence[str]] = None,
    X_seq_tr_scaled: Optional[np.ndarray] = None,
    X_seq_te_scaled: Optional[np.ndarray] = None,
    X_hc_tr_raw: Optional[np.ndarray] = None,
    X_hc_te_raw: Optional[np.ndarray] = None,
    quick: bool = False,
    epochs_override: Optional[int] = None,
    return_metadata: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Fits a candidate configuration of `family` strictly on training data and predicts probabilities on test.
    Handles leak-free scaling for BOTH sequence and handcrafted branches.
    """
    t0 = time.time()
    meta = FAMILY_META[family]
    clean_cfg = normalize_config(family, config)
    n_params = 0

    if family == "Dummy (prior)":
        prior = float(np.mean(y_tr)) if len(y_tr) > 0 else 0.5
        probs = np.full(len(X_seq_te_unscaled), prior, dtype="float32")
        info = {"fit_time_sec": time.time() - t0, "n_params": 0}
        return (probs, info) if return_metadata else probs

    # Prepare scaled sequence inputs if needed
    if meta["is_neural"]:
        if X_seq_tr_scaled is None or X_seq_te_scaled is None:
            X_seq_tr_sc, X_seq_te_sc, _ = rescale_features(X_seq_tr_unscaled, X_seq_te_unscaled)
        else:
            X_seq_tr_sc, X_seq_te_sc = X_seq_tr_scaled, X_seq_te_scaled

    # Prepare scaled handcrafted inputs if needed (from UNSCALED sequences)
    if (not meta["is_neural"]) or meta["is_hybrid"]:
        if X_hc_tr_raw is None or X_hc_te_raw is None:
            hc_tr_u, _ = extract_handcrafted_safe(X_seq_tr_unscaled, feature_names=feature_names)
            hc_te_u, _ = extract_handcrafted_safe(X_seq_te_unscaled, feature_names=feature_names)
        else:
            hc_tr_u, hc_te_u = X_hc_tr_raw, X_hc_te_raw

        hc_scaler = StandardScaler().fit(hc_tr_u)
        hc_tr_sc = hc_scaler.transform(hc_tr_u).astype("float32")
        hc_te_sc = hc_scaler.transform(hc_te_u).astype("float32")

    # Fit & Predict
    if not meta["is_neural"]:
        if family == "LR (Handcrafted)":
            clf_kwargs = {
                "C": float(clean_cfg.get("C", 1.0)),
                "penalty": clean_cfg.get("penalty", "l2"),
                "solver": "saga",
                "class_weight": clean_cfg.get("class_weight", "balanced"),
                "max_iter": 5000,
                "random_state": seed,
            }
            if clf_kwargs["penalty"] == "elasticnet":
                clf_kwargs["l1_ratio"] = float(clean_cfg.get("l1_ratio", 0.5))
            clf = LogisticRegression(**clf_kwargs)
            clf.fit(hc_tr_sc, y_tr)
            probs = clf.predict_proba(hc_te_sc)[:, 1] if len(clf.classes_) > 1 else np.full(len(hc_te_sc), float(y_tr.mean()))

        elif family == "RF (Handcrafted)":
            n_est = int(clean_cfg.get("n_estimators", 300))
            if quick:
                n_est = min(n_est, 50)
            clf = RandomForestClassifier(
                n_estimators=n_est,
                max_depth=clean_cfg.get("max_depth", None),
                min_samples_leaf=int(clean_cfg.get("min_samples_leaf", 1)),
                max_features=clean_cfg.get("max_features", "sqrt"),
                class_weight=clean_cfg.get("class_weight", "balanced"),
                random_state=seed,
                n_jobs=-1,
            )
            clf.fit(hc_tr_sc, y_tr)
            probs = clf.predict_proba(hc_te_sc)[:, 1] if len(clf.classes_) > 1 else np.full(len(hc_te_sc), float(y_tr.mean()))

        elif family == "GBM (Handcrafted)":
            clf = HistGradientBoostingClassifier(
                learning_rate=float(clean_cfg.get("learning_rate", 0.1)),
                max_depth=clean_cfg.get("max_depth", None),
                max_leaf_nodes=int(clean_cfg.get("max_leaf_nodes", 31)),
                l2_regularization=float(clean_cfg.get("l2_regularization", 0.0)),
                min_samples_leaf=int(clean_cfg.get("min_samples_leaf", 20)),
                max_iter=30 if quick else 100,
                random_state=seed,
            )
            clf.fit(hc_tr_sc, y_tr)
            probs = clf.predict_proba(hc_te_sc)[:, 1] if len(clf.classes_) > 1 else np.full(len(hc_te_sc), float(y_tr.mean()))

        else:
            raise ValueError(f"Unsupported tabular family: {family}")

        probs = np.asarray(probs, dtype="float32").ravel()
    else:
        keras.backend.clear_session()
        keras.utils.set_random_seed(int(seed))

        t_steps, n_feat = X_seq_tr_sc.shape[1], X_seq_tr_sc.shape[2]
        n_hc = hc_tr_sc.shape[1] if meta["is_hybrid"] else 22
        model = build_neural_model_from_config(family, clean_cfg, t=t_steps, f=n_feat, n_hc=n_hc)
        n_params = int(model.count_params())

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
        batch_size = int(clean_cfg.get("batch_size", 32))

        # Order training rows so validation_split=0.15 is stratified & balanced
        order = _stratified_val_tail_order(y_tr, seed=seed, val_frac=0.15)
        y_fit = y_tr[order].astype("float32")
        if meta["is_hybrid"]:
            x_fit = [X_seq_tr_sc[order], hc_tr_sc[order]]
            x_pred = [X_seq_te_sc, hc_te_sc]
        else:
            x_fit = X_seq_tr_sc[order]
            x_pred = X_seq_te_sc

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
        probs = model.predict(x_pred, verbose=0).ravel().astype("float32")

    info = {"fit_time_sec": time.time() - t0, "n_params": n_params}
    return (probs, info) if return_metadata else probs


# -----------------------------------------------------------------------------
# 7. Tuned Model Registration (for Downstream Stages)
# -----------------------------------------------------------------------------
def register_tuned_models(
    registry: Dict[str, Callable],
    best_configs_path: str,
) -> List[str]:
    """
    Loads `best_configs.json` from Stage 4 and registers `<Family> (tuned)` callables
    into the Stage 1 MODEL_REGISTRY so downstream stages can run them with `--models`.
    """
    if not os.path.exists(best_configs_path):
        raise FileNotFoundError(f"best_configs.json not found at {best_configs_path}")

    with open(best_configs_path, "r") as f:
        best_map = json.load(f)

    registered = []
    for family, entry in best_map.items():
        params = entry.get("hyperparameters", {})
        tuned_name = f"{family} (tuned)"

        def _make_runner(fam=family, cfg=params):
            def _runner(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
                X_tr_u = kwargs.get("X_tr_unscaled", X_tr)
                X_te_u = kwargs.get("X_te_unscaled", X_te)
                return fit_and_predict_config(
                    family=fam,
                    config=cfg,
                    X_seq_tr_unscaled=X_tr_u,
                    y_tr=y_tr,
                    X_seq_te_unscaled=X_te_u,
                    seed=seed,
                    feature_names=kwargs.get("feature_names"),
                    X_seq_tr_scaled=X_tr if "X_tr_unscaled" in kwargs else None,
                    X_seq_te_scaled=X_te if "X_te_unscaled" in kwargs else None,
                    X_hc_tr_raw=kwargs.get("X_hc_tr"),
                    X_hc_te_raw=kwargs.get("X_hc_te"),
                    quick=kwargs.get("quick", False),
                )
            return _runner

        registry[tuned_name] = _make_runner()
        registered.append(tuned_name)

    return registered


# Register default configurations of Stage 4's new families into Stage 1 MODEL_REGISTRY
def _register_stage4_defaults():
    for fam in ["LSTM + Attention", "Hybrid LSTM", "Transformer + Attention", "Hybrid Transformer", "GBM (Handcrafted)"]:
        if fam not in MODEL_REGISTRY:
            default_cfg = DEFAULT_CONFIGS[fam]

            def _make_default_runner(f_name=fam, cfg=default_cfg):
                def _runner(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
                    X_tr_u = kwargs.get("X_tr_unscaled", X_tr)
                    X_te_u = kwargs.get("X_te_unscaled", X_te)
                    return fit_and_predict_config(
                        family=f_name,
                        config=cfg,
                        X_seq_tr_unscaled=X_tr_u,
                        y_tr=y_tr,
                        X_seq_te_unscaled=X_te_u,
                        seed=seed,
                        feature_names=kwargs.get("feature_names"),
                        X_seq_tr_scaled=X_tr if "X_tr_unscaled" in kwargs else None,
                        X_seq_te_scaled=X_te if "X_te_unscaled" in kwargs else None,
                        X_hc_tr_raw=kwargs.get("X_hc_tr"),
                        X_hc_te_raw=kwargs.get("X_hc_te"),
                        quick=kwargs.get("quick", False),
                    )
                return _runner

            register_model(fam)(_make_default_runner())


_register_stage4_defaults()


# -----------------------------------------------------------------------------
# 8. Phase 1 Aggregation & Plotting
# -----------------------------------------------------------------------------
def aggregate_phase1_results(folds_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates fold-level Phase 1 search records into one row per (family, config_hash)
    with per-fold AUCs, mean metrics, mean fit time, n_params, and hyperparameters as columns.
    """
    if len(folds_df) == 0:
        return pd.DataFrame()

    summary_rows = []
    all_param_keys = set()
    parsed_params = {}
    for _, row in folds_df[["family", "config_hash", "hyperparameters_json"]].drop_duplicates().iterrows():
        pdict = json.loads(row["hyperparameters_json"])
        parsed_params[(row["family"], row["config_hash"])] = pdict
        all_param_keys.update(pdict.keys())
    sorted_param_keys = sorted(all_param_keys)

    for (family, chash), grp in folds_df.groupby(["family", "config_hash"]):
        grp = grp.sort_values("fold")
        pdict = parsed_params.get((family, chash), {})

        row_dict: Dict[str, Any] = {
            "family": family,
            "config_hash": chash,
            "is_default": bool(grp["is_default"].iloc[0]),
            "n_folds_completed": len(grp),
            "roc_auc_mean": float(grp["roc_auc"].mean()),
            "roc_auc_std": float(grp["roc_auc"].std()) if len(grp) > 1 else 0.0,
            "pr_auc_mean": float(grp["pr_auc"].mean()),
            "f1_mean": float(grp["f1"].mean()),
            "mean_fit_time_sec": float(grp["fit_time_sec"].mean()),
            "total_fit_time_sec": float(grp["fit_time_sec"].sum()),
            "n_params": int(grp["n_params"].iloc[0]),
        }

        for _, frow in grp.iterrows():
            f_idx = int(frow["fold"])
            row_dict[f"fold_{f_idx}_roc_auc"] = float(frow["roc_auc"])
            row_dict[f"fold_{f_idx}_pr_auc"] = float(frow["pr_auc"])
            row_dict[f"fold_{f_idx}_f1"] = float(frow["f1"])

        for pk in sorted_param_keys:
            row_dict[f"param_{pk}"] = pdict.get(pk, np.nan)

        row_dict["hyperparameters_json"] = grp["hyperparameters_json"].iloc[0]
        summary_rows.append(row_dict)

    out_df = pd.DataFrame(summary_rows)
    return out_df.sort_values(by=["family", "roc_auc_mean"], ascending=[True, False]).reset_index(drop=True)


def plot_phase1_overview(phase1_df: pd.DataFrame, output_path: str):
    """Plots Phase 1 ROC-AUC boxplots per family with reference markers for default configs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(phase1_df) == 0:
        return

    order = (
        phase1_df.groupby("family")["roc_auc_mean"]
        .median()
        .sort_values(ascending=True)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(10, max(5, len(order) * 0.65)))
    box_data = [phase1_df[phase1_df["family"] == fam]["roc_auc_mean"].dropna().values for fam in order]

    bp = ax.boxplot(
        box_data,
        vert=False,
        labels=order,
        patch_artist=True,
        medianprops={"color": "#111111", "linewidth": 2},
    )

    group_colors = {
        "baseline": "#999999",
        "handcrafted": "#2ca02c",
        "deep": "#1f77b4",
        "hybrid": "#9467bd",
    }
    for patch, fam in zip(bp["boxes"], order):
        grp = FAMILY_META.get(fam, {}).get("group", "deep")
        patch.set_facecolor(group_colors.get(grp, "#1f77b4"))
        patch.set_alpha(0.55)

    # Mark default config for each family
    for idx, fam in enumerate(order, 1):
        def_rows = phase1_df[(phase1_df["family"] == fam) & (phase1_df["is_default"] == True)]
        if len(def_rows) > 0:
            def_auc = float(def_rows["roc_auc_mean"].iloc[0])
            ax.scatter(
                [def_auc], [idx],
                marker="D", color="#d62728", s=70, zorder=5,
                label="Default Config" if idx == 1 else "",
            )

    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.6)
    ax.set_xlabel("Phase 1 Mean ROC-AUC (5-Fold Screening)", fontsize=11, fontweight="bold")
    ax.set_title("Stage 4 Phase 1: Hyperparameter Search Overview by Family", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 9. Ensembles (E1 Averaging & E2 Inner-CV Stacking)
# -----------------------------------------------------------------------------
def _resolve_ensemble_members(best_configs: Dict[str, Dict[str, Any]]) -> Dict[str, Tuple[List[str], str]]:
    """
    Resolves concrete Phase 2 model labels for each pre-declared ensemble set in ENSEMBLE_SETS.
    Returns mapping: ensemble_name -> (member_model_labels, method ['mean'|'rank_avg'])
    """
    non_dummy = [f for f in best_configs if f != "Dummy (prior)"]
    deep_fams = [f for f in non_dummy if FAMILY_META[f]["group"] == "deep"]
    hc_fams = [f for f in non_dummy if FAMILY_META[f]["group"] == "handcrafted"]
    hybrid_fams = [f for f in non_dummy if FAMILY_META[f]["group"] == "hybrid"]
    deep_attn_fams = [f for f in deep_fams if FAMILY_META[f]["exposes_attention"]]

    def _best_in(fam_list: List[str]) -> Optional[str]:
        if not fam_list:
            return None
        best_f = max(fam_list, key=lambda f: best_configs[f].get("phase2_roc_auc_mean", -1.0))
        return best_configs[best_f]["model_label"]

    resolved: Dict[str, Tuple[List[str], str]] = {}
    for ens_name, spec in ENSEMBLE_SETS.items():
        kind = spec["kind"]
        method = spec["method"]
        if kind == "all_best":
            members = [best_configs[f]["model_label"] for f in non_dummy]
        elif kind == "all_deep":
            members = [best_configs[f]["model_label"] for f in deep_fams]
        elif kind == "all_handcrafted":
            members = [best_configs[f]["model_label"] for f in hc_fams]
        elif kind == "best_deep_attn_plus_hc":
            m1, m2 = _best_in(deep_attn_fams), _best_in(hc_fams)
            members = [m for m in (m1, m2) if m is not None]
        elif kind == "best_hybrid_plus_hc":
            m1, m2 = _best_in(hybrid_fams), _best_in(hc_fams)
            members = [m for m in (m1, m2) if m is not None]
        else:
            members = []

        # Deduplicate while preserving order; require >= 2 distinct members
        dedup = list(dict.fromkeys(members))
        if len(dedup) >= 2:
            resolved[ens_name] = (dedup, method)

    return resolved


def compute_averaging_ensembles(
    phase2_oof_df: pd.DataFrame,
    best_configs: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    """
    Computes E1 equal-weight probability averaging (and rank-averaging) ensembles purely
    from Phase 2 out-of-fold predictions for matching (repeat, fold, location_id).
    """
    ensemble_specs = _resolve_ensemble_members(best_configs)
    if not ensemble_specs:
        return pd.DataFrame()

    # Keep canonical metadata per (repeat, fold, location_id)
    meta_cols = ["repeat", "fold", "location_id", "y_true", "country", "land_cover_class", "batch"]
    existing_meta = [c for c in meta_cols if c in phase2_oof_df.columns]

    all_rows = []
    for ens_name, (members, method) in ensemble_specs.items():
        sub = phase2_oof_df[phase2_oof_df["model"].isin(members)].copy()
        if len(sub) == 0:
            continue

        if method == "rank_avg":
            # Convert each member's probabilities to percentile ranks in [0, 1] per repeat
            sub["score"] = sub.groupby(["model", "repeat"])["y_prob"].transform(
                lambda x: rankdata(x, method="average") / (len(x) + 1.0)
            )
        else:
            sub["score"] = sub["y_prob"]

        pivot = sub.pivot_table(
            index=["repeat", "fold", "location_id"],
            columns="model",
            values="score",
            aggfunc="mean",
        )
        # Keep only rows where all members are present
        valid_cols = [m for m in members if m in pivot.columns]
        if len(valid_cols) < 2:
            continue
        pivot = pivot[valid_cols].dropna(how="any")
        ens_probs = pivot.mean(axis=1)

        meta_lookup = (
            sub.drop_duplicates(subset=["repeat", "fold", "location_id"])
            .set_index(["repeat", "fold", "location_id"])[
                [c for c in existing_meta if c not in ("repeat", "fold", "location_id")]
            ]
        )

        ens_df = meta_lookup.loc[ens_probs.index].reset_index()
        ens_df["model"] = ens_name
        ens_df["y_prob"] = ens_probs.values.astype(float)
        all_rows.append(ens_df)

    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


def run_stacking_ensemble(
    dataset: Dict[str, Any],
    best_configs: Dict[str, Dict[str, Any]],
    phase2_oof_df: pd.DataFrame,
    n_splits: int = 5,
    n_repeats: int = 5,
    base_seed: int = 202,
    stack_inner_folds: int = 3,
    meta_C: float = 1.0,
    quick: bool = False,
    base_families: Optional[List[str]] = None,
    X_hc_all: Optional[np.ndarray] = None,
    verify_no_leak_callback: Optional[Callable[[int, int, np.ndarray, np.ndarray], None]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    E2 Stacked Ensemble:
      For each outer (repeat, fold), trains base models on inner CV folds STRICTLY within
      the outer training set `tr_idx` to get inner OOF predictions, transforms them via logit,
      trains a LogisticRegression meta-learner (C=meta_C), and applies it to the Phase 2
      outer test predictions of the base models (reused without refitting).

    Returns: (stacked_oof_df, meta_coefficients_df)
    """
    X = dataset["X"]
    y = dataset["y"]
    location_ids = np.asarray(dataset["location_ids"]).astype(str)
    countries = dataset["countries"]
    land_cover_classes = dataset["land_cover_classes"]
    batches = dataset["batches"]
    feature_names = dataset["feature_names"]
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    if X_hc_all is None:
        X_hc_all, _ = extract_handcrafted_safe(X, feature_names=feature_names)

    if base_families is None:
        base_families = [f for f in best_configs.keys() if f != "Dummy (prior)"]

    if len(base_families) < 2:
        return pd.DataFrame(), pd.DataFrame()

    # Build lookup from Phase 2 OOF: (model_label, repeat, fold, location_id) -> y_prob
    p2_lookup: Dict[Tuple[str, int, int, str], float] = {}
    for row in phase2_oof_df.itertuples():
        p2_lookup[(str(row.model), int(row.repeat), int(row.fold), str(row.location_id))] = float(row.y_prob)

    eps = 1e-5
    stacked_rows = []
    coef_rows = []

    for repeat_idx, fold_idx, tr_idx, te_idx in repeated_stratified_kfold(
        y=y, strata=strata, n_splits=n_splits, n_repeats=n_repeats, base_seed=base_seed
    ):
        fold_seed = base_seed + repeat_idx * 1000 + fold_idx

        if verify_no_leak_callback is not None:
            verify_no_leak_callback(repeat_idx, fold_idx, tr_idx, te_idx)

        # Inner stratified CV STRICTLY inside outer training set tr_idx
        inner_y = y[tr_idx]
        inner_strata = strata[tr_idx]
        unique_is, counts_is = np.unique(inner_strata, return_counts=True)
        if counts_is.min() >= stack_inner_folds:
            splitter = StratifiedKFold(n_splits=stack_inner_folds, shuffle=True, random_state=fold_seed + 7)
            inner_splits = list(splitter.split(np.arange(len(tr_idx)), inner_strata))
        else:
            splitter = StratifiedKFold(n_splits=stack_inner_folds, shuffle=True, random_state=fold_seed + 7)
            inner_splits = list(splitter.split(np.arange(len(tr_idx)), inner_y))

        inner_oof_logits = np.zeros((len(tr_idx), len(base_families)), dtype="float32")
        outer_te_logits = np.zeros((len(te_idx), len(base_families)), dtype="float32")

        for b_idx, fam in enumerate(base_families):
            cfg = best_configs[fam]["hyperparameters"]
            m_label = best_configs[fam]["model_label"]

            # 1. Generate inner OOF predictions on outer train set
            for in_f, (in_tr_rel, in_va_rel) in enumerate(inner_splits):
                in_tr_abs = tr_idx[in_tr_rel]
                in_va_abs = tr_idx[in_va_rel]
                in_seed = fold_seed * 10 + in_f

                p_in = fit_and_predict_config(
                    family=fam,
                    config=cfg,
                    X_seq_tr_unscaled=X[in_tr_abs],
                    y_tr=y[in_tr_abs],
                    X_seq_te_unscaled=X[in_va_abs],
                    seed=in_seed,
                    feature_names=feature_names,
                    X_hc_tr_raw=X_hc_all[in_tr_abs],
                    X_hc_te_raw=X_hc_all[in_va_abs],
                    quick=quick,
                )
                p_in_clipped = np.clip(p_in, eps, 1.0 - eps)
                inner_oof_logits[in_va_rel, b_idx] = logit(p_in_clipped)

            # 2. Reuse Phase 2 outer test predictions (or fit if missing)
            p_te = []
            missing_outer = False
            for loc_i in te_idx:
                key = (m_label, repeat_idx, fold_idx, str(location_ids[loc_i]))
                if key in p2_lookup:
                    p_te.append(p2_lookup[key])
                else:
                    missing_outer = True
                    break

            if missing_outer:
                p_te_arr = fit_and_predict_config(
                    family=fam,
                    config=cfg,
                    X_seq_tr_unscaled=X[tr_idx],
                    y_tr=y[tr_idx],
                    X_seq_te_unscaled=X[te_idx],
                    seed=fold_seed,
                    feature_names=feature_names,
                    X_hc_tr_raw=X_hc_all[tr_idx],
                    X_hc_te_raw=X_hc_all[te_idx],
                    quick=quick,
                )
            else:
                p_te_arr = np.asarray(p_te, dtype="float32")

            outer_te_logits[:, b_idx] = logit(np.clip(p_te_arr, eps, 1.0 - eps))

        # Fit meta-learner STRICTLY on outer training inner-OOF logits
        meta_clf = LogisticRegression(C=float(meta_C), max_iter=1000, random_state=fold_seed)
        meta_clf.fit(inner_oof_logits, inner_y)
        te_meta_probs = meta_clf.predict_proba(outer_te_logits)[:, 1]

        # Record meta coefficients
        coef_entry: Dict[str, Any] = {
            "repeat": repeat_idx,
            "fold": fold_idx,
            "intercept": float(meta_clf.intercept_[0]),
        }
        for b_idx, fam in enumerate(base_families):
            coef_entry[f"coef_{fam}"] = float(meta_clf.coef_[0, b_idx])
        coef_rows.append(coef_entry)

        # Record outer test OOF rows
        for i, loc_idx in enumerate(te_idx):
            lc_val = land_cover_classes[loc_idx]
            stacked_rows.append({
                "model": "Ensemble: Stacked (Logit LR)",
                "repeat": repeat_idx,
                "fold": fold_idx,
                "location_id": str(location_ids[loc_idx]),
                "y_true": int(y[loc_idx]),
                "y_prob": float(te_meta_probs[i]),
                "country": str(countries[loc_idx]),
                "land_cover_class": str(lc_val) if lc_val is not None else "",
                "batch": str(batches[loc_idx]),
            })

    return pd.DataFrame(stacked_rows), pd.DataFrame(coef_rows)


# -----------------------------------------------------------------------------
# 10. Leaderboard, Primary Comparisons (Section 6) & Decision Rule (Section 8)
# -----------------------------------------------------------------------------
def _infer_family_from_model_label(model_label: str) -> str:
    """Extracts canonical family name from a model label like 'Hybrid LSTM [cfg_...]'."""
    if model_label in FAMILY_META:
        return model_label
    for fam in sorted(FAMILY_META.keys(), key=len, reverse=True):
        if model_label.startswith(fam):
            return fam
    return "Ensemble"


def build_leaderboard(
    combined_oof_df: pd.DataFrame,
    best_configs: Dict[str, Dict[str, Any]],
    n_bootstraps: int = 2000,
    base_seed: int = 202,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    """
    Computes the full candidate leaderboard (best single models + ensembles)
    with Stage 1 bootstrap CIs, complexity_rank, n_params, fit_time, and attention flags.
    """
    summary_df, boot_scores = compute_summary_table(
        combined_oof_df, n_bootstraps=n_bootstraps, base_seed=base_seed, threshold=threshold
    )

    label_to_fam = {info["model_label"]: fam for fam, info in best_configs.items()}

    rows = []
    for _, srow in summary_df.iterrows():
        m_label = str(srow["model"])
        boot_auc = boot_scores[m_label]["roc_auc"]
        valid_b = boot_auc[~np.isnan(boot_auc)]
        se_auc = float(np.std(valid_b, ddof=1)) if len(valid_b) > 1 else np.nan

        if m_label in label_to_fam:
            fam = label_to_fam[m_label]
            fmeta = FAMILY_META[fam]
            c_info = best_configs[fam]
            group = fmeta["group"]
            comp_rank = fmeta["complexity_rank"]
            exposes_attn = fmeta["exposes_attention"]
            n_params = int(c_info.get("n_params", 0))
            mean_fit = float(c_info.get("mean_fit_time_sec", np.nan))
        elif m_label.startswith("Ensemble:") or "(5-seed)" in m_label or "-seed)" in m_label:
            fam = _infer_family_from_model_label(m_label)
            if "(Rank Avg)" in m_label or m_label.startswith("Ensemble:"):
                group = "ensemble"
                comp_rank = 99
                exposes_attn = False
                n_params = 0
                mean_fit = np.nan
            else:
                # Seed ensemble of a specific family
                fmeta = FAMILY_META.get(fam, {})
                group = "ensemble"
                comp_rank = int(fmeta.get("complexity_rank", 9)) + 10
                exposes_attn = bool(fmeta.get("exposes_attention", False))
                n_params = int(best_configs.get(fam, {}).get("n_params", 0))
                mean_fit = np.nan
        else:
            fam = _infer_family_from_model_label(m_label)
            fmeta = FAMILY_META.get(fam, {})
            group = fmeta.get("group", "other")
            comp_rank = fmeta.get("complexity_rank", 99)
            exposes_attn = fmeta.get("exposes_attention", False)
            n_params = 0
            mean_fit = np.nan

        row_dict = dict(srow)
        row_dict.update({
            "family": fam,
            "group": group,
            "complexity_rank": comp_rank,
            "exposes_attention": exposes_attn,
            "n_params": n_params,
            "mean_fit_time_sec": mean_fit,
            "roc_auc_se": se_auc,
        })
        rows.append(row_dict)

    lb = pd.DataFrame(rows).sort_values(
        by=["roc_auc_mean", "complexity_rank"], ascending=[False, True]
    ).reset_index(drop=True)
    lb.insert(0, "rank", np.arange(1, len(lb) + 1))
    return lb, boot_scores


def compute_model_comparisons(
    leaderboard_df: pd.DataFrame,
    boot_scores: Dict[str, Dict[str, np.ndarray]],
) -> pd.DataFrame:
    """
    Computes Section 6 paired bootstrap comparisons on identical resamples + Stage 2 verdicts.
    """
    singles = leaderboard_df[leaderboard_df["group"] != "ensemble"].copy()
    fam_to_label = dict(zip(singles["family"], singles["model"]))

    def _pair(name: str, lbl_a: Optional[str], lbl_b: Optional[str]) -> Optional[Dict[str, Any]]:
        if not lbl_a or not lbl_b or lbl_a not in boot_scores or lbl_b not in boot_scores:
            return None
        diff = boot_scores[lbl_a]["roc_auc"] - boot_scores[lbl_b]["roc_auc"]
        valid = diff[~np.isnan(diff)]
        if len(valid) == 0:
            mean_d, ci_l, ci_u, p_gt = np.nan, np.nan, np.nan, np.nan
        else:
            mean_d = float(np.mean(valid))
            ci_l = float(np.percentile(valid, 2.5))
            ci_u = float(np.percentile(valid, 97.5))
            p_gt = float(np.mean(valid > 0))
        verdict = compute_verdict(ci_l, ci_u, positive_label="A helps", negative_label="A hurts")
        return {
            "comparison": name,
            "model_A": lbl_a,
            "model_B": lbl_b,
            "mean_auc_diff": mean_d,
            "ci_95_lower": ci_l,
            "ci_95_upper": ci_u,
            "prob_A_gt_B": p_gt,
            "verdict": verdict,
            "summary_display": f"{mean_d:+.3f} [{ci_l:+.3f}, {ci_u:+.3f}]",
        }

    def _best_label(mask) -> Optional[str]:
        sub = singles[mask].sort_values("roc_auc_mean", ascending=False)
        return str(sub.iloc[0]["model"]) if len(sub) > 0 else None

    best_deep = _best_label(singles["group"] == "deep")
    best_hc = _best_label(singles["group"] == "handcrafted")
    best_hybrid = _best_label(singles["group"] == "hybrid")
    best_attn = _best_label(singles["exposes_attention"] == True)
    best_deep_attn = _best_label((singles["group"] == "deep") & (singles["exposes_attention"] == True))
    best_overall = _best_label(singles["group"] != "baseline")
    if best_overall is None and len(singles) > 0:
        best_overall = str(singles.iloc[0]["model"])

    pairs_to_run = [
        ("LSTM + Attention vs Plain LSTM", fam_to_label.get("LSTM + Attention"), fam_to_label.get("Plain LSTM")),
        ("Transformer + Attention vs LSTM + Attention", fam_to_label.get("Transformer + Attention"), fam_to_label.get("LSTM + Attention")),
        ("Hybrid LSTM vs LSTM + Attention", fam_to_label.get("Hybrid LSTM"), fam_to_label.get("LSTM + Attention")),
        ("Hybrid Transformer vs Transformer + Attention", fam_to_label.get("Hybrid Transformer"), fam_to_label.get("Transformer + Attention")),
        ("Best Deep vs Best Handcrafted", best_deep, best_hc),
        ("Best Hybrid vs Best Handcrafted", best_hybrid, best_hc),
        ("Best Deep Attention vs Best Handcrafted", best_deep_attn, best_hc),
        ("Best Attention-Exposing vs Best Handcrafted", best_attn, best_hc),
        ("Best Attention-Exposing vs Best Overall", best_attn, best_overall),
    ]

    # Add seed-ensemble vs single comparisons if any seed ensembles are present
    seed_ens = leaderboard_df[leaderboard_df["model"].str.contains("-seed\\)", regex=True, na=False)]
    for _, erow in seed_ens.iterrows():
        efam = str(erow["family"])
        if efam in fam_to_label:
            pairs_to_run.append((
                f"Seed Ensemble vs Single ({efam})",
                str(erow["model"]),
                fam_to_label[efam],
            ))

    rows = []
    for cname, la, lb in pairs_to_run:
        res = _pair(cname, la, lb)
        if res is not None:
            rows.append(res)

    return pd.DataFrame(rows)


def _lookup_paired_ci(
    comparisons_df: pd.DataFrame,
    model_a: Optional[str],
    model_b: Optional[str],
) -> Optional[Tuple[float, float, float, str]]:
    """
    Looks up paired CI (mean_diff, ci_lower, ci_upper, verdict) for A minus B.
    Automatically flips sign if stored in B vs A order.
    """
    if comparisons_df is None or len(comparisons_df) == 0 or not model_a or not model_b:
        return None
    if model_a == model_b:
        return (0.0, 0.0, 0.0, "same_model")

    m1 = comparisons_df[(comparisons_df["model_A"] == model_a) & (comparisons_df["model_B"] == model_b)]
    if len(m1) > 0:
        r = m1.iloc[0]
        return float(r["mean_auc_diff"]), float(r["ci_95_lower"]), float(r["ci_95_upper"]), str(r["verdict"])

    m2 = comparisons_df[(comparisons_df["model_A"] == model_b) & (comparisons_df["model_B"] == model_a)]
    if len(m2) > 0:
        r = m2.iloc[0]
        md = -float(r["mean_auc_diff"])
        cl = -float(r["ci_95_upper"])
        cu = -float(r["ci_95_lower"])
        return md, cl, cu, compute_verdict(cl, cu, positive_label="A helps", negative_label="A hurts")

    return None


def decide(
    leaderboard: pd.DataFrame,
    comparisons: pd.DataFrame,
    n_locations: Optional[int] = None,
    n_candidates_screened: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Pre-registered decision rule (Section 8). Pure function operating strictly on
    Phase 2 `leaderboard` and `comparisons` tables:
      1. Benchmark winner = single model (group != 'ensemble') with highest mean ROC-AUC.
      2. One-SE rule: simplest single model (lowest complexity_rank) within 1 SE of winner.
      3. Recommended deployed model = highest-AUC single model with exposes_attention=True.
      4. Claim Scenario (A / B / C) determined via paired 95% CI vs best handcrafted model.
    """
    singles = leaderboard[leaderboard["group"] != "ensemble"].copy()
    if len(singles) == 0:
        raise ValueError("Leaderboard has no single-model candidates.")

    singles = singles.sort_values(by=["roc_auc_mean", "complexity_rank"], ascending=[False, True]).reset_index(drop=True)
    winner = singles.iloc[0]
    winner_name = str(winner["model"])
    winner_auc = float(winner["roc_auc_mean"])

    # Standard error of benchmark winner's ROC-AUC
    if "roc_auc_se" in winner and pd.notna(winner["roc_auc_se"]):
        se_winner = float(winner["roc_auc_se"])
    elif "roc_auc_ci_lower" in winner and "roc_auc_ci_upper" in winner:
        se_winner = (float(winner["roc_auc_ci_upper"]) - float(winner["roc_auc_ci_lower"])) / (2.0 * 1.96)
    else:
        se_winner = float(winner.get("roc_auc_std", 0.0))

    # 3. One-SE parsimony rule
    within_1se = singles[singles["roc_auc_mean"] >= (winner_auc - se_winner - 1e-12)]
    parsimonious = within_1se.sort_values(
        by=["complexity_rank", "roc_auc_mean"], ascending=[True, False]
    ).iloc[0]

    # 4. Recommended deployed model (must expose attention)
    attn_singles = singles[singles["exposes_attention"] == True]
    if len(attn_singles) > 0:
        rec = attn_singles.sort_values(by=["roc_auc_mean", "complexity_rank"], ascending=[False, True]).iloc[0]
        rec_name = str(rec["model"])
        rec_auc = float(rec["roc_auc_mean"])
        gap_info = _lookup_paired_ci(comparisons, rec_name, winner_name)
    else:
        rec_name = None
        rec_auc = np.nan
        gap_info = None

    # Check if an optional seed ensemble of rec's family significantly beat its single version
    seed_ens_rows = leaderboard[
        leaderboard["model"].str.contains("-seed\\)", regex=True, na=False)
        & (leaderboard["family"] == (str(rec["family"]) if len(attn_singles) > 0 else ""))
    ]
    deployed_note = "single_model"
    if len(seed_ens_rows) > 0 and rec_name is not None:
        se_row = seed_ens_rows.sort_values("roc_auc_mean", ascending=False).iloc[0]
        se_ci = _lookup_paired_ci(comparisons, str(se_row["model"]), rec_name)
        if se_ci is not None and se_ci[1] > 0.0:
            deployed_note = f"seed_ensemble_recommended:{se_row['model']}"

    # 5. Claim scenario: best deep/hybrid attention vs best handcrafted
    hc_singles = singles[singles["group"] == "handcrafted"]
    best_hc_name = str(hc_singles.iloc[0]["model"]) if len(hc_singles) > 0 else None
    best_hc_auc = float(hc_singles.iloc[0]["roc_auc_mean"]) if len(hc_singles) > 0 else np.nan

    hybrid_singles = singles[(singles["group"] == "hybrid") & (singles["exposes_attention"] == True)]
    deep_attn_singles = singles[(singles["group"] == "deep") & (singles["exposes_attention"] == True)]
    best_hybrid_name = str(hybrid_singles.iloc[0]["model"]) if len(hybrid_singles) > 0 else None
    best_deep_attn_name = str(deep_attn_singles.iloc[0]["model"]) if len(deep_attn_singles) > 0 else None

    ci_attn_vs_hc = _lookup_paired_ci(comparisons, rec_name, best_hc_name)
    ci_hyb_vs_hc = _lookup_paired_ci(comparisons, best_hybrid_name, best_hc_name)
    ci_deep_vs_hc = _lookup_paired_ci(comparisons, best_deep_attn_name, best_hc_name)

    hyb_sig_better = ci_hyb_vs_hc is not None and ci_hyb_vs_hc[1] > 0.0
    deep_sig_better = ci_deep_vs_hc is not None and ci_deep_vs_hc[1] > 0.0
    attn_sig_better = ci_attn_vs_hc is not None and ci_attn_vs_hc[1] > 0.0
    hc_sig_better = ci_attn_vs_hc is not None and ci_attn_vs_hc[2] < 0.0

    if hyb_sig_better or deep_sig_better or attn_sig_better:
        scenario = "Scenario A"
        scenario_label = "attention (plus interpretable features) wins"
        suggested_claim = "attention plus interpretable features improves detection"
        extra_notice = None
    elif hc_sig_better:
        scenario = "Scenario C"
        scenario_label = "handcrafted wins"
        suggested_claim = (
            "handcrafted features are the accuracy leader; the deep model must be justified "
            "by robustness and interpretability or reported as a negative finding."
        )
        extra_notice = None
    else:
        scenario = "Scenario B"
        scenario_label = "comparable accuracy"
        suggested_claim = "attention adds interpretability and cloud robustness at comparable accuracy"
        extra_notice = "This claim requires the Stage 3 cloud-resilience evidence."

    # Check if any ensemble beat all single models
    ensembles = leaderboard[leaderboard["group"] == "ensemble"]
    best_ens_name = str(ensembles.iloc[0]["model"]) if len(ensembles) > 0 else None
    best_ens_auc = float(ensembles.iloc[0]["roc_auc_mean"]) if len(ensembles) > 0 else np.nan
    ens_beat_singles = bool(len(ensembles) > 0 and best_ens_auc > winner_auc)

    caveats = []
    if n_locations is not None and n_locations < 1000:
        caveats.append(f"Small dataset caveat: n_locations={n_locations} (< 1000). These results are provisional.")
    if n_candidates_screened is not None:
        caveats.append(
            f"Selection across {n_candidates_screened} Phase 1 candidates mitigated via fresh-split Phase 2 confirmation; "
            f"unbiased final generalization awaits the held-out frozen test set."
        )
    if ens_beat_singles:
        caveats.append(
            f"Ensemble '{best_ens_name}' ({best_ens_auc:.3f} AUC) outperformed all single models "
            f"(winner '{winner_name}' at {winner_auc:.3f} AUC)."
        )
    else:
        caveats.append("No ensemble outperformed the top single model on Phase 2 mean ROC-AUC.")
    if extra_notice:
        caveats.append(extra_notice)

    return {
        "scenario": scenario,
        "scenario_label": scenario_label,
        "suggested_claim": suggested_claim,
        "extra_notice": extra_notice,
        "benchmark_winner": {
            "model": winner_name,
            "family": str(winner["family"]),
            "roc_auc_mean": winner_auc,
            "roc_auc_se": se_winner,
        },
        "parsimonious_pick": {
            "model": str(parsimonious["model"]),
            "family": str(parsimonious["family"]),
            "complexity_rank": int(parsimonious["complexity_rank"]),
            "roc_auc_mean": float(parsimonious["roc_auc_mean"]),
            "threshold_1se": winner_auc - se_winner,
        },
        "recommended_deployed": {
            "model": rec_name,
            "family": str(rec["family"]) if rec_name else None,
            "roc_auc_mean": rec_auc,
            "deployment_form": deployed_note,
            "gap_to_winner_auc": float(gap_info[0]) if gap_info is not None else None,
            "gap_ci_95": [float(gap_info[1]), float(gap_info[2])] if gap_info is not None else None,
            "gap_verdict": gap_info[3] if gap_info is not None else None,
        },
        "best_handcrafted": {
            "model": best_hc_name,
            "roc_auc_mean": best_hc_auc,
        },
        "best_ensemble": {
            "model": best_ens_name,
            "roc_auc_mean": best_ens_auc,
            "beat_all_singles": ens_beat_singles,
        },
        "attn_vs_handcrafted_ci": (
            {"mean_diff": ci_attn_vs_hc[0], "ci_95": [ci_attn_vs_hc[1], ci_attn_vs_hc[2]], "verdict": ci_attn_vs_hc[3]}
            if ci_attn_vs_hc is not None else None
        ),
        "caveats": caveats,
    }


def format_decision_summary(decision: Dict[str, Any]) -> str:
    """Formats decision.json dictionary into a clear human-readable text report."""
    lines = [
        "=" * 80,
        "STAGE 4 MODEL SELECTION: PRE-REGISTERED DECISION SUMMARY",
        "=" * 80,
        f"Outcome Scenario:     {decision['scenario']} — {decision['scenario_label']}",
        f"Suggested Claim:      {decision['suggested_claim']}",
    ]
    if decision.get("extra_notice"):
        lines.append(f"IMPORTANT NOTICE:     {decision['extra_notice']}")

    bw = decision["benchmark_winner"]
    pp = decision["parsimonious_pick"]
    rd = decision["recommended_deployed"]
    bhc = decision["best_handcrafted"]

    lines.extend([
        "",
        f"Benchmark Winner:     {bw['model']} (ROC-AUC = {bw['roc_auc_mean']:.3f}, SE = {bw['roc_auc_se']:.3f})",
        f"Parsimonious (1-SE):  {pp['model']} (AUC = {pp['roc_auc_mean']:.3f}, complexity_rank = {pp['complexity_rank']}, 1-SE cutoff = {pp['threshold_1se']:.3f})",
        f"Deployed (Attention): {rd['model']} (AUC = {rd['roc_auc_mean']:.3f}, form = {rd['deployment_form']})",
    ])
    if rd["gap_to_winner_auc"] is not None:
        ci = rd["gap_ci_95"]
        lines.append(f"  Gap vs Winner:      {rd['gap_to_winner_auc']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] ({rd['gap_verdict']})")
    lines.append(f"Best Handcrafted:     {bhc['model']} (ROC-AUC = {bhc['roc_auc_mean']:.3f})")

    if decision.get("attn_vs_handcrafted_ci"):
        ac = decision["attn_vs_handcrafted_ci"]
        lines.append(
            f"Attn vs Handcrafted:  {ac['mean_diff']:+.3f} [{ac['ci_95'][0]:+.3f}, {ac['ci_95'][1]:+.3f}] ({ac['verdict']})"
        )

    lines.append("\nCaveats:")
    for cav in decision.get("caveats", []):
        lines.append(f"  - {cav}")
    lines.append("=" * 80)
    return "\n".join(lines)


def plot_leaderboard(leaderboard_df: pd.DataFrame, output_path: str):
    """Generates horizontal forest plot of ROC-AUC with 95% CI, sorted & color-coded by group."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    df_sorted = leaderboard_df.sort_values(by="roc_auc_mean", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_sorted))

    group_colors = {
        "handcrafted": "#2ca02c",
        "deep": "#1f77b4",
        "hybrid": "#9467bd",
        "ensemble": "#ff7f0e",
        "baseline": "#7f7f7f",
    }

    fig, ax = plt.subplots(figsize=(11, max(5, len(df_sorted) * 0.55)))

    for idx, row in df_sorted.iterrows():
        mean_v = float(row["roc_auc_mean"])
        lo_v = float(row["roc_auc_ci_lower"])
        hi_v = float(row["roc_auc_ci_upper"])
        grp = str(row.get("group", "deep"))
        col = group_colors.get(grp, "#1f77b4")

        ax.errorbar(
            mean_v, idx,
            xerr=[[max(0.0, mean_v - lo_v)], [max(0.0, hi_v - mean_v)]],
            fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=7,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["model"].values, fontsize=9.5, fontweight="medium")
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.6, label="Chance (0.50)")
    ax.set_xlabel("Phase 2 Out-of-Fold ROC-AUC (Mean & 95% Bootstrap CI)", fontsize=10.5, fontweight="bold")
    ax.set_title("Stage 4 Leaderboard: Handcrafted vs Deep vs Hybrid vs Ensembles", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    present_groups = [g for g in ("handcrafted", "deep", "hybrid", "ensemble", "baseline") if g in df_sorted["group"].values]
    handles = [Patch(facecolor=group_colors[g], label=g.capitalize()) for g in present_groups]
    ax.legend(handles=handles, loc="lower right", title="Model Group")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

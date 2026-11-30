"""
Model/eval_protocol.py
----------------------
Reusable, leak-free evaluation protocol library for satellite time-series classification.

Why this library exists:
In satellite remote sensing and environmental disturbance detection (such as illegal mining),
models are often evaluated on small or evolving datasets across diverse geographic regions.
Evaluating models with standard random train/test splits or improper preprocessing leads
to subtle but severe data leakage and overoptimistic performance estimates.

Key design decisions and why they exist:
1. Leak-Free Preprocessing (Fit on Train Only):
   Satellite features (NDVI, SAR backscatter, rolling statistics) must be standardized
   strictly using statistics (mean and variance) computed from the training fold.
   Standardizing before splitting leaks information about test-set distribution into the training set.
   Handcrafted summary features are extracted per location (which has zero cross-location leakage),
   and then their scaler is fitted strictly on the training partition of each fold.

2. Repeated Stratified K-Fold with Country+Label Strata:
   Mining disturbance patterns and vegetation phenology vary by country and climate.
   Stratifying by (country + label) ensures every fold maintains the same geographic and class
   distribution as the overall dataset. If a country has too few samples for k-fold splitting,
   the protocol automatically falls back to label-only stratification and logs a clear warning.
   Every location appears in the test fold exactly once per repeat.

3. Out-of-Fold (OOF) Predictions as the Single Source of Truth:
   All metrics, confidence intervals, model comparisons, and subgroup breakdowns are computed
   downstream from a persistent out-of-fold predictions record (oof_predictions.csv).
   This separates model inference from evaluation metrics, allowing any metric, threshold,
   or breakdown to be recomputed without re-training models.

4. Location-Level Bootstrap for Confidence Intervals:
   Repeated splits share the same underlying pool of locations, meaning repeats are not
   statistically independent. Standard deviations across repeats capture split variability,
   but not true test-set uncertainty. The bootstrap resamples LOCATIONS with replacement,
   capturing test-set sampling uncertainty without violating independence assumptions.

5. Dynamic Dimensions:
   No dataset size (e.g. 267), split fractions, sequence lengths (12 months), or country lists
   are hardcoded. The protocol dynamically adapts to any number of locations, timesteps, and features.
"""

import hashlib
import importlib.util
import os
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Set sandbox-safe environment variables before importing TensorFlow
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".keras_temp")
    )
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow import keras

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")


# -----------------------------------------------------------------------------
# Module Loader Helper
# -----------------------------------------------------------------------------
def _load_module(name: str, path: str):
    """Dynamically loads a python module from a file path (for numbered scripts)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot load module {name}: file does not exist at {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Lazy loader references to avoid repeated disk reads
_m02 = None
_m03 = None
_m05 = None


def _get_m02():
    global _m02
    if _m02 is None:
        _m02 = _load_module("m02_multiseed", os.path.join(SCRIPT_DIR, "02_multiseed_evaluation.py"))
    return _m02


def _get_m03():
    global _m03
    if _m03 is None:
        _m03 = _load_module("m03_handcrafted", os.path.join(SCRIPT_DIR, "03_handcrafted_features_baselines.py"))
    return _m03


def _get_m05():
    global _m05
    if _m05 is None:
        _m05 = _load_module("m05_ensemble", os.path.join(SCRIPT_DIR, "05_seed_ensemble.py"))
    return _m05


# -----------------------------------------------------------------------------
# 1. Data Loading
# -----------------------------------------------------------------------------
def load_dataset(
    npz_path: Optional[str] = None,
    csv_path: Optional[str] = None,
    exclude_ids_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Loads unscaled sequence features and merges metadata from input_locations.csv.

    Parameters:
      npz_path: Path to features_sequences.npz (unscaled).
      csv_path: Path to input_locations.csv.
      exclude_ids_file: Optional text or CSV file containing location_ids to exclude.

    Returns:
      Dict with keys:
        'X': (N, T, F) unscaled float32 features
        'y': (N,) integer binary labels (0/1)
        'location_ids': (N,) string identifiers
        'countries': (N,) string country names
        'land_cover_classes': (N,) string land-cover classes (or None for mines)
        'batches': (N,) string source/batch tags
        'feature_names': list of feature names
        'file_hash': sha256 hash of the npz file
    """
    if npz_path is None:
        npz_path = os.path.join(DATA_DIR, "features_sequences.npz")
    if csv_path is None:
        csv_path = os.path.join(DATA_DIR, "input_locations.csv")

    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Feature file not found at {npz_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata file not found at {csv_path}")

    # Compute sha256 of features_sequences.npz for provenance
    hasher = hashlib.sha256()
    with open(npz_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    file_hash = hasher.hexdigest()

    data = np.load(npz_path, allow_pickle=True)
    X = data["X"].astype("float32")
    y = data["y"].astype(int)
    location_ids = np.array(data["location_ids"]).astype(str)
    feature_names = [str(name) for name in data["feature_names"]]

    # Read metadata CSV
    meta_df = pd.read_csv(csv_path)
    cols_lower = {c.lower(): c for c in meta_df.columns}

    id_col = next((cols_lower[c] for c in ("location_id", "id", "loc_id", "site_id") if c in cols_lower), None)
    if id_col is None:
        raise ValueError(f"Could not identify location ID column in {csv_path}. Columns: {list(meta_df.columns)}")

    country_col = next((cols_lower[c] for c in cols_lower if "country" in c), None)
    lc_col = next((cols_lower[c] for c in cols_lower if "land_cover" in c or "landcover" in c), None)
    batch_col = next((cols_lower[c] for c in ("batch", "source", "subset") if c in cols_lower), None)

    # Validate that every location_id in features_sequences.npz matches input_locations.csv
    meta_df[id_col] = meta_df[id_col].astype(str)
    meta_map = meta_df.set_index(id_col).to_dict(orient="index")

    missing_in_csv = [lid for lid in location_ids if lid not in meta_map]
    if missing_in_csv:
        raise ValueError(
            f"Integrity check failed: {len(missing_in_csv)} location_ids in {npz_path} "
            f"were not found in {csv_path}. First 5: {missing_in_csv[:5]}"
        )

    countries = np.array([
        str(meta_map[lid][country_col]) if country_col and pd.notna(meta_map[lid].get(country_col)) else "unknown"
        for lid in location_ids
    ])

    land_cover_classes = np.array([
        str(meta_map[lid][lc_col]) if lc_col and pd.notna(meta_map[lid].get(lc_col)) else None
        for lid in location_ids
    ], dtype=object)

    if batch_col:
        batches = np.array([
            str(meta_map[lid][batch_col]) if pd.notna(meta_map[lid].get(batch_col)) else "batch_0"
            for lid in location_ids
        ])
    else:
        batches = np.array(["batch_0" for _ in location_ids])

    # Optional exclusion filter (for held-out/frozen test sets)
    if exclude_ids_file is not None and str(exclude_ids_file).strip() != "":
        if not os.path.exists(exclude_ids_file):
            raise FileNotFoundError(f"Exclusion file not found: {exclude_ids_file}")
        
        # Support text file (one ID per line) or CSV
        if exclude_ids_file.endswith(".csv"):
            ex_df = pd.read_csv(exclude_ids_file)
            ex_col = next((c for c in ex_df.columns if "id" in c.lower()), ex_df.columns[0])
            exclude_set = set(ex_df[ex_col].astype(str).str.strip())
        else:
            with open(exclude_ids_file, "r") as f:
                exclude_set = {line.strip() for line in f if line.strip() and not line.startswith("#")}

        keep_mask = np.array([lid not in exclude_set for lid in location_ids], dtype=bool)
        n_excluded = len(location_ids) - int(keep_mask.sum())
        print(f"[load_dataset] Excluded {n_excluded} locations from {exclude_ids_file}. Remaining: {keep_mask.sum()}")

        X = X[keep_mask]
        y = y[keep_mask]
        location_ids = location_ids[keep_mask]
        countries = countries[keep_mask]
        land_cover_classes = land_cover_classes[keep_mask]
        batches = batches[keep_mask]

    return {
        "X": X,
        "y": y,
        "location_ids": location_ids,
        "countries": countries,
        "land_cover_classes": land_cover_classes,
        "batches": batches,
        "feature_names": feature_names,
        "file_hash": file_hash,
    }


# -----------------------------------------------------------------------------
# 2. Splitters
# -----------------------------------------------------------------------------
def repeated_stratified_kfold(
    y: np.ndarray,
    strata: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 5,
    base_seed: int = 42,
) -> Iterator[Tuple[int, int, np.ndarray, np.ndarray]]:
    """
    Yields (repeat_idx, fold_idx, train_idx, test_idx).

    Guarantees:
      - Stratification by combined country+label.
      - Fallback to label-only stratification if any country+label group has fewer than n_splits.
      - Fallback to KFold if label groups are too small.
      - Every location appears in the test fold exactly once per repeat.
      - Fully deterministic given base_seed.
    """
    y = np.asarray(y)
    strata = np.asarray(strata)
    n_samples = len(y)
    indices = np.arange(n_samples)

    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")

    # Check minimum group size in country+label strata
    unique_s, counts_s = np.unique(strata, return_counts=True)
    min_count_s = counts_s.min() if len(counts_s) > 0 else 0

    if min_count_s < n_splits:
        print(
            f"[Splitter Warning] Smallest country+label group has {min_count_s} sample(s), "
            f"which is less than n_splits={n_splits}. Falling back to label-only stratification."
        )
        unique_y, counts_y = np.unique(y, return_counts=True)
        min_count_y = counts_y.min() if len(counts_y) > 0 else 0

        if min_count_y < n_splits:
            print(
                f"[Splitter Warning] Smallest class label has {min_count_y} sample(s), "
                f"which is less than n_splits={n_splits}. Falling back to standard KFold."
            )
            strata_to_use = None
        else:
            strata_to_use = y
    else:
        strata_to_use = strata

    for r in range(n_repeats):
        repeat_seed = base_seed + r
        if strata_to_use is not None:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat_seed)
            folds = skf.split(indices, strata_to_use)
        else:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=repeat_seed)
            folds = kf.split(indices)

        for f, (tr, te) in enumerate(folds):
            yield r, f, tr, te


def leave_one_country_out(
    countries: np.ndarray,
) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    """
    Interface for Leave-One-Country-Out evaluation.
    Yields (country_name, train_idx, test_idx) for each unique country.
    """
    countries = np.asarray(countries)
    indices = np.arange(len(countries))
    for c in np.unique(countries):
        te = indices[countries == c]
        tr = indices[countries != c]
        yield str(c), tr, te


# -----------------------------------------------------------------------------
# 3. Leak-Free Preprocessing
# -----------------------------------------------------------------------------
def rescale_features(
    X_tr: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Standardises satellite features across timesteps using TRAIN statistics only.
    Follows Model/02 rescale() logic to guarantee no leakage from test fold.

    X shape: (N, T, F)
    """
    f = X_tr.shape[2]
    scaler = StandardScaler().fit(X_tr.reshape(-1, f))

    def apply(X: np.ndarray) -> np.ndarray:
        return scaler.transform(X.reshape(-1, f)).reshape(X.shape).astype("float32")

    return apply(X_tr), apply(X_te), scaler


# -----------------------------------------------------------------------------
# 4. Model Registry and Wrappers
# -----------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, Callable] = {}


def register_model(name: str):
    """Decorator to register a model in MODEL_REGISTRY."""
    def decorator(fn: Callable):
        MODEL_REGISTRY[name] = fn
        return fn
    return decorator


@register_model("Dummy (prior)")
def run_dummy(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """Predicts training class prevalence. Expected AUC is ~0.5."""
    prior = float(np.mean(y_tr)) if len(y_tr) > 0 else 0.5
    return np.full(len(X_te), prior, dtype="float32")


@register_model("Logistic Regression")
def run_logistic_regression(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """Raw flattened sequence Logistic Regression."""
    m02 = _get_m02()
    return m02.run_logreg(X_tr, y_tr, X_te, seed)


@register_model("Random Forest")
def run_random_forest(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """Raw flattened sequence Random Forest."""
    m02 = _get_m02()
    n_estimators = kwargs.get("n_estimators", 300)
    if kwargs.get("quick", False):
        n_estimators = min(n_estimators, 50)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_tr.reshape(len(X_tr), -1), y_tr)
    return clf.predict_proba(X_te.reshape(len(X_te), -1))[:, 1]


def _fit_and_predict_keras_with_epochs(builder, X_tr, y_tr, X_te, seed, epochs=150, batch_size=16):
    """Keras helper with configurable epochs and early stopping."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = builder(X_tr.shape[1], X_tr.shape[2])

    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos
    if n_pos == 0 or n_neg == 0:
        class_weight = {0: 1.0, 1: 1.0}
    else:
        class_weight = {0: len(y_tr) / (2.0 * n_neg), 1: len(y_tr) / (2.0 * n_pos)}

    patience = 12 if epochs >= 30 else 3
    stop = keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=patience, restore_best_weights=True
    )

    model.fit(
        X_tr,
        y_tr.astype("float32"),
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[stop],
        verbose=0,
    )
    return model.predict(X_te, verbose=0).ravel()


@register_model("Plain LSTM")
def run_plain_lstm(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """Plain LSTM sequence model without attention."""
    m02 = _get_m02()
    epochs = kwargs.get("epochs", 2 if kwargs.get("quick", False) else 150)
    return _fit_and_predict_keras_with_epochs(m02.build_plain_lstm, X_tr, y_tr, X_te, seed, epochs=epochs)


@register_model("Attention Fusion")
def run_attention_fusion(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """LSTM encoder with temporal attention mechanism."""
    m02 = _get_m02()
    epochs = kwargs.get("epochs", 2 if kwargs.get("quick", False) else 150)
    return _fit_and_predict_keras_with_epochs(m02.build_attention_model, X_tr, y_tr, X_te, seed, epochs=epochs)


def _prepare_handcrafted(X_tr: np.ndarray, X_te: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """Helper to extract and leak-free scale 22 handcrafted summary features."""
    m03 = _get_m03()
    # If pre-extracted handcrafted arrays are passed via kwargs:
    if "X_hc_tr" in kwargs and "X_hc_te" in kwargs:
        hc_tr_raw = kwargs["X_hc_tr"]
        hc_te_raw = kwargs["X_hc_te"]
    else:
        X_u_tr = kwargs.get("X_tr_unscaled", X_tr)
        X_u_te = kwargs.get("X_te_unscaled", X_te)
        hc_tr_raw, _ = m03.extract_handcrafted_features(X_u_tr)
        hc_te_raw, _ = m03.extract_handcrafted_features(X_u_te)

    # Standardize strictly on training partition
    sc = StandardScaler().fit(hc_tr_raw)
    hc_tr = sc.transform(hc_tr_raw)
    hc_te = sc.transform(hc_te_raw)
    return hc_tr, hc_te


@register_model("LR (Handcrafted)")
def run_lr_handcrafted(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """Logistic Regression on 22 domain handcrafted summary features."""
    hc_tr, hc_te = _prepare_handcrafted(X_tr, X_te, **kwargs)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(hc_tr, y_tr)
    return clf.predict_proba(hc_te)[:, 1]


@register_model("RF (Handcrafted)")
def run_rf_handcrafted(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """Random Forest on 22 domain handcrafted summary features."""
    hc_tr, hc_te = _prepare_handcrafted(X_tr, X_te, **kwargs)
    n_estimators = kwargs.get("n_estimators", 300)
    if kwargs.get("quick", False):
        n_estimators = min(n_estimators, 50)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(hc_tr, y_tr)
    return clf.predict_proba(hc_te)[:, 1]


def _train_transformer_single(X_tr, y_tr, X_te, seed, epochs=60):
    """Trains a single instance of tuned Transformer encoder."""
    m05 = _get_m05()
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = m05.build_best_model(t=X_tr.shape[1], f=X_tr.shape[2])

    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos
    if n_pos == 0 or n_neg == 0:
        class_weight = {0: 1.0, 1: 1.0}
    else:
        class_weight = {0: len(y_tr) / (2.0 * n_neg), 1: len(y_tr) / (2.0 * n_pos)}

    patience = 8 if epochs >= 20 else 2
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", patience=patience, restore_best_weights=True
    )

    model.fit(
        X_tr,
        y_tr.astype("float32"),
        validation_split=0.15,
        epochs=epochs,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[stop],
        verbose=0,
    )
    return model.predict(X_te, verbose=0).ravel()


@register_model("Transformer (tuned)")
def run_transformer_tuned(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """Single instance of tuned Transformer Encoder + Temporal Attention."""
    epochs = kwargs.get("epochs", 2 if kwargs.get("quick", False) else 60)
    return _train_transformer_single(X_tr, y_tr, X_te, seed, epochs=epochs)


@register_model("Seed Ensemble (5x Transformer)")
def run_seed_ensemble(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    """5-seed ensemble of tuned Transformer models."""
    n_ensemble = kwargs.get("n_ensemble", 2 if kwargs.get("quick", False) else 5)
    epochs = kwargs.get("epochs", 2 if kwargs.get("quick", False) else 60)

    member_probas = []
    for m_idx in range(n_ensemble):
        init_seed = seed * 100 + m_idx
        proba_m = _train_transformer_single(X_tr, y_tr, X_te, seed=init_seed, epochs=epochs)
        member_probas.append(proba_m)

    return np.mean(member_probas, axis=0)


# -----------------------------------------------------------------------------
# 5. Metrics Calculation
# -----------------------------------------------------------------------------
def calculate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Computes classification performance metrics at a fixed decision threshold.

    Guards against single-class groups and zero-division edge cases,
    returning NaN for undefined metrics rather than crashing.

    Threshold justification:
      Fixed at threshold=0.5 for all threshold-based metrics (F1, Precision,
      Recall, Accuracy). Tuning the threshold on out-of-fold predictions introduces
      threshold overfitting unless nested validation is employed.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    if len(y_true) == 0:
        return {
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "f1": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "accuracy": np.nan,
        }

    y_pred = (y_prob >= threshold).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    # ROC-AUC and PR-AUC require both classes to be present in ground truth
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        roc_auc = np.nan
        pr_auc = np.nan
    else:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            roc_auc = np.nan

        try:
            pr_auc = float(average_precision_score(y_true, y_prob))
        except Exception:
            pr_auc = np.nan

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
    }


def _fast_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Fast Mann-Whitney rank calculation for ROC-AUC used in bootstrap inner loops."""
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(y_prob)
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# -----------------------------------------------------------------------------
# 6. Out-of-Fold Aggregations and Bootstrap Uncertainty
# -----------------------------------------------------------------------------
def compute_metrics_per_repeat(
    oof_df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Computes pooled out-of-fold metrics for each (model, repeat) pair.
    In each repeat, every location was in the test fold exactly once.
    """
    rows = []
    models = sorted(oof_df["model"].unique())
    repeats = sorted(oof_df["repeat"].unique())

    for model in models:
        for repeat in repeats:
            sub = oof_df[(oof_df["model"] == model) & (oof_df["repeat"] == repeat)]
            if len(sub) == 0:
                continue
            metrics = calculate_metrics(sub["y_true"].values, sub["y_prob"].values, threshold=threshold)
            rows.append({
                "model": model,
                "repeat": repeat,
                "n_samples": len(sub),
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "f1": metrics["f1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "accuracy": metrics["accuracy"],
            })

    return pd.DataFrame(rows)


def compute_summary_table(
    oof_df: pd.DataFrame,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    """
    Computes mean +/- std across repeats and 95% bootstrap confidence intervals.

    Note on Confidence Intervals:
      Repeats share locations and are not independent. The reported 95% CI is computed
      by resampling unique LOCATIONS with replacement (cluster bootstrap across test locations).
      For each resample, the metric is computed across all repeats and averaged.
      The 2.5th and 97.5th percentiles represent the 95% CI.
      This CI captures test-set sampling uncertainty, but not full training-set variability.

    Returns:
      (summary_df, boot_results_dict)
    """
    metrics_list = ["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy"]
    per_repeat_df = compute_metrics_per_repeat(oof_df, threshold=threshold)

    models = sorted(oof_df["model"].unique())
    repeats = sorted(oof_df["repeat"].unique())

    # Map locations to indices for fast vectorized bootstrap lookup
    unique_locations = np.array(sorted(oof_df["location_id"].unique()))
    n_locations = len(unique_locations)
    loc_to_idx = {lid: i for i, lid in enumerate(unique_locations)}

    # Pre-structure prediction arrays: data_map[model][repeat] = (y_true_array, y_prob_array) aligned by location index
    data_map: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    for model in models:
        data_map[model] = {}
        for repeat in repeats:
            sub = oof_df[(oof_df["model"] == model) & (oof_df["repeat"] == repeat)]
            y_t = np.zeros(n_locations, dtype=int)
            y_p = np.zeros(n_locations, dtype=float)
            for row in sub.itertuples():
                idx = loc_to_idx[row.location_id]
                y_t[idx] = int(row.y_true)
                y_p[idx] = float(row.y_prob)
            data_map[model][repeat] = (y_t, y_p)

    rng = np.random.default_rng(base_seed)
    boot_indices = rng.choice(n_locations, size=(n_bootstraps, n_locations), replace=True)

    # Compute bootstrap metric distributions: boot_scores[model][metric] -> (n_bootstraps,)
    boot_scores: Dict[str, Dict[str, np.ndarray]] = {m: {met: np.zeros(n_bootstraps) for met in metrics_list} for m in models}

    for b in range(n_bootstraps):
        b_idx = boot_indices[b]
        for model in models:
            rep_metrics: Dict[str, List[float]] = {met: [] for met in metrics_list}
            for repeat in repeats:
                y_t_full, y_p_full = data_map[model][repeat]
                y_t_b = y_t_full[b_idx]
                y_p_b = y_p_full[b_idx]

                # Fast inner calculations
                auc_val = _fast_auc(y_t_b, y_p_b)
                if not np.isnan(auc_val):
                    rep_metrics["roc_auc"].append(auc_val)

                y_pred_b = (y_p_b >= threshold).astype(int)
                rep_metrics["f1"].append(float(f1_score(y_t_b, y_pred_b, zero_division=0)))
                rep_metrics["precision"].append(float(precision_score(y_t_b, y_pred_b, zero_division=0)))
                rep_metrics["recall"].append(float(recall_score(y_t_b, y_pred_b, zero_division=0)))
                rep_metrics["accuracy"].append(float(accuracy_score(y_t_b, y_pred_b)))

                # PR-AUC
                if len(np.unique(y_t_b)) >= 2:
                    try:
                        rep_metrics["pr_auc"].append(float(average_precision_score(y_t_b, y_p_b)))
                    except Exception:
                        pass

            for met in metrics_list:
                vals = rep_metrics[met]
                boot_scores[model][met][b] = np.mean(vals) if len(vals) > 0 else np.nan

    # Assemble summary table
    summary_rows = []
    for model in models:
        m_rep = per_repeat_df[per_repeat_df["model"] == model]
        row: Dict[str, Any] = {"model": model}

        for met in metrics_list:
            mean_val = float(m_rep[met].mean())
            std_val = float(m_rep[met].std()) if len(m_rep) > 1 else 0.0

            boot_arr = boot_scores[model][met]
            valid_boot = boot_arr[~np.isnan(boot_arr)]
            if len(valid_boot) > 0:
                ci_lower = float(np.percentile(valid_boot, 2.5))
                ci_upper = float(np.percentile(valid_boot, 97.5))
            else:
                ci_lower, ci_upper = np.nan, np.nan

            row[f"{met}_mean"] = mean_val
            row[f"{met}_std"] = std_val
            row[f"{met}_ci_lower"] = ci_lower
            row[f"{met}_ci_upper"] = ci_upper
            row[f"{met}_display"] = f"{mean_val:.3f} +/- {std_val:.3f} [{ci_lower:.3f}, {ci_upper:.3f}]"

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, boot_scores


def compute_paired_comparisons(
    oof_df: pd.DataFrame,
    reference_model: str = "Attention Fusion",
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
    boot_scores: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> pd.DataFrame:
    """
    Computes paired comparisons against a reference model using IDENTICAL bootstrap samples.

    Note on Repeat Win/Loss/Tie Counts:
      Win/loss/tie tallies across repeated splits are reported as descriptive counts only.
      Because repeats share data points, they are not independent, and no p-values or formal
      hypothesis tests are derived from them. Statistical inference is instead provided by
      the paired bootstrap confidence interval.
    """
    if boot_scores is None:
        _, boot_scores = compute_summary_table(oof_df, n_bootstraps=n_bootstraps, base_seed=base_seed, threshold=threshold)

    per_repeat_df = compute_metrics_per_repeat(oof_df, threshold=threshold)
    models = sorted(oof_df["model"].unique())

    if reference_model not in models:
        # Fall back to first model if reference is not in models
        reference_model = models[0]

    ref_rep_auc = per_repeat_df[per_repeat_df["model"] == reference_model].set_index("repeat")["roc_auc"]
    ref_boot_auc = boot_scores[reference_model]["roc_auc"]

    rows = []
    for model in models:
        if model == reference_model:
            continue

        mod_rep_auc = per_repeat_df[per_repeat_df["model"] == model].set_index("repeat")["roc_auc"]
        mod_boot_auc = boot_scores[model]["roc_auc"]

        # Descriptive win/tie/loss across repeats
        shared_repeats = ref_rep_auc.index.intersection(mod_rep_auc.index)
        diff_repeats = ref_rep_auc.loc[shared_repeats] - mod_rep_auc.loc[shared_repeats]
        wins = int((diff_repeats > 0).sum())
        ties = int((diff_repeats == 0).sum())
        losses = int((diff_repeats < 0).sum())

        # Paired bootstrap difference (Reference minus Model) on IDENTICAL resamples
        boot_diff = ref_boot_auc - mod_boot_auc
        valid_diff = boot_diff[~np.isnan(boot_diff)]

        if len(valid_diff) > 0:
            mean_diff = float(np.mean(valid_diff))
            ci_lower = float(np.percentile(valid_diff, 2.5))
            ci_upper = float(np.percentile(valid_diff, 97.5))
            frac_ref_better = float(np.mean(valid_diff > 0))
        else:
            mean_diff, ci_lower, ci_upper, frac_ref_better = np.nan, np.nan, np.nan, np.nan

        rows.append({
            "reference_model": reference_model,
            "compared_model": model,
            "metric": "roc_auc",
            "mean_diff (ref - model)": mean_diff,
            "ci_95_lower": ci_lower,
            "ci_95_upper": ci_upper,
            "prob_ref_superior (P(A > B))": frac_ref_better,
            "repeats_record (W-T-L)": f"{wins}-{ties}-{losses}",
            "summary_display": f"{mean_diff:+.3f} [{ci_lower:+.3f}, {ci_upper:+.3f}]",
        })

    return pd.DataFrame(rows)


def compute_breakdowns(
    oof_df: pd.DataFrame,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes performance breakdowns by geographic Country and Land-Cover Class.

    By Country:
      Reports ROC-AUC, F1, n_mining, and n_nonmining per (model, country).
      ROC-AUC is NaN if a country has only one class present.

    By Land-Cover:
      Land-cover annotations exist strictly for negative (non-mining) sites.
      Reports Specificity (fraction of non-mining predicted as 0) per land-cover class.
      Reports Mining Recall (fraction of mining sites predicted as 1) as a separate group.
    """
    models = sorted(oof_df["model"].unique())
    repeats = sorted(oof_df["repeat"].unique())

    # 1. Breakdown by Country
    country_rows = []
    countries = sorted([c for c in oof_df["country"].unique() if pd.notna(c) and str(c) != "nan"])

    for model in models:
        for country in countries:
            sub = oof_df[(oof_df["model"] == model) & (oof_df["country"] == country)]
            if len(sub) == 0:
                continue

            unique_locs = sub.drop_duplicates(subset=["location_id"])
            n_mining = int((unique_locs["y_true"] == 1).sum())
            n_nonmining = int((unique_locs["y_true"] == 0).sum())

            rep_aucs = []
            rep_f1s = []

            for r in repeats:
                sub_r = sub[sub["repeat"] == r]
                if len(sub_r) == 0:
                    continue
                metrics = calculate_metrics(sub_r["y_true"].values, sub_r["y_prob"].values, threshold=threshold)
                if not np.isnan(metrics["roc_auc"]):
                    rep_aucs.append(metrics["roc_auc"])
                rep_f1s.append(metrics["f1"])

            country_rows.append({
                "model": model,
                "country": country,
                "n_mining": n_mining,
                "n_nonmining": n_nonmining,
                "roc_auc_mean": float(np.mean(rep_aucs)) if rep_aucs else np.nan,
                "f1_mean": float(np.mean(rep_f1s)) if rep_f1s else np.nan,
            })

    country_df = pd.DataFrame(country_rows)

    # 2. Breakdown by Land Cover Class
    lc_rows = []
    # All distinct non-empty land cover classes
    valid_lc = sorted([
        str(lc) for lc in oof_df["land_cover_class"].unique()
        if pd.notna(lc) and str(lc) not in ("nan", "None", "")
    ])

    for model in models:
        # Non-mining subgroups by land-cover
        for lc in valid_lc:
            sub_lc = oof_df[(oof_df["model"] == model) & (oof_df["land_cover_class"] == lc)]
            if len(sub_lc) == 0:
                continue
            n_locs = len(sub_lc["location_id"].unique())
            # For negatives, y_true == 0, so specificity is fraction where y_pred == 0 (y_prob < threshold)
            spec_list = []
            for r in repeats:
                sub_r = sub_lc[sub_lc["repeat"] == r]
                if len(sub_r) > 0:
                    spec_list.append(float(np.mean(sub_r["y_prob"] < threshold)))

            lc_rows.append({
                "model": model,
                "category": "Non-Mining Land Cover",
                "class_name": lc,
                "n_locations": n_locs,
                "metric_name": "Specificity",
                "metric_mean": float(np.mean(spec_list)) if spec_list else np.nan,
            })

        # Mining sites group (land_cover_class is null/empty for mining sites)
        sub_mine = oof_df[(oof_df["model"] == model) & (oof_df["y_true"] == 1)]
        if len(sub_mine) > 0:
            n_locs_mine = len(sub_mine["location_id"].unique())
            rec_list = []
            for r in repeats:
                sub_r = sub_mine[sub_mine["repeat"] == r]
                if len(sub_r) > 0:
                    rec_list.append(float(np.mean(sub_r["y_prob"] >= threshold)))

            lc_rows.append({
                "model": model,
                "category": "Mining Sites (All)",
                "class_name": "Mining",
                "n_locations": n_locs_mine,
                "metric_name": "Recall",
                "metric_mean": float(np.mean(rec_list)) if rec_list else np.nan,
            })

    lc_df = pd.DataFrame(lc_rows)
    return country_df, lc_df


# -----------------------------------------------------------------------------
# 7. Visualization
# -----------------------------------------------------------------------------
def plot_auc_with_ci(
    summary_df: pd.DataFrame,
    output_path: str,
):
    """Generates a clean horizontal bar plot with 95% bootstrap error bars, sorted by ROC-AUC."""
    import matplotlib.pyplot as plt

    df_sorted = summary_df.sort_values(by="roc_auc_mean", ascending=True).copy()
    models = df_sorted["model"].values
    means = df_sorted["roc_auc_mean"].values
    ci_lowers = df_sorted["roc_auc_ci_lower"].values
    ci_uppers = df_sorted["roc_auc_ci_upper"].values

    err_low = means - ci_lowers
    err_high = ci_uppers - means
    xerr = np.array([err_low, err_high])

    fig, ax = plt.subplots(figsize=(10, max(5, len(models) * 0.6)))
    y_pos = np.arange(len(models))

    ax.errorbar(
        means,
        y_pos,
        xerr=xerr,
        fmt="o",
        color="#1f77b4",
        ecolor="#4682b4",
        elinewidth=2.5,
        capsize=5,
        capthick=2,
        markersize=7,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=10, fontweight="medium")
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.7, label="Chance level (0.50)")
    ax.set_xlabel("Out-of-Fold ROC-AUC (Mean with 95% Bootstrap CI)", fontsize=11, fontweight="bold")
    ax.set_title("Model Comparison: Out-of-Fold ROC-AUC Across Repeated Splits", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 8. Rebuild All Outputs from Existing OOF File
# -----------------------------------------------------------------------------
def rebuild_all_outputs(
    oof_path: str,
    output_dir: str,
    reference_model: str = "Attention Fusion",
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
    run_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rebuilds all Stage 1 evaluation artifacts directly from an existing oof_predictions.csv.
    Satisfies Requirement 4.5: OOF predictions are the single source of truth.
    """
    if not os.path.exists(oof_path):
        raise FileNotFoundError(f"OOF predictions file not found at {oof_path}")

    os.makedirs(output_dir, exist_ok=True)
    oof_df = pd.read_csv(oof_path)

    # 1. Metrics per repeat
    per_repeat_df = compute_metrics_per_repeat(oof_df, threshold=threshold)
    per_repeat_path = os.path.join(output_dir, "metrics_per_repeat.csv")
    per_repeat_df.to_csv(per_repeat_path, index=False)

    # 2. Summary table with bootstrap 95% CI
    summary_df, boot_scores = compute_summary_table(
        oof_df, n_bootstraps=n_bootstraps, base_seed=base_seed, threshold=threshold
    )
    summary_path = os.path.join(output_dir, "summary_table.csv")
    summary_df.to_csv(summary_path, index=False)

    # 3. Paired comparisons against reference model
    paired_df = compute_paired_comparisons(
        oof_df, reference_model=reference_model, n_bootstraps=n_bootstraps,
        base_seed=base_seed, threshold=threshold, boot_scores=boot_scores
    )
    paired_path = os.path.join(output_dir, "paired_comparisons.csv")
    paired_df.to_csv(paired_path, index=False)

    # 4. Breakdowns
    country_df, lc_df = compute_breakdowns(oof_df, threshold=threshold)
    country_path = os.path.join(output_dir, "breakdown_country.csv")
    country_df.to_csv(country_path, index=False)

    lc_path = os.path.join(output_dir, "breakdown_landcover.csv")
    lc_df.to_csv(lc_path, index=False)

    # 5. Plot
    plot_path = os.path.join(output_dir, "auc_with_ci.png")
    plot_auc_with_ci(summary_df, plot_path)

    # 6. Save or update run_config.json if config was provided
    if run_config is not None:
        import json
        config_path = os.path.join(output_dir, "run_config.json")
        with open(config_path, "w") as f:
            json.dump(run_config, f, indent=2)

    return {
        "per_repeat": per_repeat_df,
        "summary": summary_df,
        "paired": paired_df,
        "breakdown_country": country_df,
        "breakdown_landcover": lc_df,
    }

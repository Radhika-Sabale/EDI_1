"""
Shared helpers for the final (deployable) model: train on all eligible sites, save, load, predict.

Used by:
  13_train_final_model.py     - trains and saves the final model
  14_evaluate_frozen_test.py  - one-time evaluation on the 168 frozen test sites
  15_demo_predict.py          - demo: model verdict + simulated lease-registry check

Training mirrors eval_models.fit_and_predict_config() exactly (same scaling, same
handcrafted features, same class weights, same 15% stratified early-stopping slice),
so the saved model is the same recipe that Stages 1-7 evaluated, just fitted once on
all eligible (non-frozen) sites instead of inside CV folds.
"""
import datetime as _dt
import glob
import hashlib
import json
import os
import warnings
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import eval_models as em
from eval_protocol import load_dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "Data"))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
FINAL_ROOT = os.path.join(SCRIPT_DIR, "final_model")
DEFAULT_FROZEN = os.path.join(DATA_DIR, "audit", "frozen_test_ids.txt")


# -----------------------------------------------------------------------------
# Locating Stage 4 outputs (newest REAL run, never smoke_/_ folders)
# -----------------------------------------------------------------------------
def find_latest_stage4_file(filename: str) -> Optional[str]:
    """Newest Stage 4 file by modification time, skipping smoke_* and _* folders."""
    root = os.path.join(RESULTS_DIR, "stage4")
    hits = []
    for path in glob.glob(os.path.join(root, "*", filename)):
        folder = os.path.basename(os.path.dirname(path))
        if folder.startswith("smoke_") or folder.startswith("_"):
            continue
        hits.append(path)
    return max(hits, key=os.path.getmtime) if hits else None


def slugify(name: str) -> str:
    keep = "".join(c.lower() if c.isalnum() else "_" for c in name)
    while "__" in keep:
        keep = keep.replace("__", "_")
    return keep.strip("_")


def read_ids(path: str) -> List[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def _fit_sklearn(family: str, cfg: Dict[str, Any], X_hc: np.ndarray, y: np.ndarray, seed: int):
    if family == "LR (Handcrafted)":
        kw = {
            "C": float(cfg.get("C", 1.0)),
            "penalty": cfg.get("penalty", "l2"),
            "solver": "saga",
            "class_weight": cfg.get("class_weight", "balanced"),
            "max_iter": 5000,
            "random_state": seed,
        }
        if kw["penalty"] == "elasticnet":
            kw["l1_ratio"] = float(cfg.get("l1_ratio", 0.5))
        clf = LogisticRegression(**kw)
    elif family == "RF (Handcrafted)":
        clf = RandomForestClassifier(
            n_estimators=int(cfg.get("n_estimators", 300)),
            max_depth=cfg.get("max_depth", None),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
            max_features=cfg.get("max_features", "sqrt"),
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=seed,
            n_jobs=-1,
        )
    elif family == "GBM (Handcrafted)":
        clf = HistGradientBoostingClassifier(
            learning_rate=float(cfg.get("learning_rate", 0.1)),
            max_depth=cfg.get("max_depth", None),
            max_leaf_nodes=int(cfg.get("max_leaf_nodes", 31)),
            l2_regularization=float(cfg.get("l2_regularization", 0.0)),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 20)),
            max_iter=100,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported tabular family: {family}")
    return clf.fit(X_hc, y)


def train_final_model(
    family: str,
    config: Dict[str, Any],
    exclude_ids_file: str,
    out_dir: str,
    n_seeds: int,
    base_seed: int = 42,
    epochs: int = 60,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if family not in em.FAMILY_META or family == "Dummy (prior)":
        raise ValueError(f"Cannot deploy family '{family}'.")
    meta = em.FAMILY_META[family]
    cfg = em.normalize_config(family, config)

    ds = load_dataset(exclude_ids_file=exclude_ids_file)
    X, y = ds["X"], ds["y"].astype(int)
    ids = [str(i) for i in ds["location_ids"]]
    fnames = list(ds["feature_names"])

    frozen = set(read_ids(exclude_ids_file))
    leak = frozen.intersection(ids)
    if leak:
        raise RuntimeError(f"{len(leak)} frozen test IDs are in the training set. Aborting.")

    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "model_seed*")):
        os.remove(old)

    # Handcrafted branch (LR/RF/GBM and hybrids): computed from UNSCALED sequences
    hc_scaler = None
    if (not meta["is_neural"]) or meta["is_hybrid"]:
        hc_raw, hc_names = em.extract_handcrafted_safe(X, feature_names=fnames)
        hc_scaler = StandardScaler().fit(hc_raw)
        hc = hc_scaler.transform(hc_raw).astype("float32")
        joblib.dump(hc_scaler, os.path.join(out_dir, "hc_scaler.joblib"))

    # Sequence branch (neural): one scaler across all timesteps, fitted on training sites only
    if meta["is_neural"]:
        f = X.shape[2]
        seq_scaler = StandardScaler().fit(X.reshape(-1, f))
        Xs = seq_scaler.transform(X.reshape(-1, f)).reshape(X.shape).astype("float32")
        np.savez(os.path.join(out_dir, "seq_scaler.npz"), mean=seq_scaler.mean_, scale=seq_scaler.scale_)

    seeds = [base_seed + i for i in range(n_seeds)]
    epochs_run = []
    for seed in seeds:
        if not meta["is_neural"]:
            clf = _fit_sklearn(family, cfg, hc, y, seed)
            joblib.dump(clf, os.path.join(out_dir, f"model_seed{seed}.joblib"))
            continue

        em.keras.backend.clear_session()
        em.keras.utils.set_random_seed(int(seed))
        model = em.build_neural_model_from_config(
            family, cfg, t=X.shape[1], f=X.shape[2], n_hc=hc.shape[1] if meta["is_hybrid"] else 22
        )
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        class_weight = {0: len(y) / (2.0 * n_neg), 1: len(y) / (2.0 * n_pos)}
        order = em._stratified_val_tail_order(y, seed=seed, val_frac=0.15)
        x_fit = [Xs[order], hc[order]] if meta["is_hybrid"] else Xs[order]
        stop = em.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=8 if epochs >= 20 else 2, restore_best_weights=True
        )
        hist = model.fit(
            x_fit, y[order].astype("float32"),
            validation_split=0.15, epochs=epochs,
            batch_size=int(cfg.get("batch_size", 32)),
            class_weight=class_weight, callbacks=[stop], verbose=0,
        )
        epochs_run.append(len(hist.history["loss"]))
        model.save_weights(os.path.join(out_dir, f"model_seed{seed}.weights.h5"))
        print(f"  seed {seed}: trained {epochs_run[-1]} epochs")

    with open(os.path.join(out_dir, "train_ids.txt"), "w") as fh:
        fh.write("\n".join(ids) + "\n")

    card = {
        "family": family,
        "hyperparameters": cfg,
        "is_neural": bool(meta["is_neural"]),
        "is_hybrid": bool(meta["is_hybrid"]),
        "exposes_attention": bool(meta["exposes_attention"]),
        "feature_names": fnames,
        "timesteps": int(X.shape[1]),
        "n_features": int(X.shape[2]),
        "n_handcrafted": int(hc.shape[1]) if hc_scaler is not None else 0,
        "seeds": seeds,
        "epochs_max": epochs if meta["is_neural"] else None,
        "epochs_run": epochs_run or None,
        "threshold": 0.5,
        "n_train": int(len(y)),
        "n_train_mining": int((y == 1).sum()),
        "n_train_non_mining": int((y == 0).sum()),
        "train_countries": {c: int(n) for c, n in zip(*np.unique(ds["countries"], return_counts=True))},
        "frozen_test_ids_file": os.path.relpath(exclude_ids_file, SCRIPT_DIR),
        "frozen_test_ids_sha256": sha256_file(exclude_ids_file),
        "features_sequences_sha256": ds.get("file_hash"),
        "created_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "provenance": provenance or {},
    }
    with open(os.path.join(out_dir, "model_card.json"), "w") as fh:
        json.dump(card, fh, indent=2, default=str)
    return card


# -----------------------------------------------------------------------------
# Loading & prediction
# -----------------------------------------------------------------------------
def load_final_model(model_dir: str) -> Dict[str, Any]:
    with open(os.path.join(model_dir, "model_card.json")) as fh:
        card = json.load(fh)
    bundle: Dict[str, Any] = {"card": card, "dir": model_dir, "models": []}

    hc_path = os.path.join(model_dir, "hc_scaler.joblib")
    bundle["hc_scaler"] = joblib.load(hc_path) if os.path.exists(hc_path) else None
    if card["is_neural"]:
        s = np.load(os.path.join(model_dir, "seq_scaler.npz"))
        bundle["seq_mean"], bundle["seq_scale"] = s["mean"], s["scale"]

    for seed in card["seeds"]:
        if not card["is_neural"]:
            bundle["models"].append(joblib.load(os.path.join(model_dir, f"model_seed{seed}.joblib")))
            continue
        model = em.build_neural_model_from_config(
            card["family"], card["hyperparameters"],
            t=card["timesteps"], f=card["n_features"], n_hc=card["n_handcrafted"] or 22,
        )
        with warnings.catch_warnings():
            # Optimizer state is not needed for inference; Keras warns that it is skipped.
            warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
            model.load_weights(os.path.join(model_dir, f"model_seed{seed}.weights.h5"))
        bundle["models"].append(model)
    return bundle


def predict(bundle: Dict[str, Any], X_unscaled: np.ndarray, with_attention: bool = False):
    """Mean probability across seeds; optionally mean per-month attention weights (N, T)."""
    card = bundle["card"]
    X_unscaled = np.asarray(X_unscaled, dtype="float32")
    hc = None
    if bundle["hc_scaler"] is not None:
        hc_raw, _ = em.extract_handcrafted_safe(X_unscaled, feature_names=card["feature_names"])
        hc = bundle["hc_scaler"].transform(hc_raw).astype("float32")

    if not card["is_neural"]:
        probs = np.mean([m.predict_proba(hc)[:, 1] for m in bundle["models"]], axis=0)
        return (probs, None) if with_attention else probs

    f = X_unscaled.shape[2]
    Xs = ((X_unscaled.reshape(-1, f) - bundle["seq_mean"]) / bundle["seq_scale"]).reshape(X_unscaled.shape)
    Xs = Xs.astype("float32")
    x_in = [Xs, hc] if card["is_hybrid"] else Xs

    all_p, all_w = [], []
    for model in bundle["models"]:
        if with_attention and card["exposes_attention"]:
            p, w = em.get_attention(model, x_in)
            all_p.append(p.ravel())
            all_w.append(w)
        else:
            all_p.append(model.predict(x_in, verbose=0).ravel())
    probs = np.mean(all_p, axis=0).astype("float32")
    if not with_attention:
        return probs
    return probs, (np.mean(all_w, axis=0) if all_w else None)

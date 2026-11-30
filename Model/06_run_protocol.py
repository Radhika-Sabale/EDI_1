"""
Model/06_run_protocol.py
------------------------
Command-line execution runner for Stage 1 evaluation protocol.

Usage examples:
  Smoke test (fast 1-repeat 3-fold test):
    python Model/06_run_protocol.py --quick --models "Logistic Regression,Dummy (prior)"

  Full benchmark evaluation:
    python Model/06_run_protocol.py --n_repeats 5 --n_splits 5

  Rebuild all tables/plots from existing out-of-fold predictions:
    python Model/06_run_protocol.py --from_oof Model/results/stage1/<run_id>/oof_predictions.csv

Why this runner exists:
This runner coordinates the end-to-end evaluation:
1. Loads raw unscaled data and merges location metadata.
2. Applies repeated stratified k-fold cross-validation with automatic stratification fallback.
3. Performs leak-free standardization strictly inside each fold.
4. Executes model inference with unique deterministic seeds per (repeat, fold).
5. Persists out-of-fold predictions incrementally for complete crash resilience.
6. Computes metrics, bootstrap 95% confidence intervals, paired comparisons, and breakdowns.
7. Saves all tabular artifacts and visualization plots into a timestamped run folder.
"""

import argparse
from datetime import datetime
import json
import os
import platform
import sys
import time
from typing import List, Optional

# Set sandbox-safe environment variables BEFORE importing tensorflow/keras
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".keras_temp")
    )
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
tf.get_logger().setLevel("ERROR")

# Resolve script paths relative to this file
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")
RESULTS_ROOT = os.path.join(SCRIPT_DIR, "results", "stage1")

# Import the evaluation protocol library
from eval_protocol import (
    MODEL_REGISTRY,
    _get_m03,
    compute_breakdowns,
    compute_metrics_per_repeat,
    compute_paired_comparisons,
    compute_summary_table,
    load_dataset,
    plot_auc_with_ci,
    rebuild_all_outputs,
    repeated_stratified_kfold,
    rescale_features,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Stage 1 leak-free satellite time-series evaluation protocol."
    )
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated list of models to evaluate (default: all registered models).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick smoke test mode: 1 repeat of 3 folds and minimal epochs.",
    )
    parser.add_argument(
        "--n_repeats",
        type=int,
        default=5,
        help="Number of evaluation repeats (default: 5; overridden to 1 if --quick).",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="Number of k-fold splits per repeat (default: 5; overridden to 3 if --quick).",
    )
    parser.add_argument(
        "--base_seed",
        type=int,
        default=42,
        help="Base random seed for determinism (default: 42).",
    )
    parser.add_argument(
        "--exclude_ids_file",
        type=str,
        default=None,
        help="Optional path to file listing location_ids to exclude before CV.",
    )
    parser.add_argument(
        "--from_oof",
        type=str,
        default=None,
        help="Rebuild all tables and plots from an existing oof_predictions.csv without retraining.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Custom run folder name under Model/results/stage1/ (default: timestamp).",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="Attention Fusion",
        help="Reference model name for paired difference comparisons (default: 'Attention Fusion').",
    )
    parser.add_argument(
        "--n_bootstraps",
        type=int,
        default=2000,
        help="Number of bootstrap resamples for confidence intervals (default: 2000).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fixed probability threshold for classification metrics (default: 0.5).",
    )
    return parser.parse_args()


def resolve_models(model_arg: str) -> List[str]:
    """Resolves and validates requested models against MODEL_REGISTRY."""
    if model_arg.lower() in ("all", "*", ""):
        return list(MODEL_REGISTRY.keys())

    requested = [m.strip() for m in model_arg.split(",") if m.strip()]
    valid_models = []
    available = {k.lower(): k for k in MODEL_REGISTRY.keys()}

    for req in requested:
        if req in MODEL_REGISTRY:
            valid_models.append(req)
        elif req.lower() in available:
            valid_models.append(available[req.lower()])
        else:
            print(f"[Warning] Unknown model '{req}'. Available models: {list(MODEL_REGISTRY.keys())}")

    if not valid_models:
        raise ValueError(f"No valid models selected from '{model_arg}'. Available: {list(MODEL_REGISTRY.keys())}")

    return valid_models


def main():
    args = parse_args()

    # -------------------------------------------------------------------------
    # Rebuild Mode: Recompute all outputs from existing OOF file
    # -------------------------------------------------------------------------
    if args.from_oof is not None:
        oof_path = os.path.abspath(args.from_oof)
        if not os.path.exists(oof_path):
            print(f"Error: Specified OOF file not found at {oof_path}")
            sys.exit(1)

        output_dir = os.path.dirname(oof_path)
        if args.run_name:
            output_dir = os.path.join(RESULTS_ROOT, args.run_name)

        print(f"\n[Rebuild Mode] Recomputing all metrics, tables, and plots from: {oof_path}")
        print(f"[Rebuild Mode] Destination folder: {output_dir}")

        outputs = rebuild_all_outputs(
            oof_path=oof_path,
            output_dir=output_dir,
            reference_model=args.reference,
            n_bootstraps=args.n_bootstraps,
            base_seed=args.base_seed,
            threshold=args.threshold,
        )

        print("\n" + "=" * 90)
        print("SUMMARY TABLE (Out-of-Fold Performance with 95% Bootstrap CI)")
        print("=" * 90)
        disp_cols = ["model", "roc_auc_display", "pr_auc_display", "f1_display", "recall_display", "accuracy_display"]
        existing_cols = [c for c in disp_cols if c in outputs["summary"].columns]
        print(outputs["summary"][existing_cols].to_string(index=False))
        print("=" * 90)
        print(f"All artifacts updated successfully in {output_dir}\n")
        return

    # -------------------------------------------------------------------------
    # Setup Run Configuration & Destination
    # -------------------------------------------------------------------------
    n_repeats = 1 if args.quick else args.n_repeats
    n_splits = 3 if args.quick else args.n_splits

    models_to_run = resolve_models(args.models)

    run_id = args.run_name if args.run_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_ROOT, run_id)
    os.makedirs(run_dir, exist_ok=True)
    oof_csv_path = os.path.join(run_dir, "oof_predictions.csv")

    print("\n" + "=" * 90)
    print("STAGE 1 EVALUATION PROTOCOL (LEAK-FREE)")
    print("=" * 90)
    print(f"Run ID:            {run_id}")
    print(f"Output Directory:  {run_dir}")
    print(f"Quick Mode:        {args.quick}")
    print(f"Repeats x Folds:   {n_repeats} repeats x {n_splits} folds")
    print(f"Base Random Seed:  {args.base_seed}")
    print(f"Models ({len(models_to_run)}):       {', '.join(models_to_run)}")
    print(f"Reference Model:   {args.reference}")
    print(f"Bootstrap N:       {args.n_bootstraps}")

    # -------------------------------------------------------------------------
    # Load Dataset
    # -------------------------------------------------------------------------
    print("\n[1/4] Loading dataset and verifying metadata...")
    dataset = load_dataset(exclude_ids_file=args.exclude_ids_file)
    X = dataset["X"]
    y = dataset["y"]
    location_ids = dataset["location_ids"]
    countries = dataset["countries"]
    land_cover_classes = dataset["land_cover_classes"]
    batches = dataset["batches"]
    n_locations = len(y)

    print(f"  Locations:       {n_locations}")
    print(f"  Sequence Shape:  {X.shape[1]} timesteps x {X.shape[2]} channels")
    print(f"  Class Balance:   Mining={int(y.sum())} ({y.mean():.1%}), Non-mining={int((y == 0).sum())} ({(1-y.mean()):.1%})")
    print(f"  Countries ({len(np.unique(countries))}):   {', '.join(sorted(np.unique(countries)))}")

    # Pre-extract unscaled handcrafted features once (per-location operation, zero leakage across locations)
    m03 = _get_m03()
    print("  Extracting handcrafted domain summary features per location (unscaled)...")
    X_hc_all, _ = m03.extract_handcrafted_features(X)

    # Combined strata for repeated stratified k-fold
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    # Calculate and print estimated model fits
    total_fits = len(models_to_run) * n_repeats * n_splits
    print(f"\n[2/4] Estimated model fits: {total_fits} fits ({len(models_to_run)} models x {n_repeats} repeats x {n_splits} folds)")

    # Resume handling: inspect existing oof_predictions.csv
    done_keys = set()
    if os.path.exists(oof_csv_path):
        try:
            existing_oof = pd.read_csv(oof_csv_path)
            done_keys = set(zip(existing_oof["model"], existing_oof["repeat"], existing_oof["fold"]))
            print(f"  Found existing OOF predictions at {oof_csv_path} with {len(existing_oof)} rows.")
            print(f"  Resuming: {len(done_keys)} (model, repeat, fold) combinations already completed.")
        except Exception as e:
            print(f"  [Warning] Could not parse existing OOF file: {e}. Starting fresh.")
            done_keys = set()

    # -------------------------------------------------------------------------
    # Cross-Validation Inference Loop
    # -------------------------------------------------------------------------
    print("\n[3/4] Running out-of-fold cross-validation...")
    start_time = time.time()
    fits_completed = len(done_keys)

    for repeat_idx, fold_idx, tr_idx, te_idx in repeated_stratified_kfold(
        y=y, strata=strata, n_splits=n_splits, n_repeats=n_repeats, base_seed=args.base_seed
    ):
        # 1. Leak-free sequence feature standardization
        X_tr, X_te, _ = rescale_features(X[tr_idx], X[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]

        # 2. Slice handcrafted features for train and test partitions
        hc_tr_raw = X_hc_all[tr_idx]
        hc_te_raw = X_hc_all[te_idx]

        fold_seed = args.base_seed + repeat_idx * 1000 + fold_idx

        for model_name in models_to_run:
            if (model_name, repeat_idx, fold_idx) in done_keys:
                continue

            model_fn = MODEL_REGISTRY[model_name]
            t_fit_start = time.time()

            try:
                y_prob = model_fn(
                    X_tr=X_tr,
                    y_tr=y_tr,
                    X_te=X_te,
                    seed=fold_seed,
                    X_tr_unscaled=X[tr_idx],
                    X_te_unscaled=X[te_idx],
                    X_hc_tr=hc_tr_raw,
                    X_hc_te=hc_te_raw,
                    quick=args.quick,
                )
            except Exception as e:
                print(f"  [ERROR] Fit failed for {model_name} (Repeat {repeat_idx+1}, Fold {fold_idx+1}): {e}")
                raise e

            y_prob = np.asarray(y_prob).ravel()

            # Record out-of-fold rows
            fold_records = []
            for i, loc_idx in enumerate(te_idx):
                fold_records.append({
                    "model": model_name,
                    "repeat": repeat_idx,
                    "fold": fold_idx,
                    "location_id": location_ids[loc_idx],
                    "y_true": int(y[loc_idx]),
                    "y_prob": float(y_prob[i]),
                    "country": str(countries[loc_idx]),
                    "land_cover_class": str(land_cover_classes[loc_idx]) if land_cover_classes[loc_idx] is not None else "",
                    "batch": str(batches[loc_idx]),
                })

            # Incremental append to oof_predictions.csv
            fold_df = pd.DataFrame(fold_records)
            write_header = not os.path.exists(oof_csv_path)
            fold_df.to_csv(oof_csv_path, mode="a", header=write_header, index=False)

            done_keys.add((model_name, repeat_idx, fold_idx))
            fits_completed += 1

            elapsed = time.time() - start_time
            fit_time = time.time() - t_fit_start
            print(
                f"  [{fits_completed:3d}/{total_fits}] {model_name:<26} "
                f"Rep {repeat_idx+1}/{n_repeats}, Fold {fold_idx+1}/{n_splits} "
                f"({len(te_idx)} test pts) - {fit_time:.1f}s (Total: {elapsed:.0f}s)"
            )

    print(f"\n[4/4] Cross-validation complete in {time.time() - start_time:.1f}s.")

    # -------------------------------------------------------------------------
    # Build provenance config
    # -------------------------------------------------------------------------
    run_config = {
        "timestamp": datetime.now().isoformat(),
        "run_id": run_id,
        "base_seed": args.base_seed,
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "n_locations": n_locations,
        "class_balance": {
            "mining": int(y.sum()),
            "non_mining": int((y == 0).sum()),
            "mining_ratio": float(y.mean()),
        },
        "countries": sorted([str(c) for c in np.unique(countries)]),
        "models": models_to_run,
        "bootstrap_settings": {
            "n_bootstraps": args.n_bootstraps,
            "seed": args.base_seed,
        },
        "features_hash": dataset["file_hash"],
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "tensorflow": tf.__version__,
        },
        "exclude_ids_file": args.exclude_ids_file,
        "quick": args.quick,
        "threshold": args.threshold,
        "reference_model": args.reference,
    }

    # -------------------------------------------------------------------------
    # Rebuild all artifacts from OOF predictions file
    # -------------------------------------------------------------------------
    print(f"Compiling summary tables, bootstrap CIs, and paired comparisons...")
    outputs = rebuild_all_outputs(
        oof_path=oof_csv_path,
        output_dir=run_dir,
        reference_model=args.reference,
        n_bootstraps=args.n_bootstraps,
        base_seed=args.base_seed,
        threshold=args.threshold,
        run_config=run_config,
    )

    # -------------------------------------------------------------------------
    # Console Reporting
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("STAGE 1 EVALUATION SUMMARY (Out-of-Fold Performance with 95% Bootstrap CI)")
    print("=" * 95)
    disp_cols = ["model", "roc_auc_display", "pr_auc_display", "f1_display", "recall_display", "accuracy_display"]
    existing_cols = [c for c in disp_cols if c in outputs["summary"].columns]
    print(outputs["summary"][existing_cols].to_string(index=False))
    print("=" * 95)

    if len(outputs["paired"]) > 0:
        print("\nPAIRED COMPARISONS (vs. Reference Model: Attention Fusion)")
        print("-" * 95)
        paired_disp = [
            "compared_model",
            "summary_display",
            "prob_ref_superior (P(A > B))",
            "repeats_record (W-T-L)",
        ]
        existing_pcols = [c for c in paired_disp if c in outputs["paired"].columns]
        print(outputs["paired"][existing_pcols].to_string(index=False))
        print("-" * 95)

    print(f"\nAll outputs successfully saved to: {run_dir}")
    print(f"  - oof_predictions.csv    (Full out-of-fold single source of truth)")
    print(f"  - metrics_per_repeat.csv (Per-repeat aggregated scores)")
    print(f"  - summary_table.csv      (Mean +/- std with 95% bootstrap CI)")
    print(f"  - paired_comparisons.csv (Bootstrap paired differences and win tallies)")
    print(f"  - breakdown_country.csv  (Per-country ROC-AUC and F1)")
    print(f"  - breakdown_landcover.csv(Land-cover specificity and mining recall)")
    print(f"  - run_config.json        (Reproducibility config and data hash)")
    print(f"  - auc_with_ci.png        (Sorted ROC-AUC horizontal error-bar plot)\n")


if __name__ == "__main__":
    main()

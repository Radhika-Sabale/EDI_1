"""
Model/08_run_cloud_stress.py
----------------------------
Command-line execution runner for Stage 3: Cloud-Resilience Stress Test.

Usage examples:
  Smoke test (fast 1-repeat, 3-fold check with RF):
    python Model/08_run_cloud_stress.py --quick --models "RF (Handcrafted)"

  Full cloud-stress experiment (5 repeats x 5 folds across all configs & levels):
    python Model/08_run_cloud_stress.py --n_repeats 5 --n_splits 5

  Rebuild all figures, tables, and summaries from an existing OOF predictions file:
    python Model/08_run_cloud_stress.py --from_oof Model/results/stage3/<run_id>/oof_predictions.csv.gz

Why this experiment exists and key design principles:
1. Simulating Realistic Optical Gap Pipeline:
   Clouds corrupt satellite imagery in real-world deployment. Rather than setting cloudy pixels
   to 0 (which would be unphysical and create extreme artificial step functions), we simulate
   cloud gaps in the raw Sentinel-2 NDVI time series, run standard linear interpolation (with
   nearest-value edge handling), and recompute derived temporal features (deltas and rolling means).
   Radar (Sentinel-1 VH) backscatter penetrates clouds and is left completely untouched.

2. Determinism and Exact Pairing:
   Every masked condition is generated using a stable cryptographic hash of
   (base_seed, pattern, k, draw, location_id). Because all models see identical corrupted
   versions of each location in each condition, paired bootstrap hypothesis testing is valid
   and directly attributes performance shifts to model architecture and sensor choice.

3. Stacked Prediction (Fit Once, Predict All Conditions):
   Retraining models per condition is unnecessary and computationally intractable.
   We fit each model once per fold, concatenate all masked test conditions into a single
   stacked test matrix, and predict in one forward pass. Scaler statistics are computed strictly
   from training data, guaranteeing zero leakage.

4. Train-Only Augmentation:
   To evaluate whether data augmentation provides cloud resilience, the 'fused_aug' model
   is trained on clean data supplemented with synthetic cloud-corrupted copies. Crucially,
   these copies are generated ONLY from the fold's training locations. No test location is ever
   seen during augmentation or scaler fitting.

5. Single Source of Truth:
   All tables, degradation curves, paired comparisons, and visualizations are produced downstream
   from a single out-of-fold predictions record (oof_predictions.csv.gz).
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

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

# Add Model/ to sys.path so we can import eval_protocol, eval_ablation, eval_cloud cleanly
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")
RESULTS_ROOT = os.path.join(SCRIPT_DIR, "results", "stage3")

from eval_protocol import (
    MODEL_REGISTRY,
    load_dataset,
    repeated_stratified_kfold,
)
from eval_cloud import (
    DEFAULT_CONFIGS,
    DEFAULT_LEVELS,
    DEFAULT_MODELS,
    DEFAULT_PATTERNS,
    build_stacked_test_conditions,
    fit_and_predict_stacked,
    generate_training_augmentation,
    rebuild_stage3_outputs,
    reconstruct_raw_gaps,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Stage 3 Cloud-Resilience Stress Test."
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS),
        help=f"Comma-separated models to evaluate (default: {','.join(DEFAULT_MODELS)}).",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default=",".join(DEFAULT_CONFIGS),
        help=f"Comma-separated configs to evaluate (default: {','.join(DEFAULT_CONFIGS)}).",
    )
    parser.add_argument(
        "--patterns",
        type=str,
        default=",".join(DEFAULT_PATTERNS),
        help=f"Comma-separated masking patterns: random, block (default: {','.join(DEFAULT_PATTERNS)}).",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default=",".join(str(k) for k in DEFAULT_LEVELS),
        help=f"Comma-separated masking levels k (default: {','.join(str(k) for k in DEFAULT_LEVELS)}).",
    )
    parser.add_argument(
        "--n_draws",
        type=int,
        default=3,
        help="Number of random draws per level for k > 0 (default: 3; k=0 always has 1 draw).",
    )
    parser.add_argument(
        "--aug_copies",
        type=int,
        default=2,
        help="Number of augmented copies per training sample for fused_aug (default: 2).",
    )
    parser.add_argument(
        "--aug_kmax",
        type=int,
        default=4,
        help="Maximum k used for training-time cloud augmentation (default: 4).",
    )
    parser.add_argument(
        "--n_repeats",
        type=int,
        default=5,
        help="Number of CV repeats (default: 5; overridden to 1 if --quick).",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="Number of folds per repeat (default: 5; overridden to 3 if --quick).",
    )
    parser.add_argument(
        "--base_seed",
        type=int,
        default=42,
        help="Base random seed for CV splits and masking (default: 42).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick smoke test mode: 1 repeat, 3 folds, levels [0, 2, 4], 1 draw, minimal epochs.",
    )
    parser.add_argument(
        "--from_oof",
        type=str,
        default=None,
        help="Rebuild all tables, plots, and summaries directly from an existing oof_predictions.csv.gz.",
    )
    parser.add_argument(
        "--exclude_ids_file",
        type=str,
        default=None,
        help="Optional text file listing location_ids to exclude before splitting.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Custom run folder name under Model/results/stage3/ (default: timestamp).",
    )
    parser.add_argument(
        "--timeseries_csv",
        type=str,
        default=os.path.join(DATA_DIR, "timeseries_data.csv"),
        help="Path to raw timeseries_data.csv.",
    )
    parser.add_argument(
        "--cleaning_report_csv",
        type=str,
        default=os.path.join(DATA_DIR, "cleaning_report.csv"),
        help="Path to cleaning_report.csv.",
    )
    parser.add_argument(
        "--features_npz",
        type=str,
        default=os.path.join(DATA_DIR, "features_sequences.npz"),
        help="Path to features_sequences.npz.",
    )
    parser.add_argument(
        "--locations_csv",
        type=str,
        default=os.path.join(DATA_DIR, "input_locations.csv"),
        help="Path to input_locations.csv.",
    )
    parser.add_argument(
        "--n_bootstraps",
        type=int,
        default=2000,
        help="Number of bootstrap iterations for CI calculation (default: 2000).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fixed classification probability threshold (default: 0.5).",
    )
    parser.add_argument(
        "--mask_sensor",
        type=str,
        default="ndvi",
        choices=["ndvi"],
        help="Sensor channel to mask (default: ndvi).",
    )
    return parser.parse_args()


def compute_file_hash(path: str) -> str:
    """Computes SHA-256 hash of a file for experiment reproducibility tracking."""
    if not os.path.exists(path):
        return "not_found"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def print_console_summary(outputs: Dict[str, Any]):
    """Prints a clear, formatted summary of Stage 3 findings to the console."""
    print("\n" + "=" * 80)
    print("STAGE 3 CLOUD-RESILIENCE STRESS TEST: EXECUTIVE SUMMARY")
    print("=" * 80)

    # 1. Robustness Summary Table
    rob_df = outputs.get("robustness")
    if rob_df is not None and len(rob_df) > 0:
        print("\n--- A & B. Robustness Summary Across Masking Levels ---")
        disp_cols = ["model", "config", "pattern", "auc_at_k0", "auc_at_k4", "auc_drop_k0_minus_k4", "retention_pct", "worst_auc_across_levels"]
        print(rob_df[disp_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 2. Paired Comparisons with Verdicts
    paired_df = outputs.get("paired")
    if paired_df is not None and len(paired_df) > 0:
        print("\n--- C. Paired Bootstrap Comparisons & Scientific Verdicts ---")
        paired_disp = ["model", "pattern", "k", "comparison", "mean_auc_diff", "ci_95_lower", "ci_95_upper", "prob_A_gt_B", "verdict"]
        print(paired_df[paired_disp].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # 3. Crossover Points
    cross_df = outputs.get("crossover")
    if cross_df is not None and len(cross_df) > 0:
        print("\n--- D. Crossover Points (k where fused_clean AUC drops below vh_clean) ---")
        print(cross_df.to_string(index=False))

    # 4. Missingness vs Label Check
    check_df = outputs.get("missingness_check")
    if check_df is not None and len(check_df) > 0:
        print("\n--- F. Real-Gap Natural Missingness vs Label Correlation ---")
        print(check_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    warning_msg = outputs.get("warning_msg")
    if warning_msg:
        print("\n" + "!" * 80)
        print(f" {warning_msg}")
        print(" Note: Natural cloud cover correlates with geographical and seasonal factors.")
        print(" If missingness correlates with mining presence, models might inadvertently")
        print(" rely on interpolation smoothness rather than genuine reflectance anomalies.")
        print("!" * 80)

    print("\n" + "=" * 80)
    print("These results are provisional if n_locations < 1000.")
    print("=" * 80 + "\n")


def main():
    args = parse_args()
    start_time = time.time()

    # Mode 1: Rebuild from existing OOF file
    if args.from_oof:
        print(f"Rebuilding Stage 3 outputs from {args.from_oof}...")
        output_dir = os.path.dirname(os.path.abspath(args.from_oof))
        outputs = rebuild_stage3_outputs(
            oof_path=args.from_oof,
            output_dir=output_dir,
            n_bootstraps=args.n_bootstraps,
            base_seed=args.base_seed,
            threshold=args.threshold,
        )
        print_console_summary(outputs)
        print(f"Rebuild completed in {time.time() - start_time:.1f}s.")
        return

    # Mode 2: Run experiment
    # Parse options
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    patterns = [p.strip() for p in args.patterns.split(",") if p.strip()]

    if args.quick:
        n_repeats = 1
        n_splits = 3
        levels = [0, 2, 4]
        n_draws = 1
        n_bootstraps = min(args.n_bootstraps, 200)
        quick_mode = True
        print("[Mode] Quick smoke test enabled (1 repeat, 3 splits, levels [0, 2, 4], 1 draw).")
    else:
        n_repeats = args.n_repeats
        n_splits = args.n_splits
        levels = [int(k.strip()) for k in args.levels.split(",") if k.strip()]
        n_draws = args.n_draws
        n_bootstraps = args.n_bootstraps
        quick_mode = False

    # Create run output directory
    run_id = args.run_name if args.run_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(RESULTS_ROOT, run_id)
    os.makedirs(output_dir, exist_ok=True)
    oof_path = os.path.join(output_dir, "oof_predictions.csv.gz")

    # Load dataset
    print(f"\nLoading dataset from {args.features_npz} and {args.locations_csv}...")
    dataset = load_dataset(
        npz_path=args.features_npz,
        csv_path=args.locations_csv,
        exclude_ids_file=args.exclude_ids_file,
    )
    X = dataset["X"]
    y = dataset["y"]
    location_ids = [str(lid) for lid in dataset["location_ids"]]
    feature_names = dataset["feature_names"]
    countries = dataset["countries"]
    land_cover_classes = dataset["land_cover_classes"]
    batches = dataset["batches"]
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])
    n_locations = len(location_ids)

    # Build metadata lookup dictionaries
    loc_country_map = dict(zip(location_ids, countries))
    loc_lc_map = dict(zip(location_ids, land_cover_classes))
    loc_batch_map = dict(zip(location_ids, batches))

    # Reconstruct raw gaps from timeseries_data.csv
    print("\nReconstructing raw gaps from timeseries_data.csv...")
    raw_ndvi, observed_mask, recon_df = reconstruct_raw_gaps(
        timeseries_csv=args.timeseries_csv,
        cleaning_report_csv=args.cleaning_report_csv,
        features_npz=args.features_npz,
    )
    # Align reconstruction rows to the loaded dataset by location_id.
    # reconstruct_raw_gaps() returns rows in features_sequences.npz order (all sites),
    # while load_dataset(exclude_ids_file=...) drops the frozen test IDs. Without this,
    # row i of raw_ndvi/observed_mask would belong to a different site than X[i].
    npz_lids = [str(x) for x in np.load(args.features_npz, allow_pickle=True)["location_ids"]]
    ds_lids = [str(x) for x in location_ids]
    if ds_lids != npz_lids:
        lid_to_row = {lid: i for i, lid in enumerate(npz_lids)}
        sel_idx = np.array([lid_to_row[lid] for lid in ds_lids], dtype=int)
        raw_ndvi = raw_ndvi[sel_idx]
        observed_mask = observed_mask[sel_idx]
        recon_df = (
            recon_df.assign(location_id=recon_df["location_id"].astype(str))
            .set_index("location_id")
            .loc[ds_lids]
            .reset_index()
        )
        print(f"Aligned reconstruction to {len(ds_lids)} dataset sites (from {len(npz_lids)} in npz).")
    recon_df.to_csv(os.path.join(output_dir, "reconstruction_report.csv"), index=False)

    # Resume handling: inspect existing OOF file
    completed_runs: Set[Tuple[str, str, int, int]] = set()
    existing_oof_df = None
    if os.path.exists(oof_path):
        try:
            existing_oof_df = pd.read_csv(oof_path, compression="gzip")
            for _, r in existing_oof_df[["model", "config", "repeat", "fold"]].drop_duplicates().iterrows():
                completed_runs.add((str(r["model"]), str(r["config"]), int(r["repeat"]), int(r["fold"])))
            print(f"[Resume] Found existing OOF file with {len(existing_oof_df)} rows. Completed combinations: {len(completed_runs)}.")
        except Exception as e:
            print(f"[Resume] Could not read existing OOF file ({e}); will start fresh.")
            existing_oof_df = None

    # Calculate workload metrics
    total_fits = len(models) * len(configs) * n_repeats * n_splits
    remaining_fits = sum(
        1 for m in models for cfg in configs for r in range(n_repeats) for f in range(n_splits)
        if (m, cfg, r, f) not in completed_runs
    )

    # Calculate number of conditions
    # For each pattern: 1 for k=0 + (len(levels > 0) * n_draws)
    # Note: build_stacked_test_conditions loops over patterns, and inside loops over levels.
    n_conditions = len(patterns) * (1 + len([k for k in levels if k > 0]) * n_draws)
    avg_test_locations = n_locations / n_splits
    stacked_rows_per_fold = int(round(avg_test_locations * n_conditions))

    print(f"\nExperiment Workload Plan:")
    print(f"  Models ({len(models)}): {', '.join(models)}")
    print(f"  Configs ({len(configs)}): {', '.join(configs)}")
    print(f"  Patterns ({len(patterns)}): {', '.join(patterns)}")
    print(f"  Levels ({len(levels)}): {levels}")
    print(f"  Conditions per test location: {n_conditions}")
    print(f"  Total planned model fits: {total_fits} (remaining: {remaining_fits})")
    print(f"  Stacked test samples per fold: ~{stacked_rows_per_fold} (evaluated in 1 batch per fit)")

    if remaining_fits == 0:
        print("[Resume] All planned fits are already complete! Proceeding to rebuild outputs.")
    else:
        # Cross-validation loop
        new_records = []

        for repeat, fold, tr_idx, te_idx in repeated_stratified_kfold(
            y=y,
            strata=strata,
            n_splits=n_splits,
            n_repeats=n_repeats,
            base_seed=args.base_seed,
        ):
            te_loc_ids = [location_ids[i] for i in te_idx]
            n_te = len(te_idx)

            # Check if all models and configs are already completed for this fold
            fold_needed = any(
                (m, cfg, repeat, fold) not in completed_runs
                for m in models
                for cfg in configs
            )
            if not fold_needed:
                continue

            fold_seed = args.base_seed + repeat * 1000 + fold * 37
            print(f"\n--- Repeat {repeat + 1}/{n_repeats}, Fold {fold + 1}/{n_splits} (Test n={n_te}) ---")

            # Build stacked test conditions once for this fold
            X_te_stacked, meta_records, _ = build_stacked_test_conditions(
                raw_ndvi=raw_ndvi,
                observed_mask=observed_mask,
                original_X=X,
                te_idx=te_idx,
                location_ids=location_ids,
                base_seed=args.base_seed,
                patterns=patterns,
                levels=levels,
                n_draws=n_draws,
            )

            # Add location metadata to test records
            for rec in meta_records:
                lid = rec["location_id"]
                loc_i = rec["loc_index"]
                rec["y_true"] = int(y[loc_i])
                rec["country"] = loc_country_map.get(lid, "")
                rec["land_cover_class"] = loc_lc_map.get(lid, "")
                rec["batch"] = loc_batch_map.get(lid, "")

            # Evaluate each configuration
            for config in configs:
                # Prepare training data: clean or augmented
                if config == "fused_aug":
                    X_tr_full, y_tr_full = generate_training_augmentation(
                        raw_ndvi=raw_ndvi,
                        observed_mask=observed_mask,
                        original_X=X,
                        y=y,
                        tr_idx=tr_idx,
                        location_ids=location_ids,
                        base_seed=args.base_seed,
                        repeat=repeat,
                        fold=fold,
                        aug_copies=args.aug_copies,
                        aug_kmax=args.aug_kmax,
                    )
                    trained_with = "aug"
                else:
                    X_tr_full = X[tr_idx]
                    y_tr_full = y[tr_idx]
                    trained_with = "clean"

                variant = "fused_derived" if "fused" in config else ("ndvi_derived" if "ndvi" in config else "vh_derived")

                for model_name in models:
                    if (model_name, config, repeat, fold) in completed_runs:
                        continue

                    t0 = time.time()
                    y_prob_stacked = fit_and_predict_stacked(
                        model_name=model_name,
                        config=config,
                        X_tr_full=X_tr_full,
                        y_tr_full=y_tr_full,
                        X_te_stacked=X_te_stacked,
                        seed=fold_seed,
                        feature_names=feature_names,
                        quick=quick_mode,
                    )
                    elapsed = time.time() - t0

                    # Round probabilities to 5 decimal places as required
                    y_prob_rounded = np.round(y_prob_stacked, 5)

                    # Create fold records
                    fold_rows = []
                    for i, rec in enumerate(meta_records):
                        fold_rows.append({
                            "model": model_name,
                            "config": config,
                            "variant": variant,
                            "trained_with": trained_with,
                            "repeat": repeat,
                            "fold": fold,
                            "location_id": rec["location_id"],
                            "pattern": rec["pattern"],
                            "k": rec["k"],
                            "draw": rec["draw"],
                            "k_eff": rec["k_eff"],
                            "total_missing_ndvi": rec["total_missing_ndvi"],
                            "y_true": rec["y_true"],
                            "y_prob": y_prob_rounded[i],
                            "country": rec["country"],
                            "land_cover_class": rec["land_cover_class"],
                            "batch": rec["batch"],
                        })

                    new_df = pd.DataFrame(fold_rows)
                    if existing_oof_df is None:
                        existing_oof_df = new_df
                    else:
                        existing_oof_df = pd.concat([existing_oof_df, new_df], ignore_index=True)

                    # Incrementally persist to disk (crash-safe)
                    existing_oof_df.to_csv(oof_path, index=False, compression="gzip")
                    completed_runs.add((model_name, config, repeat, fold))

                    print(f"  [{model_name}] {config} -> {len(fold_rows)} preds in {elapsed:.2f}s")

    # Save run configuration metadata
    pos_count = int(np.sum(y == 1))
    neg_count = int(np.sum(y == 0))
    run_config = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "base_seed": args.base_seed,
        "n_repeats": n_repeats,
        "n_splits": n_splits,
        "n_locations": n_locations,
        "class_balance": {"mining_positive": pos_count, "non_mining_negative": neg_count},
        "models": models,
        "configs": configs,
        "patterns": patterns,
        "levels": levels,
        "n_draws": n_draws,
        "aug_copies": args.aug_copies,
        "aug_kmax": args.aug_kmax,
        "n_bootstraps": n_bootstraps,
        "threshold": args.threshold,
        "quick": quick_mode,
        "mask_sensor": args.mask_sensor,
        "features_sequences_hash": compute_file_hash(args.features_npz),
        "timeseries_data_hash": compute_file_hash(args.timeseries_csv),
        "packages": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "tensorflow": tf.__version__,
        },
    }

    # Rebuild all Stage 3 deliverables from the OOF predictions file
    print(f"\nComputing all Stage 3 analytical tables, bootstrap CIs, and figures...")
    outputs = rebuild_stage3_outputs(
        oof_path=oof_path,
        output_dir=output_dir,
        reconstruction_report_df=recon_df,
        n_bootstraps=n_bootstraps,
        base_seed=args.base_seed,
        threshold=args.threshold,
        run_config=run_config,
    )

    # Print summary to console
    print_console_summary(outputs)
    print(f"Experiment finished successfully in {time.time() - start_time:.1f}s.")
    print(f"All deliverables saved in: {output_dir}")


if __name__ == "__main__":
    main()

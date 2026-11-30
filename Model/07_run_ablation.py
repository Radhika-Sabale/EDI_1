"""
Model/07_run_ablation.py
------------------------
Command-line execution runner for Stage 2 Fusion Ablation.

Usage examples:
  Smoke test (fast 1-repeat, 3-fold check on one model):
    python Model/07_run_ablation.py --quick --models "LR (Handcrafted)"

  Full 6-variant ablation benchmark (5 repeats x 5 folds):
    python Model/07_run_ablation.py --n_repeats 5 --n_splits 5

  Rebuild all tables, plots, and summaries from existing OOF file:
    python Model/07_run_ablation.py --from_oof Model/results/stage2/<run_id>/oof_predictions.csv

Why this runner exists:
This runner systematically executes the 2x3 ablation grid:
  - Sensor settings: NDVI-only, VH-only, Fused (both)
  - Derived features: Raw only, Raw + Derived
across four distinct modeling approaches (Attention Fusion, Plain LSTM, RF Handcrafted, LR Handcrafted).

It enforces leak-free scaling on the selected channels, guarantees determinism,
saves out-of-fold predictions incrementally for crash-resilience, and computes
paired bootstrap significance tests for both sensor fusion and temporal feature additions.
"""

import argparse
from datetime import datetime
import json
import os
import platform
import sys
import time
from typing import List, Optional, Set, Tuple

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

# Resolve paths relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")
RESULTS_ROOT = os.path.join(SCRIPT_DIR, "results", "stage2")

# Import evaluation libraries
from eval_protocol import (
    MODEL_REGISTRY,
    _get_m03,
    load_dataset,
    repeated_stratified_kfold,
    rescale_features,
)
from eval_ablation import (
    MODELS_STAGE2,
    VARIANTS,
    execute_ablation_model,
    rebuild_stage2_outputs,
    resolve_handcrafted_columns,
    resolve_sequence_channels,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Stage 2 Sensor Fusion & Temporal Feature Ablation Study."
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(MODELS_STAGE2),
        help="Comma-separated models to evaluate (default: Attention Fusion,Plain LSTM,RF (Handcrafted),LR (Handcrafted)).",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(VARIANTS),
        help="Comma-separated subset of the 6 variants to evaluate (default: all 6).",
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
        "--reuse_stage1_oof",
        type=str,
        default=None,
        help="Optional path to Stage 1 oof_predictions.csv to reuse fused_derived predictions.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Custom run folder name under Model/results/stage2/ (default: timestamp).",
    )
    parser.add_argument(
        "--n_bootstraps",
        type=int,
        default=2000,
        help="Number of bootstrap resamples for paired difference CIs (default: 2000).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fixed probability threshold for metrics (default: 0.5).",
    )
    return parser.parse_args()


def resolve_model_list(model_arg: str) -> List[str]:
    """Resolves and validates models against MODELS_STAGE2 and MODEL_REGISTRY."""
    if model_arg.lower() in ("all", "*", ""):
        return list(MODELS_STAGE2)

    requested = [m.strip() for m in model_arg.split(",") if m.strip()]
    valid_models = []
    available = {k.lower(): k for k in MODEL_REGISTRY.keys()}

    for req in requested:
        if req in MODEL_REGISTRY:
            valid_models.append(req)
        elif req.lower() in available:
            valid_models.append(available[req.lower()])
        else:
            print(f"[Warning] Unknown model '{req}'. Available: {list(MODEL_REGISTRY.keys())}")

    if not valid_models:
        raise ValueError(f"No valid models selected from '{model_arg}'. Available: {list(MODEL_REGISTRY.keys())}")

    return valid_models


def resolve_variant_list(variant_arg: str) -> List[str]:
    """Resolves and validates requested variants against the 6 canonical ablation variants."""
    if variant_arg.lower() in ("all", "*", ""):
        return list(VARIANTS)

    requested = [v.strip().lower() for v in variant_arg.split(",") if v.strip()]
    valid_variants = []
    canonical_map = {v.lower(): v for v in VARIANTS}

    for req in requested:
        if req in canonical_map:
            valid_variants.append(canonical_map[req])
        else:
            print(f"[Warning] Unknown variant '{req}'. Available: {VARIANTS}")

    if not valid_variants:
        raise ValueError(f"No valid variants selected from '{variant_arg}'. Available: {VARIANTS}")

    return valid_variants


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

        print(f"\n[Rebuild Mode] Recomputing Stage 2 ablation tables and plots from: {oof_path}")
        print(f"[Rebuild Mode] Destination folder: {output_dir}")

        outputs = rebuild_stage2_outputs(
            oof_path=oof_path,
            output_dir=output_dir,
            n_bootstraps=args.n_bootstraps,
            base_seed=args.base_seed,
            threshold=args.threshold,
        )

        print("\n" + "=" * 95)
        print("STAGE 2 ABLATION PIVOT (ROC-AUC Mean [95% Bootstrap CI])")
        print("=" * 95)
        print(outputs["pivot"].to_string())

        print("\n" + "=" * 95)
        print("FUSION GAIN ANALYSIS (Does Fused Optical + Radar Outperform Single Sensors?)")
        print("=" * 95)
        if len(outputs["fusion_gain"]) > 0:
            f_disp = ["model", "derived_setting", "comparison", "summary_display", "prob_fused_better", "verdict"]
            print(outputs["fusion_gain"][f_disp].to_string(index=False))
        else:
            print("  (No complete fusion comparisons available for selected variants)")

        print("\n" + "=" * 95)
        print("DERIVED FEATURE GAIN (Do Temporal Deltas/Rolling Features Improve Accuracy?)")
        print("=" * 95)
        if len(outputs["derived_gain"]) > 0:
            d_disp = ["model", "sensor_setting", "derived_variant", "raw_variant", "summary_display", "prob_derived_better", "verdict"]
            print(outputs["derived_gain"][d_disp].to_string(index=False))
        else:
            print("  (No complete derived vs raw comparisons available for selected variants)")
        print("=" * 95)
        print("These results are provisional if n_locations < 1000.\n")
        return

    # -------------------------------------------------------------------------
    # Setup Run Configuration & Destination
    # -------------------------------------------------------------------------
    n_repeats = 1 if args.quick else args.n_repeats
    n_splits = 3 if args.quick else args.n_splits

    models_to_run = resolve_model_list(args.models)
    variants_to_run = resolve_variant_list(args.variants)

    run_id = args.run_name if args.run_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_ROOT, run_id)
    os.makedirs(run_dir, exist_ok=True)
    oof_csv_path = os.path.join(run_dir, "oof_predictions.csv")

    print("\n" + "=" * 95)
    print("STAGE 2: SENSOR FUSION & TEMPORAL FEATURE ABLATION")
    print("=" * 95)
    print(f"Run ID:            {run_id}")
    print(f"Output Directory:  {run_dir}")
    print(f"Quick Mode:        {args.quick}")
    print(f"Repeats x Folds:   {n_repeats} repeats x {n_splits} folds")
    print(f"Base Random Seed:  {args.base_seed}")
    print(f"Models ({len(models_to_run)}):       {', '.join(models_to_run)}")
    print(f"Variants ({len(variants_to_run)}):     {', '.join(variants_to_run)}")
    print(f"Bootstrap N:       {args.n_bootstraps}")

    # -------------------------------------------------------------------------
    # Load Dataset
    # -------------------------------------------------------------------------
    print("\n[1/4] Loading dataset and resolving variant channel definitions...")
    dataset = load_dataset(exclude_ids_file=args.exclude_ids_file)
    X = dataset["X"]
    y = dataset["y"]
    location_ids = dataset["location_ids"]
    countries = dataset["countries"]
    land_cover_classes = dataset["land_cover_classes"]
    batches = dataset["batches"]
    feature_names = dataset["feature_names"]
    n_locations = len(y)

    print(f"  Locations:       {n_locations}")
    print(f"  Sequence Shape:  {X.shape[1]} timesteps x {X.shape[2]} channels ({', '.join(feature_names)})")
    print(f"  Class Balance:   Mining={int(y.sum())} ({y.mean():.1%}), Non-mining={int((y == 0).sum())} ({(1-y.mean()):.1%})")

    # Resolve channels dynamically by name
    seq_channel_map = resolve_sequence_channels(feature_names)

    # Pre-extract full 22 handcrafted features once
    m03 = _get_m03()
    print("  Extracting full handcrafted domain features per location (unscaled)...")
    X_hc_all, feat_names_hc = m03.extract_handcrafted_features(X)
    hc_col_map = resolve_handcrafted_columns(feat_names_hc)

    # Print resolved channel definitions
    print("\n  Resolved Variant Definitions:")
    for v in variants_to_run:
        seq_chs = seq_channel_map[v]
        hc_cols = hc_col_map[v]
        print(f"    - {v:<14}: Sequence channels ({len(seq_chs)})={seq_chs} | Handcrafted feats ({len(hc_cols)})")

    # Combined strata for repeated stratified k-fold
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    # -------------------------------------------------------------------------
    # Resume and Stage 1 Reuse Handling
    # -------------------------------------------------------------------------
    done_keys: Set[Tuple[str, str, int, int]] = set()

    # Reuse Stage 1 fused_derived predictions if requested
    if args.reuse_stage1_oof is not None:
        s1_path = os.path.abspath(args.reuse_stage1_oof)
        if os.path.exists(s1_path):
            try:
                s1_df = pd.read_csv(s1_path)
                # Verify seed compatibility if run_config.json exists next to it
                s1_cfg_path = os.path.join(os.path.dirname(s1_path), "run_config.json")
                if os.path.exists(s1_cfg_path):
                    with open(s1_cfg_path, "r") as f:
                        s1_cfg = json.load(f)
                    if s1_cfg.get("base_seed") != args.base_seed:
                        print(f"  [WARNING] Stage 1 base_seed ({s1_cfg.get('base_seed')}) != current base_seed ({args.base_seed}). Cannot reuse Stage 1 OOF.")
                        s1_df = pd.DataFrame()

                if len(s1_df) > 0 and "fused_derived" in variants_to_run:
                    # Filter for matching models
                    reusable = s1_df[s1_df["model"].isin(models_to_run)].copy()
                    reusable["variant"] = "fused_derived"
                    # Filter for matching repeats and folds
                    reusable = reusable[(reusable["repeat"] < n_repeats) & (reusable["fold"] < n_splits)]

                    # Write reusable rows to OOF
                    reusable_records = reusable[[
                        "model", "variant", "repeat", "fold", "location_id",
                        "y_true", "y_prob", "country", "land_cover_class", "batch"
                    ]]
                    reusable_records.to_csv(oof_csv_path, mode="w", index=False)
                    for row in reusable_records.itertuples():
                        done_keys.add((row.model, row.variant, int(row.repeat), int(row.fold)))
                    print(f"  [Stage 1 Reuse] Successfully reused {len(reusable_records)} predictions for 'fused_derived' from {s1_path}.")
            except Exception as e:
                print(f"  [Warning] Could not reuse Stage 1 OOF file: {e}. Retraining all variants.")

    # Check for existing OOF predictions from a previous run of this script
    if os.path.exists(oof_csv_path) and len(done_keys) == 0:
        try:
            existing_oof = pd.read_csv(oof_csv_path)
            if "variant" in existing_oof.columns:
                for row in existing_oof.itertuples():
                    done_keys.add((row.model, row.variant, int(row.repeat), int(row.fold)))
                print(f"  Found existing OOF predictions with {len(existing_oof)} rows. Resuming ({len(done_keys)} completed).")
        except Exception as e:
            print(f"  [Warning] Could not parse existing OOF file: {e}. Starting fresh.")
            done_keys = set()

    total_fits = len(models_to_run) * len(variants_to_run) * n_repeats * n_splits
    remaining_fits = total_fits - len(done_keys)
    print(f"\n[2/4] Estimated model fits: {total_fits} fits ({len(models_to_run)} models x {len(variants_to_run)} variants x {n_repeats} repeats x {n_splits} folds)")
    if len(done_keys) > 0:
        print(f"      ({len(done_keys)} fits already completed, {remaining_fits} remaining to run)")

    # -------------------------------------------------------------------------
    # Cross-Validation Inference Loop
    # -------------------------------------------------------------------------
    print("\n[3/4] Running out-of-fold ablation cross-validation...")
    start_time = time.time()
    fits_completed = len(done_keys)

    for repeat_idx, fold_idx, tr_idx, te_idx in repeated_stratified_kfold(
        y=y, strata=strata, n_splits=n_splits, n_repeats=n_repeats, base_seed=args.base_seed
    ):
        fold_seed = args.base_seed + repeat_idx * 1000 + fold_idx

        for variant in variants_to_run:
            # Prepare sequence data for this variant (leak-free standardization on selected channels)
            active_channels = seq_channel_map[variant]
            ch_indices = [feature_names.index(ch) for ch in active_channels]
            X_variant = X[:, :, ch_indices]
            X_tr_seq, X_te_seq, _ = rescale_features(X_variant[tr_idx], X_variant[te_idx])
            y_tr, y_te = y[tr_idx], y[te_idx]

            for model_name in models_to_run:
                if (model_name, variant, repeat_idx, fold_idx) in done_keys:
                    continue

                t_fit_start = time.time()
                try:
                    y_prob = execute_ablation_model(
                        model_name=model_name,
                        variant=variant,
                        X_tr_seq=X_tr_seq,
                        y_tr=y_tr,
                        X_te_seq=X_te_seq,
                        seed=fold_seed,
                        X_hc_all=X_hc_all,
                        feat_names_hc=feat_names_hc,
                        tr_idx=tr_idx,
                        te_idx=te_idx,
                        quick=args.quick,
                    )
                except Exception as e:
                    print(f"  [ERROR] Fit failed for {model_name} [{variant}] (Rep {repeat_idx+1}, Fold {fold_idx+1}): {e}")
                    raise e

                y_prob = np.asarray(y_prob).ravel()

                # Record OOF predictions
                records = []
                for i, loc_idx in enumerate(te_idx):
                    records.append({
                        "model": model_name,
                        "variant": variant,
                        "repeat": repeat_idx,
                        "fold": fold_idx,
                        "location_id": location_ids[loc_idx],
                        "y_true": int(y[loc_idx]),
                        "y_prob": float(y_prob[i]),
                        "country": str(countries[loc_idx]),
                        "land_cover_class": str(land_cover_classes[loc_idx]) if land_cover_classes[loc_idx] is not None else "",
                        "batch": str(batches[loc_idx]),
                    })

                # Incremental append
                fold_df = pd.DataFrame(records)
                write_header = not os.path.exists(oof_csv_path)
                fold_df.to_csv(oof_csv_path, mode="a", header=write_header, index=False)

                done_keys.add((model_name, variant, repeat_idx, fold_idx))
                fits_completed += 1

                elapsed = time.time() - start_time
                fit_time = time.time() - t_fit_start
                print(
                    f"  [{fits_completed:3d}/{total_fits}] {model_name:<18} [{variant:<14}] "
                    f"Rep {repeat_idx+1}/{n_repeats}, Fold {fold_idx+1}/{n_splits} "
                    f"- {fit_time:.1f}s (Total: {elapsed:.0f}s)"
                )

    print(f"\n[4/4] Ablation cross-validation complete in {time.time() - start_time:.1f}s.")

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
        "models": models_to_run,
        "variants": variants_to_run,
        "variant_sequence_channels": {v: seq_channel_map[v] for v in variants_to_run},
        "variant_handcrafted_features": {v: hc_col_map[v] for v in variants_to_run},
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
        "reuse_stage1_oof": args.reuse_stage1_oof,
        "quick": args.quick,
        "threshold": args.threshold,
    }

    # -------------------------------------------------------------------------
    # Rebuild all artifacts from OOF predictions file
    # -------------------------------------------------------------------------
    print("Compiling ablation summaries, fusion gains, derived gains, and figures...")
    outputs = rebuild_stage2_outputs(
        oof_path=oof_csv_path,
        output_dir=run_dir,
        n_bootstraps=args.n_bootstraps,
        base_seed=args.base_seed,
        threshold=args.threshold,
        run_config=run_config,
    )

    # -------------------------------------------------------------------------
    # Console Reporting
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("STAGE 2 ABLATION PIVOT TABLE (ROC-AUC Mean [95% Bootstrap CI])")
    print("=" * 95)
    print(outputs["pivot"].to_string())

    print("\n" + "=" * 95)
    print("FUSION GAIN ANALYSIS (Does Fused Optical + Radar Outperform Single Sensors?)")
    print("=" * 95)
    if len(outputs["fusion_gain"]) > 0:
        f_disp = ["model", "derived_setting", "comparison", "summary_display", "prob_fused_better", "verdict"]
        print(outputs["fusion_gain"][f_disp].to_string(index=False))
    else:
        print("  (No complete fusion comparisons available for selected variants)")

    print("\n" + "=" * 95)
    print("DERIVED FEATURE GAIN (Do Temporal Deltas/Rolling Features Improve Accuracy?)")
    print("=" * 95)
    if len(outputs["derived_gain"]) > 0:
        d_disp = ["model", "sensor_setting", "derived_variant", "raw_variant", "summary_display", "prob_derived_better", "verdict"]
        print(outputs["derived_gain"][d_disp].to_string(index=False))
    else:
        print("  (No complete derived vs raw comparisons available for selected variants)")

    print("=" * 95)
    print("These results are provisional if n_locations < 1000.")

    print(f"\nAll Stage 2 artifacts successfully saved to: {run_dir}")
    print(f"  - oof_predictions.csv         (Full out-of-fold single source of truth)")
    print(f"  - ablation_summary.csv        (Long-form metrics with 95% bootstrap CIs)")
    print(f"  - ablation_pivot.csv          (Model x Variant ROC-AUC summary matrix)")
    print(f"  - fusion_gain.csv             (Paired differences & verdicts for sensor fusion)")
    print(f"  - derived_gain.csv            (Paired differences & verdicts for derived features)")
    print(f"  - sensor_complementarity.csv  (Pearson correlation and 2x2 error overlap)")
    print(f"  - ablation_by_country.csv     (Per-country ROC-AUC and descriptive best sensor)")
    print(f"  - run_config.json             (Reproducibility config and channel mappings)")
    print(f"  - ablation_auc.png            (Grouped bar chart across the 6 variants)")
    print(f"  - fusion_gain_forest.png      (Forest plot of fused vs best-single gains)\n")


if __name__ == "__main__":
    main()

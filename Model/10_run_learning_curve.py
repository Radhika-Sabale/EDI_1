"""
Model/10_run_learning_curve.py
------------------------------
Command-line execution runner for Stage 5: Learning Curves.

Tests whether the performance gap between deep/hybrid models and handcrafted tabular
models (RF/LR/GBM) shrinks, stays flat, or flips as the training set grows (25%, 50%,
75%, 100% of available training data evaluated on a FIXED test fold).

Usage examples:
  Smoke test (fast 1-repeat, 3-fold dry run with RF):
    python Model/10_run_learning_curve.py --quick --models "RF (Handcrafted)"

  Full learning-curve benchmark on full dataset:
    python Model/10_run_learning_curve.py --n_repeats 3 --n_splits 5 --n_subsample_draws 3 --best_configs Model/results/stage4/<run_id>/best_configs.json

  Rebuild all tables, interpretations, and plots from an existing OOF file:
    python Model/10_run_learning_curve.py --from_oof Model/results/stage5/<run_id>/oof_predictions.csv.gz

Why this experiment is structured this way:
1. Test Partition Invariance: In every (repeat, fold), all training fractions and all
   models are evaluated on the exact same held-out test locations.
2. Nested & Paired Subsets: Subsets (0.25 <= 0.50 <= 0.75 <= 1.00) are strictly nested,
   stratified, and shared across all models for paired bootstrap hypothesis testing.
3. Fixed Hyperparameters & Recipe: Model configs and training recipes are held constant across
   sizes (note: configs tuned on full data can be slightly sub-optimal at small sizes, and
   the 15% internal validation slice becomes small at tiny fractions; use `--config_source both`
   to measure sensitivity).
4. Pre-Registered Interpretation Rule: Conclusions (`deep leads at full size`, `gap closes`,
   `gap persists`, `gap widens`, `inconclusive`) are computed strictly by `interpret_gap()`.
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
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
tf.get_logger().setLevel("ERROR")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")
RESULTS_ROOT = os.path.join(SCRIPT_DIR, "results", "stage5")

from eval_protocol import (
    load_dataset,
    repeated_stratified_kfold,
    rescale_features,
)
from eval_models import (
    FAMILY_META,
    _stratified_val_tail_order,
    extract_handcrafted_safe,
)
from eval_curve import (
    DEFAULT_FRACTIONS,
    DEFAULT_MODELS_STAGE5,
    build_nested_subsets,
    check_subset_safeguard,
    compute_fit_seed,
    estimate_total_fits,
    rebuild_stage5_outputs,
    resolve_stage5_models,
    validate_reuse_full_oof,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Stage 5 Learning-Curve Experiment (Deep vs Handcrafted as Data Grows)."
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS_STAGE5),
        help="Comma-separated models to evaluate (default: LSTM + Attention,Plain LSTM,RF (Handcrafted)).",
    )
    parser.add_argument(
        "--config_source",
        type=str,
        default="tuned",
        choices=["tuned", "default", "both"],
        help="Whether to use tuned Stage 4 configs, default configs, or both (default: tuned).",
    )
    parser.add_argument(
        "--best_configs",
        type=str,
        default=None,
        help="Path to Stage 4 best_configs.json (default: auto-detect latest or fallback to defaults).",
    )
    parser.add_argument(
        "--fractions",
        type=str,
        default=",".join(str(f) for f in DEFAULT_FRACTIONS),
        help="Comma-separated nested training fractions in (0, 1] (default: 0.25,0.5,0.75,1.0).",
    )
    parser.add_argument(
        "--n_subsample_draws",
        type=int,
        default=3,
        help="Number of nested subsample draws for fractions < 1.0 (default: 3).",
    )
    parser.add_argument(
        "--min_train",
        type=int,
        default=40,
        help="Minimum training subset size safeguard (default: 40).",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="RF (Handcrafted)",
        help="Reference handcrafted model for gap comparison (default: RF (Handcrafted)).",
    )
    parser.add_argument(
        "--n_repeats",
        type=int,
        default=3,
        help="Number of repeated CV splits (default: 3; overridden to 1 if --quick).",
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
        help="Base random seed for CV splits and subsampling (default: 42).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick smoke test: 1 repeat, 3 folds, fractions [0.25,0.5,1.0], 1 draw, minimal epochs.",
    )
    parser.add_argument(
        "--exclude_ids_file",
        type=str,
        default=None,
        help="Optional path to file listing location_ids to exclude before splitting.",
    )
    parser.add_argument(
        "--from_oof",
        type=str,
        default=None,
        help="Rebuild all Stage 5 tables and charts from an existing oof_predictions.csv.gz.",
    )
    parser.add_argument(
        "--reuse_full_oof",
        type=str,
        default=None,
        help="Optional path to Stage 1/4 OOF CSV to reuse fraction=1.0 predictions if seeds/splits match.",
    )
    parser.add_argument(
        "--fit_power_law",
        action="store_true",
        help="Optional illustrative power-law asymptote fit (not used in interpretation).",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Custom run folder name under Model/results/stage5/ (default: timestamp).",
    )
    parser.add_argument(
        "--n_bootstraps",
        type=int,
        default=2000,
        help="Number of location-level bootstrap resamples (default: 2000; capped at 200 in --quick).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fixed probability threshold for F1/Precision/Recall (default: 0.5).",
    )
    return parser.parse_args()


def _file_sha256(path: Optional[str]) -> str:
    if not path or not os.path.exists(path):
        return "not_found"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def print_console_summary(outputs: Dict[str, Any], n_locations: int):
    """Prints formatted Stage 5 results and interpretation sentences."""
    print("\n" + "=" * 90)
    print("STAGE 5 LEARNING-CURVE ANALYSIS: EXECUTIVE SUMMARY")
    print("=" * 90)

    lc_df = outputs.get("learning_curve")
    if lc_df is not None and len(lc_df) > 0:
        print("\n--- A. Learning Curves (ROC-AUC, PR-AUC, F1 across Training Fractions) ---")
        cols = ["model", "config_source", "fraction", "n_train_mean", "n_replicates", "roc_auc_display", "pr_auc_mean", "f1_mean"]
        print(lc_df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    gap_df = outputs.get("gap_analysis")
    if gap_df is not None and len(gap_df) > 0:
        print("\n--- B. Gap Analysis D(f) = AUC(Deep) - AUC(Reference) ---")
        gcols = ["deep_model", "reference_model", "fraction", "n_train_mean", "summary_display", "prob_deep_gt_ref", "verdict"]
        print(gap_df[gcols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    tr_df = outputs.get("gap_trend")
    if tr_df is not None and len(tr_df) > 0:
        print("\n--- C. Learning-Curve Slopes per Doubling of Data & Plateau Flags ---")
        tcols = ["kind", "model", "reference_model", "slope_per_doubling", "slope_ci_lower", "slope_ci_upper", "plateau_flag"]
        print(tr_df[tcols].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    cr_df = outputs.get("crossover")
    if cr_df is not None and len(cr_df) > 0:
        print("\n--- D. Crossover Points ---")
        print(cr_df.to_string(index=False))

    in_df = outputs.get("interpretation")
    if in_df is not None and len(in_df) > 0:
        print("\n--- E. Pre-Registered Interpretation Outcomes ---")
        for _, r in in_df.iterrows():
            print(f"  * [{r['deep_model']} vs {r['reference_model']}] => {r['outcome'].upper()}")
            print(f"    {r['sentence']}")

    var_df = outputs.get("variance")
    if var_df is not None and len(var_df) > 0:
        print("\n--- F. Replicate Stability (ROC-AUC Std by Size) ---")
        vcols = ["model", "fraction", "n_train_mean", "roc_auc_std", "stability_note"]
        print(var_df[vcols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nNote on fixed hyperparameters & validation splits:")
    print("  Hyperparameters were held fixed across training fractions (no per-size re-tuning).")
    print("  At small fractions, configs tuned on full data may be slightly sub-optimal and internal")
    print("  15% Keras validation splits become small; run --config_source both to assess sensitivity.")
    print("=" * 90)
    print("These results are provisional if n_locations < 1000.")
    print(f"(Evaluated n_locations={n_locations})")
    print("=" * 90 + "\n")


def main():
    args = parse_args()
    t_start = time.time()

    # Rebuild-only path
    if args.from_oof:
        oof_abs = os.path.abspath(args.from_oof)
        if not os.path.exists(oof_abs):
            raise FileNotFoundError(f"OOF file not found: {oof_abs}")
        output_dir = os.path.join(RESULTS_ROOT, args.run_name) if args.run_name else os.path.dirname(oof_abs)
        print(f"[Rebuild Mode] Rebuilding Stage 5 deliverables from {oof_abs} into {output_dir}...")
        n_boot = min(args.n_bootstraps, 200) if args.quick else args.n_bootstraps
        outputs = rebuild_stage5_outputs(
            oof_path=oof_abs,
            output_dir=output_dir,
            reference_model=args.reference,
            n_bootstraps=n_boot,
            base_seed=args.base_seed,
            threshold=args.threshold,
            fit_power_law=args.fit_power_law,
        )
        oof_tmp = pd.read_csv(oof_abs, compression="gzip" if oof_abs.endswith(".gz") else None)
        n_locs = int(oof_tmp["location_id"].nunique())
        print_console_summary(outputs, n_locations=n_locs)
        print(f"Rebuild finished in {time.time() - t_start:.1f}s.")
        return

    # Mode Setup
    if args.quick:
        n_repeats = 1
        n_splits = 3
        fractions = [0.25, 0.5, 1.0]
        n_draws = 1
        n_bootstraps = min(args.n_bootstraps, 200)
        quick_mode = True
        print("[Quick Mode] 1 repeat, 3 folds, fractions [0.25, 0.5, 1.0], 1 draw, minimal epochs.")
    else:
        n_repeats = args.n_repeats
        n_splits = args.n_splits
        fractions = sorted(set(float(x.strip()) for x in args.fractions.split(",") if x.strip()))
        n_draws = args.n_subsample_draws
        n_bootstraps = args.n_bootstraps
        quick_mode = False

    run_id = args.run_name if args.run_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(RESULTS_ROOT, run_id)
    os.makedirs(output_dir, exist_ok=True)
    oof_path = os.path.join(output_dir, "oof_predictions.csv.gz")

    # Resolve models & config sources
    req_models = [m.strip() for m in args.models.split(",") if m.strip()]
    model_specs, resolved_best_path = resolve_stage5_models(
        requested_models=req_models,
        config_source=args.config_source,
        best_configs_path=args.best_configs,
    )

    # Load dataset (strictly honoring --exclude_ids_file)
    dataset = load_dataset(exclude_ids_file=args.exclude_ids_file)
    X = dataset["X"]
    y = dataset["y"]
    location_ids = [str(x) for x in dataset["location_ids"]]
    countries = dataset["countries"]
    land_cover_classes = dataset["land_cover_classes"]
    batches = dataset["batches"]
    feature_names = dataset["feature_names"]
    n_locations = len(y)
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    # Pre-extract UNSCALED handcrafted features once (per-location, zero cross-location leakage)
    X_hc_all, _ = extract_handcrafted_safe(X, feature_names=feature_names)

    # Optional --reuse_full_oof validation
    reused_lookup: Dict[Tuple[str, int, int, str], float] = {}
    if args.reuse_full_oof:
        reused_df = validate_reuse_full_oof(
            reuse_oof_path=args.reuse_full_oof,
            expected_base_seed=args.base_seed,
            expected_n_splits=n_splits,
            expected_n_repeats=n_repeats,
            expected_location_ids=location_ids,
        )
        if reused_df is not None:
            for row in reused_df.itertuples():
                reused_lookup[(str(row.model), int(row.repeat), int(row.fold), str(row.location_id))] = float(row.y_prob)
            print(f"[Reuse Full OOF] Validated {args.reuse_full_oof} ({len(reused_lookup)} predictions loaded for fraction=1.0).")

    # Resume handling
    done_keys: Set[Tuple[str, str, float, int, int, int]] = set()
    existing_oof_df: Optional[pd.DataFrame] = None
    if os.path.exists(oof_path):
        try:
            existing_oof_df = pd.read_csv(oof_path, compression="gzip")
            for r in existing_oof_df[["model", "config_source", "fraction", "draw", "repeat", "fold"]].drop_duplicates().itertuples():
                done_keys.add((str(r.model), str(r.config_source), round(float(r.fraction), 6), int(r.draw), int(r.repeat), int(r.fold)))
            print(f"[Resume] Found existing OOF file with {len(existing_oof_df)} rows ({len(done_keys)} completed fold tasks).")
        except Exception as e:
            print(f"[Resume Warning] Could not read {oof_path} ({e}); starting fresh.")
            existing_oof_df = None

    est_fits = estimate_total_fits(len(model_specs), n_repeats, n_splits, fractions, n_draws)
    print(f"\nExperiment Workload Plan:")
    print(f"  Locations:        {n_locations} (Mining={int(y.sum())}, Non-mining={int((y==0).sum())})")
    print(f"  Models ({len(model_specs)}):       {', '.join(s['model_label'] for s in model_specs)}")
    print(f"  Config Source:    {args.config_source} (best_configs={resolved_best_path})")
    print(f"  Fractions:        {fractions} (draws <1.0 = {n_draws}, draw at 1.0 = 1)")
    print(f"  CV Protocol:      {n_repeats} repeats x {n_splits} folds (base_seed={args.base_seed})")
    print(f"  Estimated Fits:   {est_fits}")

    # Cross-validation & nested subsampling loop
    fits_completed = 0
    for repeat_idx, fold_idx, tr_idx, te_idx in repeated_stratified_kfold(
        y=y, strata=strata, n_splits=n_splits, n_repeats=n_repeats, base_seed=args.base_seed
    ):
        # Test fold is strictly FIXED across all fractions and models
        X_te_u = X[te_idx]
        hc_te_raw = X_hc_all[te_idx]

        # Build nested subsets per draw index
        max_draws = 1 if all(abs(f - 1.0) < 1e-9 for f in fractions) else n_draws
        for draw in range(max_draws):
            active_fracs = [f for f in fractions if not (abs(f - 1.0) < 1e-9 and draw > 0)]
            if not active_fracs:
                continue

            subsets = build_nested_subsets(
                tr_idx=tr_idx,
                y=y,
                countries=countries,
                location_ids=location_ids,
                fractions=active_fracs,
                base_seed=args.base_seed,
                repeat_idx=repeat_idx,
                fold_idx=fold_idx,
                draw=draw,
            )

            for frac in active_fracs:
                sub_idx = subsets[frac]
                ok, warn_msg = check_subset_safeguard(sub_idx, y, min_train=args.min_train, min_per_class=10)
                if not ok:
                    print(f"  [Safeguard Warning] Rep {repeat_idx+1} Fold {fold_idx+1} Draw {draw} Frac {frac:.2f}: {warn_msg}")
                    continue

                n_sub = len(sub_idx)
                fit_seed = compute_fit_seed(args.base_seed, repeat_idx, fold_idx, draw, frac)

                # Fit sequence scaler STRICTLY on this training subset only
                X_sub_sc, X_te_sc, _ = rescale_features(X[sub_idx], X_te_u)
                hc_sub_raw = X_hc_all[sub_idx]
                y_sub = y[sub_idx]

                # For neural models, place a stratified 15% validation slice at the tail so Keras validation_split=0.15 is balanced
                neural_order = _stratified_val_tail_order(y_sub, seed=fit_seed, val_frac=0.15)

                for spec in model_specs:
                    m_label = spec["model_label"]
                    c_src = spec["config_source"]
                    base_m = spec["base_model"]
                    task_key = (m_label, c_src, round(float(frac), 6), draw, repeat_idx, fold_idx)
                    if task_key in done_keys:
                        continue

                    # Check --reuse_full_oof if fraction == 1.0 and config allows
                    y_prob = None
                    if abs(frac - 1.0) < 1e-9 and draw == 0 and reused_lookup:
                        reused_probs = []
                        all_found = True
                        for loc_i in te_idx:
                            rk = (m_label, repeat_idx, fold_idx, location_ids[loc_i])
                            if rk in reused_lookup:
                                reused_probs.append(reused_lookup[rk])
                            else:
                                all_found = False
                                break
                        if all_found:
                            y_prob = np.asarray(reused_probs, dtype="float32")

                    if y_prob is None:
                        is_neural = FAMILY_META.get(base_m, {}).get("is_neural", False)
                        if is_neural:
                            tr_in_sc = X_sub_sc[neural_order]
                            tr_in_u = X[sub_idx][neural_order]
                            tr_in_hc = hc_sub_raw[neural_order]
                            tr_in_y = y_sub[neural_order]
                        else:
                            tr_in_sc = X_sub_sc
                            tr_in_u = X[sub_idx]
                            tr_in_hc = hc_sub_raw
                            tr_in_y = y_sub

                        y_prob = spec["callable"](
                            X_tr=tr_in_sc,
                            y_tr=tr_in_y,
                            X_te=X_te_sc,
                            seed=fit_seed,
                            X_tr_unscaled=tr_in_u,
                            X_te_unscaled=X_te_u,
                            X_hc_tr=tr_in_hc,
                            X_hc_te=hc_te_raw,
                            feature_names=feature_names,
                            quick=quick_mode,
                        )

                    y_prob_rounded = np.round(np.asarray(y_prob).ravel(), 5)
                    fold_rows = []
                    for i, loc_idx in enumerate(te_idx):
                        lc_val = land_cover_classes[loc_idx]
                        fold_rows.append({
                            "model": m_label,
                            "config_source": c_src,
                            "fraction": float(frac),
                            "n_train": int(n_sub),
                            "draw": int(draw),
                            "repeat": int(repeat_idx),
                            "fold": int(fold_idx),
                            "location_id": location_ids[loc_idx],
                            "y_true": int(y[loc_idx]),
                            "y_prob": float(y_prob_rounded[i]),
                            "country": str(countries[loc_idx]),
                            "land_cover_class": str(lc_val) if lc_val is not None else "",
                            "batch": str(batches[loc_idx]),
                        })

                    new_df = pd.DataFrame(fold_rows)
                    existing_oof_df = new_df if existing_oof_df is None else pd.concat([existing_oof_df, new_df], ignore_index=True)
                    existing_oof_df.to_csv(oof_path, index=False, compression="gzip")
                    done_keys.add(task_key)
                    fits_completed += 1

                    if fits_completed % 5 == 0 or fits_completed == est_fits:
                        print(
                            f"  [Progress {fits_completed}/{est_fits}] {m_label} | frac={frac:.2f} (n={n_sub}) "
                            f"Rep {repeat_idx+1} Fold {fold_idx+1} Draw {draw} ({time.time() - t_start:.1f}s)"
                        )

    run_config = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "base_seed": args.base_seed,
        "n_repeats": n_repeats,
        "n_splits": n_splits,
        "n_subsample_draws": n_draws,
        "fractions": fractions,
        "min_train": args.min_train,
        "n_locations": n_locations,
        "class_balance": {"mining": int(y.sum()), "non_mining": int((y == 0).sum())},
        "models": [s["model_label"] for s in model_specs],
        "config_source": args.config_source,
        "best_configs_path": resolved_best_path,
        "best_configs_hash": _file_sha256(resolved_best_path),
        "reference_model": args.reference,
        "n_bootstraps": n_bootstraps,
        "threshold": args.threshold,
        "quick": quick_mode,
        "exclude_ids_file": args.exclude_ids_file,
        "features_hash": dataset["file_hash"],
        "packages": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "tensorflow": tf.__version__,
        },
    }

    print("\nComputing learning curves, paired gaps, slopes, and pre-registered interpretations...")
    outputs = rebuild_stage5_outputs(
        oof_path=oof_path,
        output_dir=output_dir,
        reference_model=args.reference,
        n_bootstraps=n_bootstraps,
        base_seed=args.base_seed,
        threshold=args.threshold,
        fit_power_law=args.fit_power_law,
        run_config=run_config,
    )

    print_console_summary(outputs, n_locations=n_locations)
    print(f"Stage 5 completed in {time.time() - t_start:.1f}s. Saved in: {output_dir}")


if __name__ == "__main__":
    main()

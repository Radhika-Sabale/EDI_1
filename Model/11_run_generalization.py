"""
Model/11_run_generalization.py
------------------------------
Command-line execution runner for Stage 6: Geographic Generalization (LOCO),
Error Analysis, and Blind Label-Quality Audit.

Subcommands (resumable & individually re-runnable):
  loco          : Leave-one-country-out CV (trains on N-1 countries, tests on held-out country)
  analyze       : Part A2 analyses (per-country & macro AUC, LOCO vs Random-CV gap, calibration,
                  land-cover FP matrix, hard sites, error profiles)
  review_sheet  : Part B1 blind review sheet generation (hard + random stratified control sample)
  ingest_review : Part B2 ingests completed blind sheets (kappa agreement, three-way audit,
                  noise-rate estimate + Wilson CI, optional exploratory --sensitivity exclusion)
  all           : Runs loco -> analyze -> review_sheet sequentially (never runs ingest_review)

Usage examples:
  Smoke test:
    python Model/11_run_generalization.py all --quick --models "RF (Handcrafted)" --cv_oof Model/results/stage1/quick_all_models/oof_predictions.csv

  Real full run:
    python Model/11_run_generalization.py loco
    python Model/11_run_generalization.py analyze --cv_oof Model/results/stage4/<run_id>/phase2/oof_predictions.csv
    python Model/11_run_generalization.py review_sheet
    python Model/11_run_generalization.py ingest_review --review_sheets sheet_a.csv sheet_b.csv --review_key review_key.csv --sensitivity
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
RESULTS_ROOT = os.path.join(SCRIPT_DIR, "results", "stage6")

from eval_protocol import (
    leave_one_country_out,
    load_dataset,
    rescale_features,
)
from eval_models import (
    _stratified_val_tail_order,
    extract_handcrafted_safe,
)
from eval_generalization import (
    LOCO_TUNING_CAVEAT,
    check_loco_country_eligibility,
    compute_loco_seed,
    generate_blind_review_sheet,
    ingest_review_sheets,
    rebuild_part_a_outputs,
    resolve_default_models_from_decision,
    resolve_stage6_models,
)


# -----------------------------------------------------------------------------
# Argument Parsing (common flags accepted before or after subcommands)
# -----------------------------------------------------------------------------
def _add_common_args(p: argparse.ArgumentParser, suppress_defaults: bool = False):
    kw = {"default": argparse.SUPPRESS} if suppress_defaults else {}
    p.add_argument("--models", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Comma-separated models (default: deployed + best handcrafted from decision.json + Dummy).")
    p.add_argument("--config_source", type=str, choices=["tuned", "default"],
                   **({} if suppress_defaults else {"default": "tuned"}), **kw,
                   help="Use Stage 4 tuned configs or default configs (default: tuned).")
    p.add_argument("--best_configs", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Path to Stage 4 best_configs.json.")
    p.add_argument("--decision_json", "--decision", dest="decision_json", type=str,
                   **({} if suppress_defaults else {"default": None}), **kw,
                   help="Path to Stage 4 decision.json.")
    p.add_argument("--n_seeds", type=int, **({} if suppress_defaults else {"default": 5}), **kw,
                   help="Neural seeds per held-out country (default: 5; 3 if --quick; 1 for sklearn).")
    p.add_argument("--min_country_n", type=int, **({} if suppress_defaults else {"default": 20}), **kw,
                   help="Minimum sites for a country to serve as held-out test set (default: 20).")
    p.add_argument("--base_seed", type=int, **({} if suppress_defaults else {"default": 42}), **kw)
    p.add_argument("--cv_oof", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Path to random-CV OOF CSV (Stage 1 or Stage 4 phase2) for gap & error analysis.")
    p.add_argument("--loco_oof", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Optional path to existing oof_loco.csv.gz.")
    p.add_argument("--from_oof", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Rebuild Part A outputs directly from an existing oof_loco.csv.gz.")
    p.add_argument("--run_name", type=str, **({} if suppress_defaults else {"default": None}), **kw)
    p.add_argument("--exclude_ids_file", type=str, **({} if suppress_defaults else {"default": None}), **kw)
    p.add_argument("--quick", action="store_true", **({} if suppress_defaults else {"default": False}), **kw)
    p.add_argument("--n_bootstraps", type=int, **({} if suppress_defaults else {"default": 2000}), **kw)
    p.add_argument("--threshold", type=float, **({} if suppress_defaults else {"default": 0.5}), **kw)


def _add_review_args(p: argparse.ArgumentParser, suppress_defaults: bool = False):
    kw = {"default": argparse.SUPPRESS} if suppress_defaults else {}
    p.add_argument("--n_review_hard", type=int, **({} if suppress_defaults else {"default": 60}), **kw)
    p.add_argument("--n_review_control", type=int, **({} if suppress_defaults else {"default": 40}), **kw)
    p.add_argument("--with_plots", action="store_true", **({} if suppress_defaults else {"default": False}), **kw)


def parse_args():
    root = argparse.ArgumentParser(description="Stage 6: Generalization, Error Analysis & Blind Audit.")
    _add_common_args(root, suppress_defaults=False)

    subparsers = root.add_subparsers(dest="subcommand", help="Stage 6 subcommand")

    p_loco = subparsers.add_parser("loco", help="Run Leave-One-Country-Out cross-validation")
    _add_common_args(p_loco, suppress_defaults=True)

    p_ana = subparsers.add_parser("analyze", help="Compute LOCO tables, calibration, hard sites, error profiles")
    _add_common_args(p_ana, suppress_defaults=True)

    p_rev = subparsers.add_parser("review_sheet", help="Generate blind human review sheet and answer key")
    _add_common_args(p_rev, suppress_defaults=True)
    _add_review_args(p_rev, suppress_defaults=False)

    p_ing = subparsers.add_parser("ingest_review", help="Ingest completed review sheets (agreement, noise rate)")
    _add_common_args(p_ing, suppress_defaults=True)
    p_ing.add_argument("--review_sheets", nargs="+", required=True, help="Filled CSV paths from reviewers.")
    p_ing.add_argument("--review_key", type=str, required=True, help="Path to review_key.csv.")
    p_ing.add_argument("--sensitivity", action="store_true", help="Run exploratory exclusion check.")
    p_ing.add_argument("--exclude_categories", type=str, default="label_suspect,time_mismatch")

    p_all = subparsers.add_parser("all", help="Run loco + analyze + review_sheet sequentially")
    _add_common_args(p_all, suppress_defaults=True)
    _add_review_args(p_all, suppress_defaults=False)

    args = root.parse_args()
    if args.subcommand is None:
        if args.from_oof is not None:
            args.subcommand = "analyze"
        else:
            root.print_help()
            sys.exit(1)
    return args


def _file_sha256(path: Optional[str]) -> str:
    if not path or not os.path.exists(path):
        return "not_found"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def resolve_run_dir(run_name: Optional[str], subcommand: str, explicit_oof: Optional[str] = None) -> Tuple[str, str]:
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    if run_name:
        rdir = os.path.join(RESULTS_ROOT, run_name)
        os.makedirs(rdir, exist_ok=True)
        return run_name, rdir

    if explicit_oof and os.path.exists(explicit_oof):
        rdir = os.path.dirname(os.path.abspath(explicit_oof))
        return os.path.basename(rdir), rdir

    if subcommand in ("loco", "all"):
        rid = datetime.now().strftime("%Y%m%d_%H%M%S")
        rdir = os.path.join(RESULTS_ROOT, rid)
        os.makedirs(rdir, exist_ok=True)
        return rid, rdir

    subdirs = [d for d in sorted(os.listdir(RESULTS_ROOT), reverse=True) if os.path.isdir(os.path.join(RESULTS_ROOT, d))]
    if not subdirs:
        raise FileNotFoundError(f"No Stage 6 runs found in {RESULTS_ROOT}. Run 'loco' or pass --run_name.")
    return subdirs[0], os.path.join(RESULTS_ROOT, subdirs[0])


def print_part_a_summary(outputs: Dict[str, Any]):
    print("\n" + "=" * 90)
    print("STAGE 6 PART A: GEOGRAPHIC GENERALIZATION & ERROR ANALYSIS SUMMARY")
    print("=" * 90)

    pc_df = outputs.get("per_country")
    if pc_df is not None and len(pc_df) > 0:
        print("\n--- A. LOCO Per-Country Performance (95% Stratified Bootstrap CI) ---")
        cols = ["model", "heldout_country", "n_mining", "n_nonmining", "n_train", "roc_auc_display", "f1", "precision", "recall", "specificity"]
        print(pc_df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    sum_df = outputs.get("summary")
    if sum_df is not None and len(sum_df) > 0:
        print("\n--- A (cont). Macro-Average & Pooled LOCO ROC-AUC ---")
        scols = ["model", "n_countries_used", "macro_auc_display", "pooled_roc_auc", "pooled_warning"]
        print(sum_df[scols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    gap_df = outputs.get("loco_vs_random")
    if gap_df is not None and len(gap_df) > 0:
        print("\n--- B. Generalization Gap (Random CV minus LOCO) ---")
        gcols = ["model", "country", "auc_random_cv", "auc_loco", "summary_display", "prob_random_gt_loco", "verdict"]
        print(gap_df[gcols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    cal_w = outputs.get("calibration_warnings", [])
    if cal_w:
        print("\n--- C. Calibration Threshold Warnings ---")
        for w in cal_w:
            print(f"  {w}")

    err_n = outputs.get("error_notes", [])
    if err_n:
        print("\n--- F. Error Profile Group Counts & Notices ---")
        for n in err_n:
            print(f"  {n}")

    hard_df = outputs.get("hard_sites")
    if hard_df is not None and len(hard_df) > 0:
        print("\n--- E. Top 15 Consistently Misclassified / Hard Sites ---")
        hcols = [c for c in ["location_id", "country", "land_cover_class", "label", "type", "consistent_error_score", "share_misclassified", "missing_ndvi"] if c in hard_df.columns]
        print(hard_df[hcols].head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("=" * 90)


def execute_loco(
    run_dir: str,
    run_id: str,
    dataset: Dict[str, Any],
    X_hc_all: np.ndarray,
    args,
):
    print("\n" + "=" * 90)
    print("STAGE 6 PART A1: LEAVE-ONE-COUNTRY-OUT CROSS-VALIDATION")
    print("=" * 90)

    if args.models:
        req_models = [m.strip() for m in args.models.split(",") if m.strip()]
        dec_path = args.decision_json
    else:
        req_models, dec_path = resolve_default_models_from_decision(args.decision_json)

    model_specs, best_cfg_path = resolve_stage6_models(
        requested_models=req_models,
        config_source=args.config_source,
        best_configs_path=args.best_configs,
    )

    if args.config_source == "tuned":
        print(f"  {LOCO_TUNING_CAVEAT}")

    n_seeds_neural = 3 if args.quick else args.n_seeds
    X, y = dataset["X"], dataset["y"]
    location_ids = [str(x) for x in dataset["location_ids"]]
    countries = dataset["countries"]
    land_cover_classes = dataset["land_cover_classes"]
    batches = dataset["batches"]
    feature_names = dataset["feature_names"]

    # Determine eligible held-out countries
    eligible_folds = []
    for country, tr_idx, te_idx in leave_one_country_out(countries):
        ok, warn_msg = check_loco_country_eligibility(
            countries, y, country, tr_idx, te_idx, min_country_n=args.min_country_n, min_per_class=5
        )
        if not ok:
            print(f"  [Country Safeguard] {warn_msg}")
            continue
        eligible_folds.append((country, tr_idx, te_idx))

    if not eligible_folds:
        raise RuntimeError("No countries passed eligibility criteria for LOCO evaluation.")

    total_fits = sum(
        (1 if s["is_deterministic_sklearn"] else n_seeds_neural) * len(eligible_folds)
        for s in model_specs
    )
    print(f"  Eligible test countries ({len(eligible_folds)}): {[c for c, _, _ in eligible_folds]}")
    print(f"  Models ({len(model_specs)}): {[s['model'] for s in model_specs]}")
    print(f"  Estimated LOCO fits: {total_fits} (neural seeds={n_seeds_neural}, sklearn seeds=1)")

    oof_path = os.path.join(run_dir, "oof_loco.csv.gz")
    done_keys: Set[Tuple[str, str, int, str]] = set()
    existing_df = None
    if os.path.exists(oof_path):
        try:
            existing_df = pd.read_csv(oof_path, compression="gzip")
            for r in existing_df[["model", "config_source", "seed", "heldout_country"]].drop_duplicates().itertuples():
                done_keys.add((str(r.model), str(r.config_source), int(r.seed), str(r.heldout_country)))
            print(f"  [Resume] Found {len(done_keys)} completed LOCO fits in {oof_path}.")
        except Exception as e:
            print(f"  [Resume Warning] Could not read {oof_path} ({e}); starting fresh.")
            existing_df = None

    t0 = time.time()
    fits_done = 0
    for heldout_country, tr_idx, te_idx in eligible_folds:
        # Leak-free scaling fitted STRICTLY on training countries only
        X_tr_sc, X_te_sc, _ = rescale_features(X[tr_idx], X[te_idx])
        X_tr_u, X_te_u = X[tr_idx], X[te_idx]
        hc_tr_raw, hc_te_raw = X_hc_all[tr_idx], X_hc_all[te_idx]
        y_tr = y[tr_idx]

        for spec in model_specs:
            m_name = spec["model"]
            c_src = spec["config_source"]
            seeds_count = 1 if spec["is_deterministic_sklearn"] else n_seeds_neural

            for seed_idx in range(seeds_count):
                key = (m_name, c_src, seed_idx, heldout_country)
                if key in done_keys:
                    continue

                fit_seed = compute_loco_seed(args.base_seed, seed_idx, heldout_country)
                if spec["is_neural"]:
                    order = _stratified_val_tail_order(y_tr, seed=fit_seed, val_frac=0.15)
                    tr_sc_in, tr_u_in, tr_hc_in, tr_y_in = X_tr_sc[order], X_tr_u[order], hc_tr_raw[order], y_tr[order]
                else:
                    tr_sc_in, tr_u_in, tr_hc_in, tr_y_in = X_tr_sc, X_tr_u, hc_tr_raw, y_tr

                y_prob = spec["callable"](
                    X_tr=tr_sc_in, y_tr=tr_y_in, X_te=X_te_sc, seed=fit_seed,
                    X_tr_unscaled=tr_u_in, X_te_unscaled=X_te_u,
                    X_hc_tr=tr_hc_in, X_hc_te=hc_te_raw,
                    feature_names=feature_names, quick=args.quick,
                )
                y_prob_rounded = np.round(np.asarray(y_prob).ravel(), 5)

                rows = []
                for i, loc_i in enumerate(te_idx):
                    lc_val = land_cover_classes[loc_i]
                    rows.append({
                        "model": m_name,
                        "config_source": c_src,
                        "seed": int(seed_idx),
                        "heldout_country": heldout_country,
                        "n_train": int(len(tr_idx)),
                        "location_id": location_ids[loc_i],
                        "y_true": int(y[loc_i]),
                        "y_prob": float(y_prob_rounded[i]),
                        "country": str(countries[loc_i]),
                        "land_cover_class": str(lc_val) if lc_val is not None else "",
                        "batch": str(batches[loc_i]),
                    })

                new_df = pd.DataFrame(rows)
                existing_df = new_df if existing_df is None else pd.concat([existing_df, new_df], ignore_index=True)
                existing_df.to_csv(oof_path, index=False, compression="gzip")
                done_keys.add(key)
                fits_done += 1
                print(f"  [Fit {fits_done}/{total_fits}] {m_name:<22} | heldout={heldout_country:<12} seed={seed_idx} ({time.time()-t0:.1f}s)")

    # Save run provenance config
    country_counts = {}
    for c in sorted(np.unique(countries)):
        mask = countries == c
        country_counts[str(c)] = {
            "total": int(mask.sum()),
            "mining": int((y[mask] == 1).sum()),
            "non_mining": int((y[mask] == 0).sum()),
        }

    run_config = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "base_seed": args.base_seed,
        "n_seeds_neural": n_seeds_neural,
        "min_country_n": args.min_country_n,
        "n_locations": len(y),
        "class_balance_by_country": country_counts,
        "models": [s["model"] for s in model_specs],
        "config_source": args.config_source,
        "best_configs_path": best_cfg_path,
        "decision_json_path": dec_path,
        "caveat": LOCO_TUNING_CAVEAT if args.config_source == "tuned" else "Default configs used (no country tuning optimism).",
        "n_bootstraps": 200 if args.quick else args.n_bootstraps,
        "threshold": args.threshold,
        "quick": args.quick,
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
    with open(os.path.join(run_dir, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2)
    return oof_path


def main():
    args = parse_args()
    t_total = time.time()
    subcmd = args.subcommand

    explicit_oof = args.from_oof if args.from_oof else args.loco_oof
    run_id, run_dir = resolve_run_dir(args.run_name, subcmd, explicit_oof=explicit_oof)

    # Load dataset (always read-only, strictly honoring --exclude_ids_file)
    dataset = load_dataset(exclude_ids_file=args.exclude_ids_file)
    n_locations = len(dataset["y"])
    X_hc_all, _ = extract_handcrafted_safe(dataset["X"], feature_names=dataset["feature_names"])

    loco_oof_path = explicit_oof if explicit_oof else os.path.join(run_dir, "oof_loco.csv.gz")
    n_boot = min(args.n_bootstraps, 200) if args.quick else args.n_bootstraps

    if subcmd in ("loco", "all") and not args.from_oof:
        loco_oof_path = execute_loco(run_dir, run_id, dataset, X_hc_all, args)

    if subcmd in ("analyze", "all") or args.from_oof:
        rc_path = os.path.join(run_dir, "run_config.json")
        rc_existing = None
        if os.path.exists(rc_path):
            with open(rc_path, "r") as f:
                rc_existing = json.load(f)
        outputs = rebuild_part_a_outputs(
            loco_oof_path=loco_oof_path,
            output_dir=run_dir,
            dataset=dataset,
            cv_oof_path=args.cv_oof,
            n_bootstraps=n_boot,
            base_seed=args.base_seed,
            threshold=args.threshold,
            run_config=rc_existing,
        )
        print_part_a_summary(outputs)

    if subcmd in ("review_sheet", "all") and not args.from_oof:
        hard_csv = os.path.join(run_dir, "hard_sites.csv")
        if not os.path.exists(hard_csv):
            raise FileNotFoundError(f"hard_sites.csv not found at {hard_csv}. Run 'analyze' first.")
        hard_df = pd.read_csv(hard_csv)
        loc_df = pd.read_csv(os.path.join(DATA_DIR, "input_locations.csv"))
        blind_df, key_df = generate_blind_review_sheet(
            hard_sites_df=hard_df,
            locations_df=loc_df,
            output_dir=run_dir,
            dataset=dataset,
            n_review_hard=getattr(args, "n_review_hard", 60),
            n_review_control=getattr(args, "n_review_control", 40),
            seed=args.base_seed,
            with_plots=getattr(args, "with_plots", False),
        )
        print(f"\n[Part B1] Generated blind review sheet ({len(blind_df)} sites: "
              f"hard={(key_df['group']=='hard').sum()}, control={(key_df['group']=='control').sum()}) in {run_dir}")

    if subcmd == "ingest_review":
        loco_df = pd.read_csv(loco_oof_path, compression="gzip" if loco_oof_path.endswith(".gz") else None) if os.path.exists(loco_oof_path) else None
        cv_df = pd.read_csv(args.cv_oof, compression="gzip" if args.cv_oof.endswith(".gz") else None) if args.cv_oof and os.path.exists(args.cv_oof) else None
        hard_csv = os.path.join(run_dir, "hard_sites.csv")
        hard_df = pd.read_csv(hard_csv) if os.path.exists(hard_csv) else None
        excl_cats = [c.strip() for c in args.exclude_categories.split(",") if c.strip()]

        res_b2 = ingest_review_sheets(
            review_sheet_paths=args.review_sheets,
            review_key_path=args.review_key,
            output_dir=run_dir,
            loco_oof_df=loco_df,
            cv_oof_df=cv_df,
            hard_sites_df=hard_df,
            n_total_locations=n_locations,
            run_sensitivity=args.sensitivity,
            exclude_categories=excl_cats,
            threshold=args.threshold,
            base_seed=args.base_seed,
        )
        print("\n" + "=" * 90)
        print("STAGE 6 PART B2: BLIND LABEL-QUALITY AUDIT RESULTS")
        print("=" * 90)
        if res_b2["validation_warnings"]:
            print(f"Validation notices ({len(res_b2['validation_warnings'])}):")
            for w in res_b2["validation_warnings"][:10]:
                print(f"  - {w}")
        if len(res_b2["agreement"]) > 0:
            print("\n--- Reviewer Agreement ---")
            print(res_b2["agreement"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("\n--- Hard-Group Three-Way Comparison (Label vs Reviewer vs Model) ---")
        print(res_b2["three_way"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("\n--- Population Label-Noise Estimate (Stratified Control + Hard) ---")
        print(res_b2["noise_estimate"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\nThese results are provisional if n_locations < 1000.")
    print(f"Stage 6 '{subcmd}' finished in {time.time() - t_total:.1f}s. Output folder: {run_dir}")


if __name__ == "__main__":
    main()

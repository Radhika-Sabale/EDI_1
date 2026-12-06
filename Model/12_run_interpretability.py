"""
Model/12_run_interpretability.py
--------------------------------
Command-line execution runner for Stage 7: Temporal Attention Interpretability,
Faithfulness Testing, and Case-Study Selection.

Subcommands (resumable and independently re-runnable):
  explain : Cross-fitted model training + attention, occlusion, IG, deletion curves,
            permutation importance, and sanity-check models (outputs raw artifacts).
  analyze : Rebuilds all analyses A-F, CSV tables, interpretation.json/.txt, and
            summary figures strictly from saved files (--from_files).
  cases   : Selects deterministic, attention-free case-study candidates and renders
            panel figures (--from_files, optional Stage 6 --hard_sites / --label_audit).
  all     : Runs explain -> analyze -> cases sequentially.

Usage examples:
  Smoke test:
    python Model/12_run_interpretability.py all --quick --models "LSTM + Attention"

  Real full run (after Stage 4 on full data):
    python Model/12_run_interpretability.py explain
    python Model/12_run_interpretability.py analyze --from_files Model/results/stage7/<run_id>
    python Model/12_run_interpretability.py cases --from_files Model/results/stage7/<run_id> --hard_sites <hard_sites.csv> --label_audit <label_audit.csv>
"""

import argparse
from datetime import datetime
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional

# Set sandbox-safe environment variables BEFORE importing tensorflow/keras
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".keras_temp")
    )
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import tensorflow as tf
tf.get_logger().setLevel("ERROR")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")
RESULTS_ROOT = os.path.join(SCRIPT_DIR, "results", "stage7")

from eval_protocol import load_dataset
from eval_interpret import (
    FAITHFULNESS_THRESHOLDS,
    _read_csv_auto,
    align_reconstruction_to_dataset,
    explain_cross_fitted,
    plot_case_studies,
    resolve_stage7_models,
    run_analyses_from_files,
    select_case_studies,
)

PROVISIONAL_LINE = "These results are provisional if n_locations < 1000."


def _add_common_args(p: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    kw = {"default": argparse.SUPPRESS} if suppress_defaults else {}
    p.add_argument("--models", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Comma-separated attention model names (default: Stage 4 recommended deployed).")
    p.add_argument("--config_source", type=str, choices=["tuned", "default"],
                   **({} if suppress_defaults else {"default": "tuned"}), **kw)
    p.add_argument("--best_configs", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Path to Stage 4 best_configs.json.")
    p.add_argument("--decision_json", "--decision", dest="decision_json", type=str,
                   **({} if suppress_defaults else {"default": None}), **kw,
                   help="Path to Stage 4 decision.json.")
    p.add_argument("--n_repeats", type=int, **({} if suppress_defaults else {"default": 3}), **kw)
    p.add_argument("--n_splits", type=int, **({} if suppress_defaults else {"default": 5}), **kw)
    p.add_argument("--n_seeds", type=int, **({} if suppress_defaults else {"default": 1}), **kw)
    p.add_argument("--base_seed", type=int, **({} if suppress_defaults else {"default": 42}), **kw)
    p.add_argument("--ig_steps", type=int, **({} if suppress_defaults else {"default": 50}), **kw)
    p.add_argument("--perm_repeats", type=int, **({} if suppress_defaults else {"default": 10}), **kw)
    p.add_argument("--n_random_orders", type=int, **({} if suppress_defaults else {"default": 20}), **kw)
    p.add_argument("--skip_sanity", action="store_true", **({} if suppress_defaults else {"default": False}), **kw)
    p.add_argument("--from_files", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Existing Stage 7 run folder containing saved explanation files.")
    p.add_argument("--run_name", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Custom run folder name under Model/results/stage7/ (default: timestamp).")
    p.add_argument("--exclude_ids_file", type=str, **({} if suppress_defaults else {"default": None}), **kw)
    p.add_argument("--timeseries_path", type=str,
                   **({} if suppress_defaults else {"default": os.path.join(DATA_DIR, "timeseries_data.csv")}), **kw)
    p.add_argument("--quick", action="store_true", **({} if suppress_defaults else {"default": False}), **kw,
                   help="Dry-run smoke test: 1 repeat x 3 folds, 3 epochs, 20 IG steps, 3 perms, 5 random orders.")
    p.add_argument("--confident_margin", type=float, **({} if suppress_defaults else {"default": 0.2}), **kw)
    p.add_argument("--n_bootstraps", type=int, **({} if suppress_defaults else {"default": 2000}), **kw)
    p.add_argument("--threshold", type=float, **({} if suppress_defaults else {"default": 0.5}), **kw)
    p.add_argument("--hard_sites", type=str, **({} if suppress_defaults else {"default": None}), **kw)
    p.add_argument("--label_audit", type=str, **({} if suppress_defaults else {"default": None}), **kw)
    p.add_argument("--n_candidates", type=int, **({} if suppress_defaults else {"default": 3}), **kw)
    p.add_argument("--cropland_match", type=str, **({} if suppress_defaults else {"default": "crop"}), **kw)
    p.add_argument("--failure_prefer_genuine", dest="failure_prefer_genuine", action="store_true",
                   **({} if suppress_defaults else {"default": True}), **kw)
    p.add_argument("--no_failure_prefer_genuine", dest="failure_prefer_genuine", action="store_false", **kw)
    p.add_argument("--case_ids", type=str, **({} if suppress_defaults else {"default": None}), **kw,
                   help="Optional comma-separated location_ids overriding rule-based case selection.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 7: Temporal Attention Interpretability, Faithfulness & Case Studies."
    )
    _add_common_args(parser, suppress_defaults=False)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd_name, cmd_help in [
        ("explain", "Run cross-fitted model training & explanation extraction"),
        ("analyze", "Run analyses A-F and figures from saved Stage 7 files"),
        ("cases", "Select deterministic case studies and generate panel figures"),
        ("all", "Run explain -> analyze -> cases sequentially"),
    ]:
        sp = sub.add_parser(cmd_name, help=cmd_help)
        _add_common_args(sp, suppress_defaults=True)
    return parser.parse_args()


def _find_latest_stage7_dir() -> Optional[str]:
    if not os.path.exists(RESULTS_ROOT):
        return None
    for d in sorted(os.listdir(RESULTS_ROOT), reverse=True):
        cand = os.path.join(RESULTS_ROOT, d)
        if os.path.isfile(os.path.join(cand, "oof_predictions.csv.gz")):
            return cand
    return None


def _resolve_run_dir(args: argparse.Namespace) -> str:
    if args.from_files:
        return args.from_files
    if args.command in ("analyze", "cases"):
        latest = _find_latest_stage7_dir()
        if latest:
            return latest
        raise FileNotFoundError(
            "No --from_files provided and no previous Stage 7 run found in Model/results/stage7/."
        )
    run_id = args.run_name if args.run_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(RESULTS_ROOT, run_id)


def _check_stage4_consistency(auc_df: pd.DataFrame, best_cfg_path: Optional[str]) -> None:
    """Checks mean ROC-AUC consistency against Stage 4 leaderboard.csv if present."""
    if not best_cfg_path:
        return
    lb_path = os.path.join(os.path.dirname(best_cfg_path), "leaderboard.csv")
    if not os.path.exists(lb_path):
        return
    lb = pd.read_csv(lb_path)
    if "family" not in lb.columns or "roc_auc_mean" not in lb.columns:
        return
    print("\n[Stage 4 Consistency Check]")
    for row in auc_df.itertuples():
        sub = lb[lb["family"] == row.model]
        if len(sub) > 0:
            s4_auc = float(sub["roc_auc_mean"].iloc[0])
            diff = float(row.roc_auc_mean) - s4_auc
            status = "OK (within 0.03)" if abs(diff) <= 0.03 else "NOTE (> 0.03 difference)"
            print(f"  {row.model}: Stage 7 OOF AUC={row.roc_auc_mean:.3f} vs Stage 4 AUC={s4_auc:.3f} (diff={diff:+.3f}, {status})")


def _print_console_summary(res: Dict[str, Any], ig_df: Optional[pd.DataFrame]) -> None:
    print("\n" + "=" * 78)
    print(" STAGE 7 INTERPRETABILITY & FAITHFULNESS SUMMARY")
    print("=" * 78)
    b_df, c_df = res["b"], res["c"]
    f1_p, f2_df = res["f1_paired"], res["f2"]

    for m_name, ir in res["interpretations"].items():
        print(f"\nModel: {m_name}")
        # Key B (concentration)
        bm = b_df[(b_df["model"] == m_name) & (b_df["source"] == "trained") & (b_df["subset"] == "all")]
        if len(bm) > 0:
            b_str = ", ".join(f"{r.metric}={r.mean:.2f} [{r.ci_lower:.2f},{r.ci_upper:.2f}]" for r in bm.itertuples())
            print(f"  [B] Concentration (all): {b_str}")
        # Key C (discriminability)
        cm = c_df[c_df["model"] == m_name]
        if len(cm) > 0:
            c_str = "; ".join(f"{r.source}={r.roc_auc_mean:.3f} [{r.ci_lower:.3f},{r.ci_upper:.3f}]" for r in cm.itertuples())
            print(f"  [C] Attention-only LR AUC: {c_str}")
        # Key F1 paired table
        fp_m = f1_p[(f1_p["model"] == m_name) & (f1_p["subset"] == "all_sites")]
        if len(fp_m) > 0:
            print("  [F1] Deletion Faithfulness (all_sites, positive improvement => first ranking is faster):")
            for r in fp_m.itertuples():
                print(
                    f"    ({r.baseline:<6}) {r.comparison:<32} imp={r.improvement_B_minus_A:+.4f} "
                    f"[{r.ci_95_lower:+.4f}, {r.ci_95_upper:+.4f}] -> {r.verdict}"
                )
        # Key F2 Spearman
        f2_m = f2_df[(f2_df["model"] == m_name) & (f2_df["subset"] == "all_sites")]
        if len(f2_m) > 0:
            r_ao = f2_m[f2_m["pair"] == "attention vs occlusion"]
            if len(r_ao) > 0:
                rr = r_ao.iloc[0]
                print(
                    f"  [F2] Spearman(attention, occlusion) = {rr['spearman_mean']:.3f} "
                    f"[{rr['spearman_ci_lower']:.3f}, {rr['spearman_ci_upper']:.3f}]"
                )
        print(f"  [F6] Verdict: {ir['verdict'].upper()} | Recommended display: {ir['recommended_display_method']}")
        print(f"       {ir['plain_sentence']}")

    if ig_df is not None and len(ig_df) > 0:
        print("\n[IG Completeness]")
        for m_name, grp in ig_df.groupby("model"):
            print(f"  {m_name}: mean relative error = {grp['mean_rel_completeness_error'].mean():.3%}")
            if "hc_branch_share" in grp.columns and grp["hc_branch_share"].mean() > 0:
                print(
                    f"  [Hybrid Note] {m_name} mean handcrafted-branch |IG| mass share = "
                    f"{grp['hc_branch_share'].mean():.1%} (occlusion/deletion perturb sequence branch only)."
                )

    for w in res.get("warnings", []):
        print(w)


def main() -> None:
    t_start = time.time()
    args = parse_args()

    n_repeats = 1 if args.quick else args.n_repeats
    n_splits = 3 if args.quick else args.n_splits
    ig_steps = min(args.ig_steps, 20) if args.quick else args.ig_steps
    perm_repeats = min(args.perm_repeats, 3) if args.quick else args.perm_repeats
    n_random_orders = min(args.n_random_orders, 5) if args.quick else args.n_random_orders
    n_boot = min(args.n_bootstraps, 300) if args.quick else args.n_bootstraps

    dataset = load_dataset(exclude_ids_file=args.exclude_ids_file)
    dataset["npz_path"] = os.path.join(DATA_DIR, "features_sequences.npz")
    n_locations = len(dataset["y"])

    run_dir = _resolve_run_dir(args)
    os.makedirs(run_dir, exist_ok=True)
    run_id = os.path.basename(os.path.abspath(run_dir))

    requested_models = (
        [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    )
    model_specs, dec_path, best_cfg_path = resolve_stage7_models(
        requested_models=requested_models,
        decision_json_path=args.decision_json,
        config_source=args.config_source,
        best_configs_path=args.best_configs,
    )

    run_config = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "command": args.command,
        "quick": bool(args.quick),
        "base_seed": int(args.base_seed),
        "n_repeats": int(n_repeats),
        "n_splits": int(n_splits),
        "n_seeds": int(args.n_seeds),
        "ig_steps": int(ig_steps),
        "perm_repeats": int(perm_repeats),
        "n_random_orders": int(n_random_orders),
        "skip_sanity": bool(args.skip_sanity),
        "baselines": ["interp", "mean"],
        "models": [s["model"] for s in model_specs],
        "model_specs": model_specs,
        "config_source": args.config_source,
        "decision_json_path": dec_path,
        "best_configs_path": best_cfg_path,
        "exclude_ids_file": args.exclude_ids_file,
        "timeseries_path": args.timeseries_path,
        "confident_margin": float(args.confident_margin),
        "n_bootstraps": int(n_boot),
        "threshold": float(args.threshold),
        "thresholds": FAITHFULNESS_THRESHOLDS,
        "n_locations": int(n_locations),
        "class_balance": {
            "mining": int(np.sum(dataset["y"] == 1)),
            "non_mining": int(np.sum(dataset["y"] == 0)),
        },
        "features_hash": dataset["file_hash"],
        "packages": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "tensorflow": tf.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }

    print(f"Stage 7 Interpretability | command={args.command} | run_dir={run_dir}")
    print(f"Dataset: n={n_locations}, shape={dataset['X'].shape}, models={[s['model'] for s in model_specs]}")

    if args.command in ("explain", "all"):
        explain_cross_fitted(
            dataset=dataset,
            model_specs=model_specs,
            output_dir=run_dir,
            timeseries_csv=args.timeseries_path,
            n_repeats=n_repeats,
            n_splits=n_splits,
            n_seeds=args.n_seeds,
            base_seed=args.base_seed,
            ig_steps=ig_steps,
            perm_repeats=perm_repeats,
            n_random_orders=n_random_orders,
            skip_sanity=args.skip_sanity,
            quick=args.quick,
        )
        with open(os.path.join(run_dir, "run_config.json"), "w") as f:
            json.dump(run_config, f, indent=2)

    if args.command in ("analyze", "all"):
        res = run_analyses_from_files(
            run_dir=run_dir,
            dataset=dataset,
            n_bootstraps=n_boot,
            base_seed=args.base_seed,
            threshold=args.threshold,
            confident_margin=args.confident_margin,
            run_config=run_config,
        )
        ig_p = os.path.join(run_dir, "ig_completeness.csv")
        ig_df = pd.read_csv(ig_p) if os.path.exists(ig_p) else None
        _print_console_summary(res, ig_df)
        _check_stage4_consistency(res["auc_summary"], best_cfg_path)

    if args.command in ("cases", "all"):
        oof_p = os.path.join(run_dir, "oof_predictions.csv.gz")
        exp_p = os.path.join(run_dir, "explanations_by_month.csv.gz")
        oof_df = _read_csv_auto(oof_p)
        exp_df = _read_csv_auto(exp_p)

        raw_ndvi, obs_mask = align_reconstruction_to_dataset(args.timeseries_path, dataset)
        loc_csv = os.path.join(DATA_DIR, "input_locations.csv")
        loc_df = pd.read_csv(loc_csv)
        hard_df = pd.read_csv(args.hard_sites) if (args.hard_sites and os.path.exists(args.hard_sites)) else None
        audit_df = pd.read_csv(args.label_audit) if (args.label_audit and os.path.exists(args.label_audit)) else None
        override_ids = (
            [s.strip() for s in args.case_ids.split(",") if s.strip()] if args.case_ids else None
        )

        primary_m = sorted(oof_df["model"].unique())[0]
        cand_df = select_case_studies(
            oof_df=oof_df,
            dataset=dataset,
            observed_mask=obs_mask,
            locations_df=loc_df,
            n_candidates=args.n_candidates,
            cropland_match=args.cropland_match,
            failure_prefer_genuine=args.failure_prefer_genuine,
            hard_sites_df=hard_df,
            label_audit_df=audit_df,
            threshold=args.threshold,
            seed=args.base_seed,
            case_ids_override=override_ids,
            model_name=primary_m,
        )
        cand_df.to_csv(os.path.join(run_dir, "case_candidates.csv"), index=False)
        fig_paths = plot_case_studies(
            candidates_df=cand_df,
            exp_df=exp_df,
            ig_mat_by_lid=None,
            dataset=dataset,
            raw_ndvi=raw_ndvi,
            observed_mask=obs_mask,
            output_dir=run_dir,
            model_name=primary_m,
        )
        print(f"\n[Case Studies] Selected {len(cand_df)} candidates and saved {len(fig_paths)} figures in {run_dir}.")

    print(f"\nDone in {time.time() - t_start:.1f}s.")
    print(PROVISIONAL_LINE)


if __name__ == "__main__":
    main()

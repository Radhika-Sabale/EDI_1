"""
Model/09_run_model_selection.py
-------------------------------
Command-line runner for Stage 4: Model Selection, Hybrid Models, Ensembles, and Decision Rule.

Phases (each resumable and runnable independently, or end-to-end via `all`):
  1. search   : Phase 1 cheap screening (random search, 1 repeat x 5 folds, default always included)
  2. confirm  : Phase 2 confirmation (top-K + default on FRESH splits, 5 repeats x 5 folds)
  3. ensemble : E1 equal-weight averaging/rank ensembles + E2 logit-space inner-CV stacking
  4. decide   : Leaderboard, paired bootstrap comparisons, pre-registered decision rule (A/B/C)
  5. all      : Runs search -> confirm -> ensemble -> decide in sequence

Usage examples:
  Smoke test (fast check):
    python Model/09_run_model_selection.py all --quick --families "Hybrid LSTM,RF (Handcrafted)"

  Real full run:
    python Model/09_run_model_selection.py search
    python Model/09_run_model_selection.py confirm
    python Model/09_run_model_selection.py ensemble
    python Model/09_run_model_selection.py decide

  Rebuild leaderboard, comparisons, and decision from saved OOF files:
    python Model/09_run_model_selection.py decide --from_oof Model/results/stage4/<run_id>/phase2/oof_predictions.csv

Why this pipeline is structured this way:
- Two-phase selection prevents hyperparameter overfitting ("winner's curse") by screening
  on one seed (101) and confirming top candidates on fresh splits (seed 202).
- Every phase honors `--exclude_ids_file` so a frozen held-out evaluation set stays untouched.
- Incremental CSV persistence allows interrupted runs to resume from the exact finished fold.
- The final decision rule is fixed in `eval_models.decide()` before seeing full-dataset outcomes.
"""

import argparse
from datetime import datetime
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
RESULTS_ROOT = os.path.join(SCRIPT_DIR, "results", "stage4")

from eval_protocol import (
    calculate_metrics,
    compute_metrics_per_repeat,
    load_dataset,
    rebuild_all_outputs,
    repeated_stratified_kfold,
    rescale_features,
)
from eval_models import (
    ALL_FAMILIES,
    DEFAULT_CONFIGS,
    FAMILY_META,
    NEURAL_FAMILIES,
    SEARCH_SPACES,
    aggregate_phase1_results,
    build_leaderboard,
    compute_averaging_ensembles,
    compute_model_comparisons,
    decide,
    extract_handcrafted_safe,
    fit_and_predict_config,
    format_decision_summary,
    plot_leaderboard,
    plot_phase1_overview,
    run_stacking_ensemble,
    sample_configs,
)


# -----------------------------------------------------------------------------
# Argument Parsing (supports common options before or after subcommands)
# -----------------------------------------------------------------------------
def _add_common_args(parser: argparse.ArgumentParser, suppress_defaults: bool = False):
    kw = {"default": argparse.SUPPRESS} if suppress_defaults else {}
    parser.add_argument(
        "--families", type=str,
        **({} if suppress_defaults else {"default": ",".join(ALL_FAMILIES)}),
        **kw,
        help="Comma-separated model families to include (default: all 9).",
    )
    parser.add_argument(
        "--run_name", type=str,
        **({} if suppress_defaults else {"default": None}),
        **kw,
        help="Run folder name under Model/results/stage4/ (default: timestamp for new runs, latest folder for follow-on phases).",
    )
    parser.add_argument(
        "--exclude_ids_file", type=str,
        **({} if suppress_defaults else {"default": None}),
        **kw,
        help="Optional file listing location_ids to exclude across all phases.",
    )
    parser.add_argument(
        "--quick", action="store_true",
        **({} if suppress_defaults else {"default": False}),
        **kw,
        help="Quick smoke test mode: 3 configs/family, 1 repeat x 3 folds, minimal epochs.",
    )
    parser.add_argument(
        "--time_budget_hours", type=float,
        **({} if suppress_defaults else {"default": None}),
        **kw,
        help="Optional wall-clock budget in hours; search stops cleanly once exceeded.",
    )
    parser.add_argument(
        "--from_oof", type=str,
        **({} if suppress_defaults else {"default": None}),
        **kw,
        help="Rebuild leaderboard, comparisons, and decision from existing Phase 2 OOF file without retraining.",
    )
    parser.add_argument(
        "--n_bootstraps", type=int,
        **({} if suppress_defaults else {"default": 2000}),
        **kw,
        help="Bootstrap resamples for CIs and comparisons (default: 2000; 200 in --quick).",
    )
    parser.add_argument(
        "--threshold", type=float,
        **({} if suppress_defaults else {"default": 0.5}),
        **kw,
        help="Fixed probability threshold for F1/Precision/Recall (default: 0.5).",
    )


def _add_search_args(parser: argparse.ArgumentParser, suppress_defaults: bool = False):
    kw = {"default": argparse.SUPPRESS} if suppress_defaults else {}
    parser.add_argument("--n_configs_neural", type=int, **({} if suppress_defaults else {"default": 20}), **kw)
    parser.add_argument("--n_configs_sklearn", type=int, **({} if suppress_defaults else {"default": 40}), **kw)
    parser.add_argument("--n_splits_search", "--n_splits", dest="n_splits_search", type=int, **({} if suppress_defaults else {"default": 5}), **kw)
    parser.add_argument("--base_seed_search", type=int, **({} if suppress_defaults else {"default": 101}), **kw)


def _add_confirm_args(parser: argparse.ArgumentParser, suppress_defaults: bool = False):
    kw = {"default": argparse.SUPPRESS} if suppress_defaults else {}
    parser.add_argument("--top_k", type=int, **({} if suppress_defaults else {"default": 3}), **kw)
    parser.add_argument("--n_repeats", type=int, **({} if suppress_defaults else {"default": 5}), **kw)
    parser.add_argument("--n_splits_confirm", type=int, **({} if suppress_defaults else {"default": 5}), **kw)
    parser.add_argument("--base_seed_confirm", type=int, **({} if suppress_defaults else {"default": 202}), **kw)
    parser.add_argument("--seed_ensemble", type=int, **({} if suppress_defaults else {"default": 0}), **kw)


def _add_ensemble_args(parser: argparse.ArgumentParser, suppress_defaults: bool = False):
    kw = {"default": argparse.SUPPRESS} if suppress_defaults else {}
    parser.add_argument("--skip_stacking", action="store_true", **({} if suppress_defaults else {"default": False}), **kw)
    parser.add_argument("--stack_inner_folds", type=int, **({} if suppress_defaults else {"default": 3}), **kw)
    parser.add_argument("--meta_C", type=float, **({} if suppress_defaults else {"default": 1.0}), **kw)


def parse_args():
    root = argparse.ArgumentParser(description="Stage 4 Model Selection & Decision Pipeline")
    _add_common_args(root, suppress_defaults=False)

    subparsers = root.add_subparsers(dest="phase", help="Pipeline phase to run")

    p_search = subparsers.add_parser("search", help="Phase 1: cheap random hyperparameter search")
    _add_common_args(p_search, suppress_defaults=True)
    _add_search_args(p_search, suppress_defaults=False)

    p_confirm = subparsers.add_parser("confirm", help="Phase 2: full confirmation on fresh splits")
    _add_common_args(p_confirm, suppress_defaults=True)
    p_confirm.add_argument("--top_k", type=int, default=3)
    p_confirm.add_argument("--n_repeats", type=int, default=5)
    p_confirm.add_argument("--n_splits", dest="n_splits_confirm", type=int, default=5)
    p_confirm.add_argument("--base_seed_confirm", type=int, default=202)
    p_confirm.add_argument("--seed_ensemble", type=int, default=0)

    p_ens = subparsers.add_parser("ensemble", help="E1 averaging and E2 inner-CV stacking ensembles")
    _add_common_args(p_ens, suppress_defaults=True)
    _add_ensemble_args(p_ens, suppress_defaults=False)

    p_dec = subparsers.add_parser("decide", help="Compute leaderboard, comparisons, and decision rule")
    _add_common_args(p_dec, suppress_defaults=True)

    p_all = subparsers.add_parser("all", help="Run all 4 phases end-to-end")
    _add_common_args(p_all, suppress_defaults=True)
    p_all.add_argument("--n_configs_neural", type=int, default=20)
    p_all.add_argument("--n_configs_sklearn", type=int, default=40)
    p_all.add_argument("--n_splits", dest="n_splits_shared", type=int, default=None)
    p_all.add_argument("--base_seed_search", type=int, default=101)
    p_all.add_argument("--top_k", type=int, default=3)
    p_all.add_argument("--n_repeats", type=int, default=5)
    p_all.add_argument("--base_seed_confirm", type=int, default=202)
    p_all.add_argument("--seed_ensemble", type=int, default=0)
    _add_ensemble_args(p_all, suppress_defaults=False)

    args = root.parse_args()

    # Handle --from_oof without explicit phase
    if args.phase is None:
        if args.from_oof is not None:
            args.phase = "decide"
        else:
            root.print_help()
            sys.exit(1)

    return args


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def resolve_families(families_str: str) -> List[str]:
    req = [f.strip() for f in families_str.split(",") if f.strip()]
    avail = {f.lower(): f for f in ALL_FAMILIES}
    resolved = []
    for r in req:
        if r in ALL_FAMILIES:
            resolved.append(r)
        elif r.lower() in avail:
            resolved.append(avail[r.lower()])
        else:
            raise ValueError(f"Unknown family '{r}'. Valid families: {ALL_FAMILIES}")
    return resolved


def validate_phase_seeds(seed_search: int, seed_confirm: int) -> bool:
    """Checks that Phase 2 uses a fresh seed distinct from Phase 1; warns if equal."""
    if int(seed_search) == int(seed_confirm):
        print(
            f"[WARNING] Phase 2 base_seed_confirm ({seed_confirm}) equals Phase 1 base_seed_search ({seed_search})! "
            f"Evaluating on identical splits risks hyperparameter selection optimism."
        )
        return False
    return True


def resolve_run_dir(run_name: Optional[str], phase: str) -> Tuple[str, str]:
    """Resolves or creates the Stage 4 run directory."""
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    if run_name:
        run_dir = os.path.join(RESULTS_ROOT, run_name)
        os.makedirs(run_dir, exist_ok=True)
        return run_name, run_dir

    if phase in ("search", "all"):
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(RESULTS_ROOT, run_id)
        os.makedirs(run_dir, exist_ok=True)
        return run_id, run_dir

    # For confirm / ensemble / decide without --run_name, pick latest existing run folder
    subdirs = [
        d for d in sorted(os.listdir(RESULTS_ROOT), reverse=True)
        if os.path.isdir(os.path.join(RESULTS_ROOT, d))
    ]
    if not subdirs:
        raise FileNotFoundError(
            f"No existing runs found in {RESULTS_ROOT}. Run 'search' or pass --run_name."
        )
    run_id = subdirs[0]
    return run_id, os.path.join(RESULTS_ROOT, run_id)


def load_or_init_run_config(run_dir: str, run_id: str) -> Dict[str, Any]:
    cfg_path = os.path.join(run_dir, "run_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            return json.load(f)
    return {"run_id": run_id, "created_at": datetime.now().isoformat()}


def save_run_config(run_dir: str, run_config: Dict[str, Any]):
    with open(os.path.join(run_dir, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2)


# -----------------------------------------------------------------------------
# Phase 1: Search
# -----------------------------------------------------------------------------
def execute_phase1_search(
    run_dir: str,
    dataset: Dict[str, Any],
    X_hc_all: np.ndarray,
    families: List[str],
    n_configs_neural: int,
    n_configs_sklearn: int,
    n_splits: int,
    base_seed_search: int,
    quick: bool,
    time_budget_hours: Optional[float],
    run_config: Dict[str, Any],
):
    print("\n" + "=" * 85)
    print("PHASE 1: HYPERPARAMETER SCREENING (RANDOM SEARCH)")
    print("=" * 85)

    if quick:
        n_configs_neural = min(n_configs_neural, 3)
        n_configs_sklearn = min(n_configs_sklearn, 3)
        n_splits = min(n_splits, 3)
        print(f"[Quick Mode] Capping search to <=3 configs/family, {n_splits} folds, minimal epochs.")

    # Build candidate schedule
    all_candidates: List[Dict[str, Any]] = []
    for fam in families:
        if fam == "Dummy (prior)":
            n_c = 1
        elif FAMILY_META[fam]["is_neural"]:
            n_c = n_configs_neural
        else:
            n_c = n_configs_sklearn
        cands = sample_configs(fam, n_configs=n_c, seed=base_seed_search)
        all_candidates.extend(cands)

    total_fits = len(all_candidates) * n_splits
    print(f"Families ({len(families)}): {', '.join(families)}")
    print(f"Total configs to screen: {len(all_candidates)} | CV: 1 repeat x {n_splits} folds (seed={base_seed_search})")
    print(f"Estimated model fits in Phase 1: {total_fits}")

    folds_csv = os.path.join(run_dir, "search_phase1_folds.csv")
    results_csv = os.path.join(run_dir, "search_phase1_results.csv")

    done_keys: Set[Tuple[str, str, int]] = set()
    if os.path.exists(folds_csv):
        try:
            prev = pd.read_csv(folds_csv)
            for r in prev.itertuples():
                done_keys.add((str(r.family), str(r.config_hash), int(r.fold_seed)))
            print(f"[Resume] Found {len(done_keys)} completed config-fold evaluations in {folds_csv}.")
        except Exception as e:
            print(f"[Resume Warning] Could not read {folds_csv} ({e}). Starting fresh.")
            done_keys = set()

    X = dataset["X"]
    y = dataset["y"]
    countries = dataset["countries"]
    feature_names = dataset["feature_names"]
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    splits = list(repeated_stratified_kfold(
        y=y, strata=strata, n_splits=n_splits, n_repeats=1, base_seed=base_seed_search
    ))

    # Precompute scaled sequences per fold (shared across all configs cleanly)
    fold_cache = {}
    for _, fold_idx, tr_idx, te_idx in splits:
        X_seq_tr_sc, X_seq_te_sc, _ = rescale_features(X[tr_idx], X[te_idx])
        fold_cache[fold_idx] = (tr_idx, te_idx, X_seq_tr_sc, X_seq_te_sc)

    t_start = time.time()
    budget_sec = time_budget_hours * 3600.0 if time_budget_hours is not None else None
    stopped_early = False
    fits_done_now = len(done_keys)

    for cand_idx, cand in enumerate(all_candidates, 1):
        fam = cand["family"]
        chash = cand["config_hash"]
        params = cand["params"]
        is_default = cand["is_default"]
        params_json = json.dumps(params, sort_keys=True)

        for _, fold_idx, _, _ in splits:
            fold_seed = int(base_seed_search + fold_idx)
            if (fam, chash, fold_seed) in done_keys:
                continue

            if budget_sec is not None and (time.time() - t_start) >= budget_sec:
                stopped_early = True
                break

            tr_idx, te_idx, X_seq_tr_sc, X_seq_te_sc = fold_cache[fold_idx]
            y_prob, info = fit_and_predict_config(
                family=fam,
                config=params,
                X_seq_tr_unscaled=X[tr_idx],
                y_tr=y[tr_idx],
                X_seq_te_unscaled=X[te_idx],
                seed=fold_seed,
                feature_names=feature_names,
                X_seq_tr_scaled=X_seq_tr_sc,
                X_seq_te_scaled=X_seq_te_sc,
                X_hc_tr_raw=X_hc_all[tr_idx],
                X_hc_te_raw=X_hc_all[te_idx],
                quick=quick,
                return_metadata=True,
            )

            met = calculate_metrics(y[te_idx], y_prob)
            rec = pd.DataFrame([{
                "family": fam,
                "config_hash": chash,
                "is_default": is_default,
                "fold": fold_idx,
                "fold_seed": fold_seed,
                "roc_auc": met["roc_auc"],
                "pr_auc": met["pr_auc"],
                "f1": met["f1"],
                "fit_time_sec": info["fit_time_sec"],
                "n_params": info["n_params"],
                "hyperparameters_json": params_json,
            }])
            write_hdr = not os.path.exists(folds_csv)
            rec.to_csv(folds_csv, mode="a", header=write_hdr, index=False)
            done_keys.add((fam, chash, fold_seed))
            fits_done_now += 1

        if stopped_early:
            print(f"[Time Budget] Reached {time_budget_hours:.2f}h limit. Stopping search cleanly.")
            break

    # Aggregate results table & plot
    if os.path.exists(folds_csv):
        folds_df = pd.read_csv(folds_csv)
        phase1_df = aggregate_phase1_results(folds_df)
        phase1_df.to_csv(results_csv, index=False)
        plot_phase1_overview(phase1_df, os.path.join(run_dir, "search_phase1_overview.png"))

        completed_cfgs = len(phase1_df[phase1_df["n_folds_completed"] >= n_splits])
        print(f"\nPhase 1 complete: {completed_cfgs}/{len(all_candidates)} configs finished all {n_splits} folds in {time.time() - t_start:.1f}s.")
        for fam in families:
            sub = phase1_df[phase1_df["family"] == fam]
            if len(sub) > 0:
                best_row = sub.iloc[0]
                print(f"  {fam:<25} | screened={len(sub):2d} | top Phase 1 AUC={best_row['roc_auc_mean']:.3f} ({'default' if best_row['is_default'] else best_row['config_hash']})")

    run_config.update({
        "families": families,
        "base_seed_search": base_seed_search,
        "n_splits_search": n_splits,
        "n_configs_neural": n_configs_neural,
        "n_configs_sklearn": n_configs_sklearn,
        "n_candidates_screened": len(all_candidates),
    })
    save_run_config(run_dir, run_config)


# -----------------------------------------------------------------------------
# Phase 2: Confirm
# -----------------------------------------------------------------------------
def _format_candidate_label(family: str, chash: str, is_default: bool, rank_idx: int) -> str:
    if family == "Dummy (prior)":
        return "Dummy (prior)"
    if is_default:
        return f"{family} [default]"
    return f"{family} [r{rank_idx}_{chash[:6]}]"


def execute_phase2_confirm(
    run_dir: str,
    dataset: Dict[str, Any],
    X_hc_all: np.ndarray,
    families: List[str],
    top_k: int,
    n_repeats: int,
    n_splits: int,
    base_seed_search: int,
    base_seed_confirm: int,
    seed_ensemble: int,
    quick: bool,
    n_bootstraps: int,
    threshold: float,
    run_config: Dict[str, Any],
):
    print("\n" + "=" * 85)
    print("PHASE 2: FRESH-SPLIT CONFIRMATION")
    print("=" * 85)

    validate_phase_seeds(base_seed_search, base_seed_confirm)

    if quick:
        n_repeats = 1
        n_splits = min(n_splits, 3)
        n_bootstraps = min(n_bootstraps, 200)
        print(f"[Quick Mode] Using {n_repeats} repeat x {n_splits} folds, {n_bootstraps} bootstraps.")

    p1_path = os.path.join(run_dir, "search_phase1_results.csv")
    if not os.path.exists(p1_path):
        raise FileNotFoundError(f"Phase 1 results not found at {p1_path}. Run 'search' first.")

    p1_df = pd.read_csv(p1_path)

    # Select top-K + default config per family (deduplicated by config_hash)
    candidates_to_confirm: List[Dict[str, Any]] = []
    for fam in families:
        sub = p1_df[p1_df["family"] == fam].sort_values("roc_auc_mean", ascending=False)
        if len(sub) == 0:
            # Fallback to default if family wasn't in Phase 1
            def_cands = sample_configs(fam, n_configs=1, seed=base_seed_search)
            for dc in def_cands:
                candidates_to_confirm.append({
                    "family": fam,
                    "config_hash": dc["config_hash"],
                    "is_default": True,
                    "params": dc["params"],
                    "model_label": _format_candidate_label(fam, dc["config_hash"], True, 0),
                })
            continue

        chosen_hashes: Set[str] = set()
        rank_counter = 1
        for _, row in sub.head(top_k).iterrows():
            ch = str(row["config_hash"])
            is_def = bool(row["is_default"])
            chosen_hashes.add(ch)
            candidates_to_confirm.append({
                "family": fam,
                "config_hash": ch,
                "is_default": is_def,
                "params": json.loads(row["hyperparameters_json"]),
                "model_label": _format_candidate_label(fam, ch, is_def, rank_counter),
            })
            rank_counter += 1

        # Always include family's default config as a reference
        def_rows = sub[sub["is_default"] == True]
        if len(def_rows) > 0:
            def_row = def_rows.iloc[0]
            def_hash = str(def_row["config_hash"])
            if def_hash not in chosen_hashes:
                candidates_to_confirm.append({
                    "family": fam,
                    "config_hash": def_hash,
                    "is_default": True,
                    "params": json.loads(def_row["hyperparameters_json"]),
                    "model_label": _format_candidate_label(fam, def_hash, True, 0),
                })

    phase2_dir = os.path.join(run_dir, "phase2")
    os.makedirs(phase2_dir, exist_ok=True)
    oof_path = os.path.join(phase2_dir, "oof_predictions.csv")
    meta_path = os.path.join(phase2_dir, "candidates_meta.csv")

    total_fits = len(candidates_to_confirm) * n_repeats * n_splits
    print(f"Confirmed candidates: {len(candidates_to_confirm)} across {len(families)} families")
    print(f"Protocol: {n_repeats} repeats x {n_splits} folds (fresh base_seed={base_seed_confirm})")
    print(f"Estimated model fits in Phase 2: {total_fits}")

    done_keys: Set[Tuple[str, int, int]] = set()
    if os.path.exists(oof_path):
        try:
            prev_oof = pd.read_csv(oof_path)
            done_keys = set(zip(prev_oof["model"], prev_oof["repeat"], prev_oof["fold"]))
            print(f"[Resume] Found {len(done_keys)} completed (candidate, repeat, fold) tuples in {oof_path}.")
        except Exception as e:
            print(f"[Resume Warning] Could not read {oof_path} ({e}).")
            done_keys = set()

    done_meta_keys: Set[Tuple[str, int, int]] = set()
    if os.path.exists(meta_path):
        try:
            prev_m = pd.read_csv(meta_path)
            done_meta_keys = set(zip(prev_m["model"], prev_m["repeat"], prev_m["fold"]))
        except Exception:
            done_meta_keys = set()

    X = dataset["X"]
    y = dataset["y"]
    location_ids = dataset["location_ids"]
    countries = dataset["countries"]
    land_cover_classes = dataset["land_cover_classes"]
    batches = dataset["batches"]
    feature_names = dataset["feature_names"]
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    t_start = time.time()
    fits_completed = len(done_keys)

    for repeat_idx, fold_idx, tr_idx, te_idx in repeated_stratified_kfold(
        y=y, strata=strata, n_splits=n_splits, n_repeats=n_repeats, base_seed=base_seed_confirm
    ):
        X_seq_tr_sc, X_seq_te_sc, _ = rescale_features(X[tr_idx], X[te_idx])
        fold_seed = int(base_seed_confirm + repeat_idx * 1000 + fold_idx)

        for cand in candidates_to_confirm:
            m_label = cand["model_label"]
            if (m_label, repeat_idx, fold_idx) in done_keys:
                continue

            y_prob, info = fit_and_predict_config(
                family=cand["family"],
                config=cand["params"],
                X_seq_tr_unscaled=X[tr_idx],
                y_tr=y[tr_idx],
                X_seq_te_unscaled=X[te_idx],
                seed=fold_seed,
                feature_names=feature_names,
                X_seq_tr_scaled=X_seq_tr_sc,
                X_seq_te_scaled=X_seq_te_sc,
                X_hc_tr_raw=X_hc_all[tr_idx],
                X_hc_te_raw=X_hc_all[te_idx],
                quick=quick,
                return_metadata=True,
            )

            fold_rows = []
            for i, loc_idx in enumerate(te_idx):
                lc_val = land_cover_classes[loc_idx]
                fold_rows.append({
                    "model": m_label,
                    "repeat": repeat_idx,
                    "fold": fold_idx,
                    "location_id": str(location_ids[loc_idx]),
                    "y_true": int(y[loc_idx]),
                    "y_prob": float(y_prob[i]),
                    "country": str(countries[loc_idx]),
                    "land_cover_class": str(lc_val) if lc_val is not None else "",
                    "batch": str(batches[loc_idx]),
                })

            pd.DataFrame(fold_rows).to_csv(
                oof_path, mode="a", header=not os.path.exists(oof_path), index=False
            )
            done_keys.add((m_label, repeat_idx, fold_idx))

            if (m_label, repeat_idx, fold_idx) not in done_meta_keys:
                pd.DataFrame([{
                    "model": m_label,
                    "family": cand["family"],
                    "config_hash": cand["config_hash"],
                    "is_default": cand["is_default"],
                    "repeat": repeat_idx,
                    "fold": fold_idx,
                    "n_params": info["n_params"],
                    "fit_time_sec": info["fit_time_sec"],
                }]).to_csv(meta_path, mode="a", header=not os.path.exists(meta_path), index=False)
                done_meta_keys.add((m_label, repeat_idx, fold_idx))

            fits_completed += 1
            if fits_completed % 10 == 0 or fits_completed == total_fits:
                print(f"  [{fits_completed:3d}/{total_fits}] {m_label:<36} ({time.time() - t_start:.1f}s elapsed)")

    # Standard Stage 1 outputs for Phase 2
    p2_oof_df = pd.read_csv(oof_path)
    outputs = rebuild_all_outputs(
        oof_path=oof_path,
        output_dir=phase2_dir,
        reference_model=candidates_to_confirm[0]["model_label"],
        n_bootstraps=n_bootstraps,
        base_seed=base_seed_confirm,
        threshold=threshold,
    )

    # Pick each family's best confirmed config (highest Phase 2 mean ROC-AUC)
    summary_df = outputs["summary"]
    meta_df = pd.read_csv(meta_path) if os.path.exists(meta_path) else pd.DataFrame()
    cand_map = {c["model_label"]: c for c in candidates_to_confirm}

    best_configs: Dict[str, Dict[str, Any]] = {}
    for fam in families:
        fam_labels = [c["model_label"] for c in candidates_to_confirm if c["family"] == fam]
        sub_sum = summary_df[summary_df["model"].isin(fam_labels)].copy()
        if len(sub_sum) == 0:
            continue
        sub_sum["is_default"] = sub_sum["model"].map(lambda m: cand_map[m]["is_default"])
        best_row = sub_sum.sort_values(by=["roc_auc_mean", "is_default"], ascending=[False, False]).iloc[0]
        b_label = str(best_row["model"])
        b_cand = cand_map[b_label]

        if len(meta_df) > 0:
            m_sub = meta_df[meta_df["model"] == b_label]
            n_params = int(m_sub["n_params"].iloc[0]) if len(m_sub) > 0 else 0
            mean_fit = float(m_sub["fit_time_sec"].mean()) if len(m_sub) > 0 else 0.0
        else:
            n_params, mean_fit = 0, 0.0

        fmeta = FAMILY_META[fam]
        best_configs[fam] = {
            "family": fam,
            "model_label": b_label,
            "config_hash": b_cand["config_hash"],
            "is_default": b_cand["is_default"],
            "hyperparameters": b_cand["params"],
            "n_params": n_params,
            "mean_fit_time_sec": mean_fit,
            "exposes_attention": fmeta["exposes_attention"],
            "complexity_rank": fmeta["complexity_rank"],
            "group": fmeta["group"],
            "phase2_roc_auc_mean": float(best_row["roc_auc_mean"]),
        }

    # Optional --seed_ensemble N for each family's best config
    if seed_ensemble and seed_ensemble > 1:
        n_seed_fits = len([f for f in best_configs if f != "Dummy (prior)"]) * seed_ensemble * n_repeats * n_splits
        print(f"\n[Seed Ensemble] Evaluating {seed_ensemble}-seed ensembles on Phase 2 folds ({n_seed_fits} fits)...")
        for fam, binfo in best_configs.items():
            if fam == "Dummy (prior)":
                continue
            se_label = f"{fam} (best, {seed_ensemble}-seed)"
            for repeat_idx, fold_idx, tr_idx, te_idx in repeated_stratified_kfold(
                y=y, strata=strata, n_splits=n_splits, n_repeats=n_repeats, base_seed=base_seed_confirm
            ):
                if (se_label, repeat_idx, fold_idx) in done_keys:
                    continue
                X_seq_tr_sc, X_seq_te_sc, _ = rescale_features(X[tr_idx], X[te_idx])
                fold_seed = int(base_seed_confirm + repeat_idx * 1000 + fold_idx)

                member_probs = []
                for s_i in range(seed_ensemble):
                    p_s = fit_and_predict_config(
                        family=fam,
                        config=binfo["hyperparameters"],
                        X_seq_tr_unscaled=X[tr_idx],
                        y_tr=y[tr_idx],
                        X_seq_te_unscaled=X[te_idx],
                        seed=fold_seed * 100 + s_i,
                        feature_names=feature_names,
                        X_seq_tr_scaled=X_seq_tr_sc,
                        X_seq_te_scaled=X_seq_te_sc,
                        X_hc_tr_raw=X_hc_all[tr_idx],
                        X_hc_te_raw=X_hc_all[te_idx],
                        quick=quick,
                    )
                    member_probs.append(p_s)
                avg_prob = np.mean(member_probs, axis=0)

                fold_rows = []
                for i, loc_idx in enumerate(te_idx):
                    lc_val = land_cover_classes[loc_idx]
                    fold_rows.append({
                        "model": se_label,
                        "repeat": repeat_idx,
                        "fold": fold_idx,
                        "location_id": str(location_ids[loc_idx]),
                        "y_true": int(y[loc_idx]),
                        "y_prob": float(avg_prob[i]),
                        "country": str(countries[loc_idx]),
                        "land_cover_class": str(lc_val) if lc_val is not None else "",
                        "batch": str(batches[loc_idx]),
                    })
                pd.DataFrame(fold_rows).to_csv(
                    oof_path, mode="a", header=not os.path.exists(oof_path), index=False
                )
                done_keys.add((se_label, repeat_idx, fold_idx))

    best_cfg_path = os.path.join(run_dir, "best_configs.json")
    with open(best_cfg_path, "w") as f:
        json.dump(best_configs, f, indent=2)

    print(f"\nPhase 2 confirmation finished in {time.time() - t_start:.1f}s. Best configs saved to {best_cfg_path}.")
    for fam, binfo in best_configs.items():
        print(f"  Best {fam:<24}: {binfo['model_label']:<36} AUC={binfo['phase2_roc_auc_mean']:.3f}")

    run_config.update({
        "base_seed_confirm": base_seed_confirm,
        "n_repeats_confirm": n_repeats,
        "n_splits_confirm": n_splits,
        "top_k": top_k,
        "seed_ensemble": seed_ensemble,
    })
    save_run_config(run_dir, run_config)


# -----------------------------------------------------------------------------
# Phase 3: Ensembles (E1 & E2)
# -----------------------------------------------------------------------------
def execute_phase3_ensemble(
    run_dir: str,
    dataset: Dict[str, Any],
    X_hc_all: np.ndarray,
    skip_stacking: bool,
    stack_inner_folds: int,
    meta_C: float,
    quick: bool,
    run_config: Dict[str, Any],
):
    print("\n" + "=" * 85)
    print("PHASE 3: ENSEMBLES (E1 AVERAGING + E2 STACKING)")
    print("=" * 85)

    p2_oof_path = os.path.join(run_dir, "phase2", "oof_predictions.csv")
    best_cfg_path = os.path.join(run_dir, "best_configs.json")
    if not os.path.exists(p2_oof_path) or not os.path.exists(best_cfg_path):
        raise FileNotFoundError("Phase 2 OOF predictions or best_configs.json not found. Run 'confirm' first.")

    p2_oof_df = pd.read_csv(p2_oof_path)
    with open(best_cfg_path, "r") as f:
        best_configs = json.load(f)

    # E1 Averaging Ensembles
    print("[E1] Computing equal-weight probability averaging & rank-averaging ensembles from Phase 2 OOF...")
    e1_df = compute_averaging_ensembles(p2_oof_df, best_configs)
    print(f"  Generated {len(e1_df)} E1 OOF predictions across {e1_df['model'].nunique() if len(e1_df) else 0} ensemble sets.")

    ens_parts = [e1_df] if len(e1_df) > 0 else []

    # E2 Stacking Ensemble
    if not skip_stacking:
        n_repeats = int(run_config.get("n_repeats_confirm", 1 if quick else 5))
        n_splits = int(run_config.get("n_splits_confirm", 3 if quick else 5))
        base_seed_confirm = int(run_config.get("base_seed_confirm", 202))
        base_fams = [f for f in best_configs.keys() if f != "Dummy (prior)"]

        est_fits = n_repeats * n_splits * stack_inner_folds * len(base_fams)
        print(f"\n[E2] Inner-CV Stacking Ensemble across {len(base_fams)} base families:")
        print(f"  Estimated extra base model fits for inner OOF logits: {est_fits} ({n_repeats} repeats x {n_splits} outer folds x {stack_inner_folds} inner folds x {len(base_fams)} models)")

        t0 = time.time()
        e2_df, coef_df = run_stacking_ensemble(
            dataset=dataset,
            best_configs=best_configs,
            phase2_oof_df=p2_oof_df,
            n_splits=n_splits,
            n_repeats=n_repeats,
            base_seed=base_seed_confirm,
            stack_inner_folds=stack_inner_folds,
            meta_C=meta_C,
            quick=quick,
            X_hc_all=X_hc_all,
        )
        if len(e2_df) > 0:
            ens_parts.append(e2_df)
        if len(coef_df) > 0:
            coef_path = os.path.join(run_dir, "stacking_meta_coefficients.csv")
            coef_df.to_csv(coef_path, index=False)
            print(f"  Saved meta-learner coefficients to {coef_path}")
        print(f"  Stacking completed in {time.time() - t0:.1f}s.")
    else:
        print("[E2] Skipping stacked ensemble (--skip_stacking).")

    ens_oof_path = os.path.join(run_dir, "ensembles_oof.csv")
    if ens_parts:
        ens_oof_df = pd.concat(ens_parts, ignore_index=True)
        ens_oof_df.to_csv(ens_oof_path, index=False)
        print(f"Saved ensemble OOF predictions ({len(ens_oof_df)} rows) to {ens_oof_path}.")


# -----------------------------------------------------------------------------
# Phase 4: Decide & Rebuild from OOF
# -----------------------------------------------------------------------------
def execute_phase4_decide(
    run_dir: str,
    oof_override: Optional[str],
    n_bootstraps: int,
    threshold: float,
    quick: bool,
    run_config: Dict[str, Any],
    n_locations_fallback: Optional[int] = None,
):
    print("\n" + "=" * 85)
    print("PHASE 4: LEADERBOARD, COMPARISONS & PRE-REGISTERED DECISION")
    print("=" * 85)

    if quick:
        n_bootstraps = min(n_bootstraps, 200)

    p2_oof_path = oof_override if oof_override else os.path.join(run_dir, "phase2", "oof_predictions.csv")
    if not os.path.exists(p2_oof_path):
        raise FileNotFoundError(f"Phase 2 OOF predictions not found at {p2_oof_path}")

    p2_oof_df = pd.read_csv(p2_oof_path)
    best_cfg_path = os.path.join(run_dir, "best_configs.json")

    if os.path.exists(best_cfg_path):
        with open(best_cfg_path, "r") as f:
            best_configs = json.load(f)
    else:
        # Infer best per family if rebuilding directly from an arbitrary OOF file
        best_configs = {}
        from eval_models import _infer_family_from_model_label
        temp_rep = compute_metrics_per_repeat(p2_oof_df, threshold=threshold)
        mean_aucs = temp_rep.groupby("model")["roc_auc"].mean()
        for m_label, m_auc in mean_aucs.items():
            fam = _infer_family_from_model_label(str(m_label))
            fmeta = FAMILY_META.get(fam, {"group": "deep", "exposes_attention": False, "complexity_rank": 9})
            if fam not in best_configs or m_auc > best_configs[fam]["phase2_roc_auc_mean"]:
                best_configs[fam] = {
                    "family": fam,
                    "model_label": str(m_label),
                    "exposes_attention": fmeta.get("exposes_attention", False),
                    "complexity_rank": fmeta.get("complexity_rank", 9),
                    "group": fmeta.get("group", "deep"),
                    "n_params": 0,
                    "mean_fit_time_sec": np.nan,
                    "phase2_roc_auc_mean": float(m_auc),
                }

    # Include only each family's best single model + any seed ensembles from Phase 2 OOF
    best_labels = {info["model_label"] for info in best_configs.values()}
    seed_ens_labels = {str(m) for m in p2_oof_df["model"].unique() if "-seed)" in str(m)}
    p2_selected = p2_oof_df[p2_oof_df["model"].isin(best_labels | seed_ens_labels)].copy()

    ens_oof_path = os.path.join(run_dir, "ensembles_oof.csv")
    if os.path.exists(ens_oof_path):
        ens_oof_df = pd.read_csv(ens_oof_path)
        combined_oof = pd.concat([p2_selected, ens_oof_df], ignore_index=True)
    elif oof_override is not None:
        # If rebuilding from OOF without ensembles_oof.csv, compute E1 on the fly
        e1_df = compute_averaging_ensembles(p2_oof_df, best_configs)
        combined_oof = pd.concat([p2_selected, e1_df], ignore_index=True) if len(e1_df) > 0 else p2_selected
    else:
        combined_oof = p2_selected

    base_seed_confirm = int(run_config.get("base_seed_confirm", 202))
    n_locations = int(run_config.get("n_locations", len(combined_oof["location_id"].unique())))
    n_candidates_screened = run_config.get("n_candidates_screened")

    # 1. Leaderboard
    leaderboard_df, boot_scores = build_leaderboard(
        combined_oof_df=combined_oof,
        best_configs=best_configs,
        n_bootstraps=n_bootstraps,
        base_seed=base_seed_confirm,
        threshold=threshold,
    )
    leaderboard_df.to_csv(os.path.join(run_dir, "leaderboard.csv"), index=False)
    plot_leaderboard(leaderboard_df, os.path.join(run_dir, "leaderboard.png"))

    # 2. Model comparisons (Section 6)
    comparisons_df = compute_model_comparisons(leaderboard_df, boot_scores)
    comparisons_df.to_csv(os.path.join(run_dir, "model_comparisons.csv"), index=False)

    # 3. Pre-registered decision rule (Section 8)
    decision = decide(
        leaderboard=leaderboard_df,
        comparisons=comparisons_df,
        n_locations=n_locations,
        n_candidates_screened=n_candidates_screened,
    )
    decision_txt = format_decision_summary(decision)

    with open(os.path.join(run_dir, "decision.json"), "w") as f:
        json.dump(decision, f, indent=2)
    with open(os.path.join(run_dir, "decision_summary.txt"), "w") as f:
        f.write(decision_txt + "\n")

    # Console Summary
    print("\n--- LEADERBOARD (Phase 2 ROC-AUC, Mean +/- Std [95% Bootstrap CI]) ---")
    lb_cols = ["rank", "model", "group", "exposes_attention", "n_params", "roc_auc_display", "pr_auc_mean", "f1_mean"]
    print(leaderboard_df[lb_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if len(comparisons_df) > 0:
        print("\n--- PRIMARY MODEL COMPARISONS (Paired Bootstrap 95% CI) ---")
        comp_cols = ["comparison", "summary_display", "prob_A_gt_B", "verdict"]
        print(comparisons_df[comp_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + decision_txt)


# -----------------------------------------------------------------------------
# Main Entrypoint
# -----------------------------------------------------------------------------
def main():
    args = parse_args()
    t_total = time.time()

    phase = args.phase

    # Resolve run folder
    if args.from_oof:
        oof_abs = os.path.abspath(args.from_oof)
        if not os.path.exists(oof_abs):
            raise FileNotFoundError(f"OOF file not found: {oof_abs}")
        # If path ends in phase2/oof_predictions.csv, run_dir is its parent's parent
        parent_dir = os.path.dirname(oof_abs)
        if os.path.basename(parent_dir) == "phase2":
            run_dir = os.path.dirname(parent_dir)
        else:
            run_dir = parent_dir
        run_id = args.run_name if args.run_name else os.path.basename(run_dir)
        if args.run_name:
            run_dir = os.path.join(RESULTS_ROOT, args.run_name)
            os.makedirs(run_dir, exist_ok=True)
    else:
        run_id, run_dir = resolve_run_dir(args.run_name, phase)

    run_config = load_or_init_run_config(run_dir, run_id)

    # Rebuild-only path
    if args.from_oof:
        print(f"[Rebuild Mode] Building leaderboard & decision from: {args.from_oof}")
        execute_phase4_decide(
            run_dir=run_dir,
            oof_override=os.path.abspath(args.from_oof),
            n_bootstraps=args.n_bootstraps,
            threshold=args.threshold,
            quick=args.quick,
            run_config=run_config,
        )
        print(f"These results are provisional if n_locations < 1000.")
        print(f"Done in {time.time() - t_total:.1f}s.")
        return

    # Load dataset (strictly honoring --exclude_ids_file)
    dataset = load_dataset(exclude_ids_file=args.exclude_ids_file)
    X = dataset["X"]
    y = dataset["y"]
    feature_names = dataset["feature_names"]
    n_locations = len(y)
    families = resolve_families(args.families)

    # Pre-extract UNSCALED handcrafted features once (per-location, zero cross-location leakage)
    X_hc_all, _ = extract_handcrafted_safe(X, feature_names=feature_names)

    # Update provenance run_config
    run_config.update({
        "run_id": run_id,
        "n_locations": n_locations,
        "class_balance": {"mining": int(y.sum()), "non_mining": int((y == 0).sum())},
        "features_hash": dataset["file_hash"],
        "exclude_ids_file": args.exclude_ids_file,
        "quick": args.quick,
        "models": families,
        "search_spaces": SEARCH_SPACES,
        "default_configs": DEFAULT_CONFIGS,
        "packages": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "tensorflow": tf.__version__,
        },
    })
    save_run_config(run_dir, run_config)

    # Dispatch phases
    if phase in ("search", "all"):
        n_splits_s = getattr(args, "n_splits_shared", None) or getattr(args, "n_splits_search", 5)
        execute_phase1_search(
            run_dir=run_dir,
            dataset=dataset,
            X_hc_all=X_hc_all,
            families=families,
            n_configs_neural=getattr(args, "n_configs_neural", 20),
            n_configs_sklearn=getattr(args, "n_configs_sklearn", 40),
            n_splits=n_splits_s,
            base_seed_search=getattr(args, "base_seed_search", 101),
            quick=args.quick,
            time_budget_hours=args.time_budget_hours,
            run_config=run_config,
        )

    if phase in ("confirm", "all"):
        n_splits_c = getattr(args, "n_splits_shared", None) or getattr(args, "n_splits_confirm", 5)
        b_seed_s = int(run_config.get("base_seed_search", getattr(args, "base_seed_search", 101)))
        execute_phase2_confirm(
            run_dir=run_dir,
            dataset=dataset,
            X_hc_all=X_hc_all,
            families=families,
            top_k=getattr(args, "top_k", 3),
            n_repeats=getattr(args, "n_repeats", 5),
            n_splits=n_splits_c,
            base_seed_search=b_seed_s,
            base_seed_confirm=getattr(args, "base_seed_confirm", 202),
            seed_ensemble=getattr(args, "seed_ensemble", 0),
            quick=args.quick,
            n_bootstraps=args.n_bootstraps,
            threshold=args.threshold,
            run_config=run_config,
        )

    if phase in ("ensemble", "all"):
        execute_phase3_ensemble(
            run_dir=run_dir,
            dataset=dataset,
            X_hc_all=X_hc_all,
            skip_stacking=getattr(args, "skip_stacking", False),
            stack_inner_folds=getattr(args, "stack_inner_folds", 3),
            meta_C=getattr(args, "meta_C", 1.0),
            quick=args.quick,
            run_config=run_config,
        )

    if phase in ("decide", "all"):
        execute_phase4_decide(
            run_dir=run_dir,
            oof_override=None,
            n_bootstraps=args.n_bootstraps,
            threshold=args.threshold,
            quick=args.quick,
            run_config=run_config,
            n_locations_fallback=n_locations,
        )

    print(f"\nThese results are provisional if n_locations < 1000.")
    print(f"Stage 4 '{phase}' finished in {time.time() - t_total:.1f}s. Output folder: {run_dir}")


if __name__ == "__main__":
    main()

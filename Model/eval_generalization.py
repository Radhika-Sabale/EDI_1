"""
Model/eval_generalization.py
----------------------------
Library for Stage 6: Geographic Generalization (Leave-One-Country-Out),
Error Analysis, and Blind Label-Quality Audit.

Why this library exists and key design choices:
1. Why Leave-One-Country-Out (LOCO):
   Standard repeated stratified k-fold CV places mining and non-mining sites from EVERY country
   into the training partition. Because climate, vegetation phenology, radar geometry, and
   mining styles vary by region, random CV can yield optimistic estimates of geographic
   transferability. LOCO withholds an entire country's locations for testing, forcing the
   model to generalize across continents/climates without ever seeing that country's training sites.

2. Why Macro-Average Country AUC Over Pooled AUC:
   Probability calibration often shifts across countries when base climates change. Pooling raw
   probabilities from India, Brazil, Australia, and South Africa into one global ROC curve mixes
   country-specific score scales and over-weights larger countries. The macro-average gives each
   held-out country equal weight and preserves true ranking quality within each region.

3. Why Blind Human Review + Stratified Control Sample:
   When a model repeatedly misclassifies a site across both random CV and LOCO, it may be a real
   model failure OR an error in the 2019-vintage mining polygons (e.g., reclaimed/closed mines,
   abandoned pits, or unmapped artisanal mines near control points). Reviewers must be kept
   strictly BLIND to labels and model scores to prevent confirmation bias. Crucially, reviewing
   ONLY hard errors would severely overestimate dataset label noise; adding a random stratified
   CONTROL sample of remaining sites enables an unbiased population noise-rate estimate.

4. Why Labels Are Never Modified Automatically & Why Sensitivity Exclusion Is Biased:
   This code NEVER edits ground-truth labels or retrains on reviewer edits—relabeling is a
   curated human decision. Moreover, recomputing AUC after dropping sites the model failed
   ("sensitivity analysis") creates selection bias by discarding difficult points; its results are
   strictly exploratory and bounded using the unbiased population noise-rate estimate instead.
"""

import hashlib
import json
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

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
from scipy.stats import mannwhitneyu
from sklearn.metrics import brier_score_loss, cohen_kappa_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")

from eval_protocol import (
    MODEL_REGISTRY,
    _fast_auc,
    calculate_metrics,
    leave_one_country_out,
    load_dataset,
    rescale_features,
)
from eval_ablation import compute_verdict
from eval_models import (
    FAMILY_META,
    _infer_family_from_model_label,
    _stratified_val_tail_order,
    extract_handcrafted_safe,
    register_tuned_models,
)

# -----------------------------------------------------------------------------
# Centralized URL Templates & Audit Constants
# -----------------------------------------------------------------------------
# Note: Verify these external map/satellite viewer URLs open cleanly in your browser
# before sending a review sheet to human annotators.
IMAGERY_LINK_TEMPLATES = {
    "maps": "https://www.google.com/maps?q={lat},{lon}",
    "earth": "https://earth.google.com/web/@{lat},{lon},0a,2500d,35y,0h,0t,0r",
    "eobrowser": "https://apps.sentinel-hub.com/eo-browser/?zoom=15&lat={lat}&lng={lon}&themeId=DEFAULT-THEME",
}

VALID_VERDICTS = {
    "mining_active",
    "mining_inactive_or_rehabilitated",
    "not_mining",
    "unclear",
}

DETERMINISTIC_SKLEARN_FAMILIES = {
    "LR (Handcrafted)",
    "RF (Handcrafted)",
    "GBM (Handcrafted)",
    "Dummy (prior)",
    "Logistic Regression",
    "Random Forest",
}

SENSITIVITY_WARNING_TEXT = (
    "EXPLORATORY ONLY. Removing the sites the model got wrong inflates performance, "
    "because those sites were selected through the model's errors. Do not use for model "
    "selection or as the headline result. Use the noise-rate estimate above to bound the effect."
)

LOCO_TUNING_CAVEAT = (
    "CAVEAT: Tuned configs were selected via random CV that included every country, "
    "so for LOCO they have seen the held-out country during hyperparameter tuning (mild optimism); "
    "use --config_source default to avoid this."
)


# -----------------------------------------------------------------------------
# 1. Stage 4 Model & Config Resolution
# -----------------------------------------------------------------------------
def find_latest_stage4_file(filename: str) -> Optional[str]:
    """Finds the most recent Stage 4 output artifact (`decision.json` or `best_configs.json`)."""
    s4_root = os.path.join(SCRIPT_DIR, "results", "stage4")
    if not os.path.exists(s4_root):
        return None
    # Newest REAL run by file modification time. Skips smoke_* and _* folders, which
    # would otherwise win a reverse-alphabetical sort ('s' > '2') and shadow real runs.
    hits = []
    for d in os.listdir(s4_root):
        if d.startswith("smoke_") or d.startswith("_"):
            continue
        cand = os.path.join(s4_root, d, filename)
        if os.path.isfile(cand):
            hits.append(cand)
    return max(hits, key=os.path.getmtime) if hits else None


def resolve_default_models_from_decision(
    decision_json_path: Optional[str] = None,
) -> Tuple[List[str], Optional[str]]:
    """
    Reads Stage 4 `decision.json` to select:
      1. Recommended deployed model (best attention-exposing family)
      2. Best handcrafted family
      3. Dummy (prior)
    Falls back to ['LSTM + Attention', 'RF (Handcrafted)', 'Dummy (prior)'] with a warning if missing.
    """
    path = decision_json_path if decision_json_path else find_latest_stage4_file("decision.json")
    if not path or not os.path.exists(path):
        print(
            f"[Warning] Stage 4 decision.json not found (checked: {path}). "
            "Falling back to default models: ['LSTM + Attention', 'RF (Handcrafted)', 'Dummy (prior)']."
        )
        return ["LSTM + Attention", "RF (Handcrafted)", "Dummy (prior)"], None

    with open(path, "r") as f:
        dec = json.load(f)

    rec_fam = dec.get("recommended_deployed", {}).get("family")
    if not rec_fam:
        rec_lbl = dec.get("recommended_deployed", {}).get("model")
        rec_fam = _infer_family_from_model_label(str(rec_lbl)) if rec_lbl else "LSTM + Attention"
    if rec_fam == "Ensemble" or rec_fam not in MODEL_REGISTRY:
        rec_fam = "LSTM + Attention"

    hc_lbl = dec.get("best_handcrafted", {}).get("model")
    hc_fam = _infer_family_from_model_label(str(hc_lbl)) if hc_lbl else "RF (Handcrafted)"
    if hc_fam == "Ensemble" or hc_fam not in MODEL_REGISTRY:
        hc_fam = "RF (Handcrafted)"

    models = list(dict.fromkeys([rec_fam, hc_fam, "Dummy (prior)"]))
    return models, path


def resolve_stage6_models(
    requested_models: List[str],
    config_source: str = "tuned",
    best_configs_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Resolves requested model names and tuned/default callables from the registry."""
    resolved_best = best_configs_path if best_configs_path else (
        find_latest_stage4_file("best_configs.json") if config_source == "tuned" else None
    )

    tuned_reg: Dict[str, Callable] = {}
    tuned_ok = False
    if config_source == "tuned":
        if resolved_best and os.path.exists(resolved_best):
            register_tuned_models(tuned_reg, resolved_best)
            tuned_ok = True
        else:
            print(
                f"[Warning] config_source='tuned' requested, but best_configs.json not found "
                f"(checked: {resolved_best}). Falling back to default configs."
            )
            resolved_best = None

    avail_lower = {k.lower(): k for k in MODEL_REGISTRY}
    specs = []
    for req in requested_models:
        canon = req if req in MODEL_REGISTRY else avail_lower.get(req.lower())
        if canon is None:
            raise ValueError(f"Unknown model '{req}'. Available: {list(MODEL_REGISTRY.keys())}")

        tuned_key = f"{canon} (tuned)"
        if config_source == "tuned" and tuned_ok and tuned_key in tuned_reg:
            fn = tuned_reg[tuned_key]
            c_src = "tuned"
        else:
            if config_source == "tuned" and tuned_ok and canon != "Dummy (prior)":
                print(f"[Info] '{canon}' not found in {os.path.basename(resolved_best)}; using default config.")
            fn = MODEL_REGISTRY[canon]
            c_src = "default" if config_source == "default" or canon == "Dummy (prior)" else "default_fallback"

        specs.append({
            "model": canon,
            "config_source": c_src,
            "callable": fn,
            "is_neural": FAMILY_META.get(canon, {}).get("is_neural", False),
            "is_deterministic_sklearn": canon in DETERMINISTIC_SKLEARN_FAMILIES,
        })

    return specs, resolved_best


# -----------------------------------------------------------------------------
# 2. Part A1: Leave-One-Country-Out Seed Helper & Execution
# -----------------------------------------------------------------------------
def compute_loco_seed(base_seed: int, seed_idx: int, heldout_country: str) -> int:
    """Deterministic seed derived strictly from (base_seed, seed_idx, heldout_country)."""
    key = f"loco_{base_seed}_{seed_idx}_{heldout_country}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") % (2**31 - 1)


def check_loco_country_eligibility(
    countries: np.ndarray,
    y: np.ndarray,
    heldout_country: str,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    min_country_n: int = 20,
    min_per_class: int = 5,
) -> Tuple[bool, Optional[str]]:
    """Checks whether `heldout_country` qualifies as a held-out LOCO test fold."""
    n_te = len(te_idx)
    n_pos_te = int(np.sum(y[te_idx] == 1))
    n_neg_te = n_te - n_pos_te
    n_pos_tr = int(np.sum(y[tr_idx] == 1))
    n_neg_tr = len(tr_idx) - n_pos_tr

    if n_te < min_country_n or n_pos_te < min_per_class or n_neg_te < min_per_class:
        return False, (
            f"Skipping held-out test country '{heldout_country}' (n={n_te}, mining={n_pos_te}, "
            f"non_mining={n_neg_te} < min_country_n={min_country_n} or < {min_per_class}/class); "
            f"kept in training only."
        )
    if n_pos_tr == 0 or n_neg_tr == 0:
        return False, (
            f"Skipping held-out test country '{heldout_country}': remaining training set lacks both classes."
        )
    return True, None


# -----------------------------------------------------------------------------
# 3. Part A2: Analyses A-F (Per-Country, Macro/Pooled, Gap, Calibration, Errors)
# -----------------------------------------------------------------------------
def _stratified_bootstrap_within_country(
    y_true: np.ndarray,
    reps_preds: List[np.ndarray],
    n_bootstraps: int,
    seed: int,
    threshold: float = 0.5,
) -> Dict[str, Tuple[float, float]]:
    """
    Stratified within-class bootstrap for a single held-out country.
    Resamples positive and negative indices independently with replacement, averaging
    each metric across seed replicates (`reps_preds`).
    """
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {k: (np.nan, np.nan) for k in ("roc_auc", "pr_auc", "f1", "precision", "recall", "specificity")}

    rng = np.random.default_rng(seed)
    boot_aucs = np.zeros(n_bootstraps)
    boot_f1s = np.zeros(n_bootstraps)

    for b in range(n_bootstraps):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])

        aucs_r, f1s_r = [], []
        for yp in reps_preds:
            yt_b = y_true[b_idx]
            yp_b = yp[b_idx]
            aucs_r.append(_fast_auc(yt_b, yp_b))
            pred_b = (yp_b >= threshold).astype(int)
            tp = np.sum((pred_b == 1) & (yt_b == 1))
            fp = np.sum((pred_b == 1) & (yt_b == 0))
            fn = np.sum((pred_b == 0) & (yt_b == 1))
            denom = 2 * tp + fp + fn
            f1s_r.append(float(2 * tp / denom) if denom > 0 else 0.0)
        boot_aucs[b] = np.nanmean(aucs_r)
        boot_f1s[b] = np.nanmean(f1s_r)

    return {
        "roc_auc": (float(np.nanpercentile(boot_aucs, 2.5)), float(np.nanpercentile(boot_aucs, 97.5))),
        "f1": (float(np.nanpercentile(boot_f1s, 2.5)), float(np.nanpercentile(boot_f1s, 97.5))),
        "_boot_aucs": boot_aucs,
        "_boot_f1s": boot_f1s,
    }


def compute_loco_country_and_summary(
    loco_oof_df: pd.DataFrame,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[Tuple[str, str], np.ndarray]]:
    """
    Analysis A:
      - `loco_per_country.csv`: per (model, heldout_country) metrics with stratified within-country bootstrap 95% CIs.
      - `loco_summary.csv`: macro-average AUC across valid countries (independent per-country stratified bootstrap)
        and pooled AUC (with explicit warning about cross-country scale mixing).
    Handles single-class held-out groups safely by returning NaN and excluding NaNs from macro-average.
    """
    models = sorted(loco_oof_df["model"].unique())
    countries = sorted(loco_oof_df["heldout_country"].unique())

    per_country_rows = []
    macro_rows = []
    country_boot_aucs: Dict[Tuple[str, str], np.ndarray] = {}

    for model in models:
        sub_m = loco_oof_df[loco_oof_df["model"] == model]
        valid_macro_aucs = []
        valid_macro_boots = []
        valid_countries_used = []

        for country in countries:
            sub_c = sub_m[sub_m["heldout_country"] == country]
            if len(sub_c) == 0:
                continue

            locs = np.array(sorted(sub_c["location_id"].unique()))
            loc_to_pos = {lid: i for i, lid in enumerate(locs)}
            seeds = sorted(sub_c["seed"].unique())

            # Align arrays per seed replicate
            y_true = np.zeros(len(locs), dtype=int)
            first_seed = sub_c[sub_c["seed"] == seeds[0]]
            for r in first_seed.itertuples():
                y_true[loc_to_pos[r.location_id]] = int(r.y_true)

            n_train = int(first_seed["n_train"].iloc[0]) if "n_train" in first_seed.columns else 0
            n_mining = int(np.sum(y_true == 1))
            n_nonmining = int(np.sum(y_true == 0))

            reps_preds = []
            rep_metrics_list = []
            for s in seeds:
                sub_s = sub_c[sub_c["seed"] == s]
                yp = np.zeros(len(locs), dtype=float)
                for r in sub_s.itertuples():
                    yp[loc_to_pos[r.location_id]] = float(r.y_prob)
                reps_preds.append(yp)

                met = calculate_metrics(y_true, yp, threshold=threshold)
                y_pred_bin = (yp >= threshold).astype(int)
                tn = int(np.sum((y_pred_bin == 0) & (y_true == 0)))
                spec = float(tn / n_nonmining) if n_nonmining > 0 else np.nan
                met["specificity"] = spec
                rep_metrics_list.append(met)

            rm_df = pd.DataFrame(rep_metrics_list)
            mean_auc = float(rm_df["roc_auc"].mean())
            mean_pr = float(rm_df["pr_auc"].mean())
            mean_f1 = float(rm_df["f1"].mean())
            mean_prec = float(rm_df["precision"].mean())
            mean_rec = float(rm_df["recall"].mean())
            mean_spec = float(rm_df["specificity"].mean())

            c_seed = compute_loco_seed(base_seed, 0, str(country))
            boot_info = _stratified_bootstrap_within_country(
                y_true, reps_preds, n_bootstraps=n_bootstraps, seed=c_seed, threshold=threshold
            )
            auc_lo, auc_hi = boot_info["roc_auc"]
            f1_lo, f1_hi = boot_info["f1"]

            if not np.isnan(mean_auc) and "_boot_aucs" in boot_info:
                valid_macro_aucs.append(mean_auc)
                valid_macro_boots.append(boot_info["_boot_aucs"])
                valid_countries_used.append(str(country))
                country_boot_aucs[(model, str(country))] = boot_info["_boot_aucs"]

            per_country_rows.append({
                "model": model,
                "heldout_country": str(country),
                "n_seeds": len(seeds),
                "n_train": n_train,
                "n_mining": n_mining,
                "n_nonmining": n_nonmining,
                "roc_auc": mean_auc,
                "roc_auc_ci_lower": auc_lo,
                "roc_auc_ci_upper": auc_hi,
                "roc_auc_display": f"{mean_auc:.3f} [{auc_lo:.3f}, {auc_hi:.3f}]" if not np.isnan(mean_auc) else "NaN",
                "pr_auc": mean_pr,
                "f1": mean_f1,
                "f1_ci_lower": f1_lo,
                "f1_ci_upper": f1_hi,
                "precision": mean_prec,
                "recall": mean_rec,
                "specificity": mean_spec,
            })

        # Macro-average across valid countries (independent per-country stratified bootstrap)
        if valid_macro_aucs:
            macro_auc = float(np.mean(valid_macro_aucs))
            macro_boot = np.mean(np.column_stack(valid_macro_boots), axis=1)
            m_lo = float(np.percentile(macro_boot, 2.5))
            m_hi = float(np.percentile(macro_boot, 97.5))
        else:
            macro_auc, m_lo, m_hi = np.nan, np.nan, np.nan

        # Pooled AUC over all held-out predictions (with scale-mixing caveat)
        pool_seeds = sorted(sub_m["seed"].unique())
        pool_aucs = []
        for s in pool_seeds:
            ss = sub_m[sub_m["seed"] == s]
            pool_aucs.append(_fast_auc(ss["y_true"].values.astype(int), ss["y_prob"].values.astype(float)))
        pooled_auc = float(np.nanmean(pool_aucs)) if pool_aucs else np.nan

        macro_rows.append({
            "model": model,
            "n_countries_used": len(valid_countries_used),
            "countries_used": ",".join(valid_countries_used),
            "macro_roc_auc": macro_auc,
            "macro_ci_lower": m_lo,
            "macro_ci_upper": m_hi,
            "macro_auc_display": f"{macro_auc:.3f} [{m_lo:.3f}, {m_hi:.3f}]" if not np.isnan(macro_auc) else "NaN",
            "pooled_roc_auc": pooled_auc,
            "pooled_warning": "pooled AUC mixes country-specific score scales; prefer the macro-average",
        })

    return pd.DataFrame(per_country_rows), pd.DataFrame(macro_rows), country_boot_aucs


def _match_cv_model_label(loco_model: str, cv_df: pd.DataFrame) -> Optional[str]:
    """Matches a Stage 6 model name to the corresponding model column in `--cv_oof`."""
    cv_models = sorted(cv_df["model"].unique())
    if loco_model in cv_models:
        return loco_model

    # Exact prefix match e.g. 'RF (Handcrafted) [r2_...]'
    candidates = [m for m in cv_models if _infer_family_from_model_label(str(m)) == loco_model]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # If multiple Stage 4 Phase 2 candidates exist for this family, pick highest mean AUC
    best_m, best_auc = candidates[0], -1.0
    for c in candidates:
        sub = cv_df[cv_df["model"] == c]
        auc = _fast_auc(sub["y_true"].values.astype(int), sub["y_prob"].values.astype(float))
        if not np.isnan(auc) and auc > best_auc:
            best_auc, best_m = auc, c
    return best_m


def compute_loco_vs_random_gap(
    loco_oof_df: pd.DataFrame,
    cv_oof_df: pd.DataFrame,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
) -> pd.DataFrame:
    """
    Analysis B: Paired comparison between random k-fold CV (AUC_random) and LOCO (AUC_loco)
    on identical locations per country.
    Note: Training set sizes differ slightly between schemes (random 80% of all countries vs
    100% of remaining countries), so the gap estimates practical geographic transfer cost.
    """
    models = sorted(loco_oof_df["model"].unique())
    rows = []

    for model in models:
        cv_m_label = _match_cv_model_label(model, cv_oof_df)
        if cv_m_label is None:
            continue

        sub_loco_m = loco_oof_df[loco_oof_df["model"] == model]
        sub_cv_m = cv_oof_df[cv_oof_df["model"] == cv_m_label]
        shared_countries = sorted(set(sub_loco_m["heldout_country"].unique()) & set(sub_cv_m["country"].unique()))

        macro_boot_gaps = []
        country_gaps = []

        for country in shared_countries:
            sc_l = sub_loco_m[sub_loco_m["heldout_country"] == country]
            sc_c = sub_cv_m[sub_cv_m["country"] == country]
            shared_locs = sorted(set(sc_l["location_id"].astype(str)) & set(sc_c["location_id"].astype(str)))
            if not shared_locs:
                continue

            loc_to_idx = {lid: i for i, lid in enumerate(shared_locs)}
            n_c = len(shared_locs)
            y_c = np.zeros(n_c, dtype=int)

            # Collect replicates from LOCO (seeds) and Random CV (repeats)
            loco_seeds = sorted(sc_l["seed"].unique())
            cv_reps = sorted(sc_c["repeat"].unique()) if "repeat" in sc_c.columns else [0]

            first_l = sc_l[sc_l["seed"] == loco_seeds[0]]
            for r in first_l.itertuples():
                if str(r.location_id) in loc_to_idx:
                    y_c[loc_to_idx[str(r.location_id)]] = int(r.y_true)

            pos_idx = np.where(y_c == 1)[0]
            neg_idx = np.where(y_c == 0)[0]
            if len(pos_idx) == 0 or len(neg_idx) == 0:
                continue

            loco_preds = []
            for s in loco_seeds:
                arr = np.zeros(n_c, dtype=float)
                for r in sc_l[sc_l["seed"] == s].itertuples():
                    lid = str(r.location_id)
                    if lid in loc_to_idx:
                        arr[loc_to_idx[lid]] = float(r.y_prob)
                loco_preds.append(arr)

            cv_preds = []
            for rep in cv_reps:
                arr = np.zeros(n_c, dtype=float)
                sub_rep = sc_c[sc_c["repeat"] == rep] if "repeat" in sc_c.columns else sc_c
                for r in sub_rep.itertuples():
                    lid = str(r.location_id)
                    if lid in loc_to_idx:
                        arr[loc_to_idx[lid]] = float(r.y_prob)
                cv_preds.append(arr)

            auc_loco = float(np.mean([_fast_auc(y_c, p) for p in loco_preds]))
            auc_cv = float(np.mean([_fast_auc(y_c, p) for p in cv_preds]))
            gap_mean = auc_cv - auc_loco

            # Paired stratified bootstrap using IDENTICAL location indices across both OOF files
            rng = np.random.default_rng(compute_loco_seed(base_seed, 99, str(country)))
            b_gaps = np.zeros(n_bootstraps)
            for b in range(n_bootstraps):
                b_idx = np.concatenate([
                    rng.choice(pos_idx, size=len(pos_idx), replace=True),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True),
                ])
                yt_b = y_c[b_idx]
                a_cv = float(np.mean([_fast_auc(yt_b, p[b_idx]) for p in cv_preds]))
                a_lo = float(np.mean([_fast_auc(yt_b, p[b_idx]) for p in loco_preds]))
                b_gaps[b] = a_cv - a_lo

            ci_l = float(np.percentile(b_gaps, 2.5))
            ci_u = float(np.percentile(b_gaps, 97.5))
            p_pos = float(np.mean(b_gaps > 0))
            verdict_raw = compute_verdict(ci_l, ci_u, positive_label="LOCO_lower", negative_label="LOCO_higher")
            verdict_text = (
                "LOCO is significantly lower (geographic shift hurts)" if verdict_raw == "LOCO_lower"
                else ("LOCO is significantly higher" if verdict_raw == "LOCO_higher" else "inconclusive (no clear shift penalty)")
            )

            country_gaps.append(gap_mean)
            macro_boot_gaps.append(b_gaps)
            rows.append({
                "model": model,
                "cv_matched_model": cv_m_label,
                "country": str(country),
                "auc_random_cv": auc_cv,
                "auc_loco": auc_loco,
                "gap_random_minus_loco": gap_mean,
                "ci_95_lower": ci_l,
                "ci_95_upper": ci_u,
                "prob_random_gt_loco": p_pos,
                "verdict": verdict_text,
                "summary_display": f"{gap_mean:+.3f} [{ci_l:+.3f}, {ci_u:+.3f}]",
            })

        if macro_boot_gaps:
            m_boot = np.mean(np.column_stack(macro_boot_gaps), axis=1)
            m_gap = float(np.mean(country_gaps))
            m_l = float(np.percentile(m_boot, 2.5))
            m_u = float(np.percentile(m_boot, 97.5))
            m_v = compute_verdict(m_l, m_u, positive_label="LOCO_lower", negative_label="LOCO_higher")
            m_vt = (
                "LOCO is significantly lower (geographic shift hurts)" if m_v == "LOCO_lower"
                else ("LOCO is significantly higher" if m_v == "LOCO_higher" else "inconclusive (no clear shift penalty)")
            )
            rows.append({
                "model": model,
                "cv_matched_model": cv_m_label,
                "country": "MACRO_AVERAGE",
                "auc_random_cv": np.nan,
                "auc_loco": np.nan,
                "gap_random_minus_loco": m_gap,
                "ci_95_lower": m_l,
                "ci_95_upper": m_u,
                "prob_random_gt_loco": float(np.mean(m_boot > 0)),
                "verdict": m_vt,
                "summary_display": f"{m_gap:+.3f} [{m_l:+.3f}, {m_u:+.3f}]",
            })

    return pd.DataFrame(rows)


def compute_calibration_and_plot(
    loco_oof_df: pd.DataFrame,
    output_plot_path: str,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Analysis C: Calibration under geographic shift per (model, heldout_country) + reliability plot.
    Emits warnings when AUC > 0.80 yet F1@0.5 < 0.50 ("ranking is fine but threshold does not transfer").
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Average probabilities across seeds per (model, heldout_country, location_id)
    loc_avg = (
        loco_oof_df.groupby(["model", "heldout_country", "location_id"], as_index=False)
        .agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))
    )

    rows = []
    warnings_list = []
    for (model, country), grp in loc_avg.groupby(["model", "heldout_country"]):
        yt = grp["y_true"].values.astype(int)
        yp = grp["y_prob"].values.astype(float)
        met = calculate_metrics(yt, yp, threshold=threshold)
        brier = float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0))) if len(yt) > 0 else np.nan
        pred_pos_share = float(np.mean(yp >= threshold))
        base_rate = float(np.mean(yt))
        mean_prob = float(np.mean(yp))

        row = {
            "model": model,
            "heldout_country": str(country),
            "n_locations": len(yt),
            "base_rate": base_rate,
            "mean_pred_prob": mean_prob,
            "brier_score": brier,
            "pred_pos_rate_05": pred_pos_share,
            "roc_auc": met["roc_auc"],
            "f1_at_05": met["f1"],
        }
        rows.append(row)

        if (
            model != "Dummy (prior)"
            and not np.isnan(met["roc_auc"]) and met["roc_auc"] > 0.8
            and not np.isnan(met["f1"]) and met["f1"] < 0.5
        ):
            w_msg = (
                f"[Calibration Warning] {model} in {country}: AUC={met['roc_auc']:.3f} > 0.8, "
                f"F1@0.5={met['f1']:.3f} < 0.5 — ranking is fine but the 0.5 threshold does not transfer."
            )
            warnings_list.append(w_msg)

    cal_df = pd.DataFrame(rows)

    # Plot reliability diagram (5 quantile bins per model, one line per country)
    plot_models = [m for m in sorted(loc_avg["model"].unique()) if m != "Dummy (prior)"]
    if not plot_models:
        plot_models = sorted(loc_avg["model"].unique())

    if plot_models:
        fig, axes = plt.subplots(1, len(plot_models), figsize=(6.2 * len(plot_models), 5.2), squeeze=False)
        countries = sorted(loc_avg["heldout_country"].unique())
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

        for col_idx, model in enumerate(plot_models):
            ax = axes[0, col_idx]
            sub_m = loc_avg[loc_avg["model"] == model]
            # Equal-count quantile bin edges pooled over countries
            _, bin_edges = pd.qcut(sub_m["y_prob"], q=5, retbins=True, duplicates="drop")
            if len(bin_edges) < 2:
                bin_edges = np.linspace(0.0, 1.0, 6)

            ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect calibration")

            for c_i, c in enumerate(countries):
                sub_c = sub_m[sub_m["heldout_country"] == c]
                if len(sub_c) == 0:
                    continue
                col = palette[c_i % len(palette)]
                bins = pd.cut(sub_c["y_prob"], bins=bin_edges, include_lowest=True)
                grouped = sub_c.groupby(bins, observed=False)

                xs, ys, ns = [], [], []
                for _, bgrp in grouped:
                    if len(bgrp) == 0:
                        continue
                    xs.append(float(bgrp["y_prob"].mean()))
                    ys.append(float(bgrp["y_true"].mean()))
                    ns.append(len(bgrp))

                if xs:
                    ax.plot(xs, ys, "-", color=col, alpha=0.8, label=str(c))
                    for xv, yv, nv in zip(xs, ys, ns):
                        if nv >= 10:
                            ax.scatter([xv], [yv], color=col, s=45, zorder=4)
                        else:
                            # Mark sparse bins (<10 sites) with hollow circle
                            ax.scatter([xv], [yv], facecolors="none", edgecolors=col, s=55, linewidths=1.5, zorder=4)

            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlabel("Mean Predicted Probability (Quantile Bins)")
            ax.set_ylabel("Observed Mining Share")
            ax.set_title(f"{model}\n(Hollow markers: bin n < 10)")
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="upper left", fontsize=8)

        plt.tight_layout()
        plt.savefig(output_plot_path, dpi=150)
        plt.close(fig)

    return cal_df, warnings_list


def compute_breakdowns_and_fp_matrix(
    loco_oof_df: pd.DataFrame,
    cv_oof_df: Optional[pd.DataFrame],
    heatmap_path: str,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Analysis D:
      - `breakdown_country.csv`: side-by-side LOCO vs Random-CV per-country metrics.
      - `breakdown_landcover.csv`: specificity, n, FP rate per negative land-cover class + mining recall.
      - `fp_rate_matrix.csv` & `fp_rate_heatmap.png`: Country x Land-cover FP rate (cells with n<5 as NaN).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _one_scheme_breakdowns(df: pd.DataFrame, scheme: str, country_col: str, rep_col: str):
        c_rows, lc_rows = [], []
        models = sorted(df["model"].unique())
        reps = sorted(df[rep_col].unique())
        countries = sorted(c for c in df[country_col].unique() if pd.notna(c) and str(c) != "")
        valid_lc = sorted(
            str(lc) for lc in df["land_cover_class"].unique()
            if pd.notna(lc) and str(lc) not in ("", "nan", "None")
        )

        for m in models:
            sub_m = df[df["model"] == m]
            for c in countries:
                sub_c = sub_m[sub_m[country_col] == c]
                if len(sub_c) == 0:
                    continue
                ulocs = sub_c.drop_duplicates(subset=["location_id"])
                n_m = int((ulocs["y_true"] == 1).sum())
                n_nm = int((ulocs["y_true"] == 0).sum())
                aucs, f1s = [], []
                for r in reps:
                    sr = sub_c[sub_c[rep_col] == r]
                    if len(sr) > 0:
                        met = calculate_metrics(sr["y_true"].values, sr["y_prob"].values, threshold=threshold)
                        if not np.isnan(met["roc_auc"]):
                            aucs.append(met["roc_auc"])
                        f1s.append(met["f1"])
                c_rows.append({
                    "scheme": scheme, "model": m, "country": str(c),
                    "n_mining": n_m, "n_nonmining": n_nm,
                    "roc_auc": float(np.mean(aucs)) if aucs else np.nan,
                    "f1": float(np.mean(f1s)) if f1s else np.nan,
                })

            for lc in valid_lc:
                sub_lc = sub_m[(sub_m["land_cover_class"] == lc) & (sub_m["y_true"] == 0)]
                if len(sub_lc) == 0:
                    continue
                n_locs = sub_lc["location_id"].nunique()
                specs = []
                for r in reps:
                    sr = sub_lc[sub_lc[rep_col] == r]
                    if len(sr) > 0:
                        specs.append(float(np.mean(sr["y_prob"] < threshold)))
                sp_mean = float(np.mean(specs)) if specs else np.nan
                lc_rows.append({
                    "scheme": scheme, "model": m, "category": "Non-Mining Land Cover",
                    "class_name": lc, "n_locations": n_locs,
                    "specificity": sp_mean, "fp_rate": 1.0 - sp_mean if not np.isnan(sp_mean) else np.nan,
                    "recall_mining": np.nan,
                })

            sub_mine = sub_m[sub_m["y_true"] == 1]
            if len(sub_mine) > 0:
                recs = []
                for r in reps:
                    sr = sub_mine[sub_mine[rep_col] == r]
                    if len(sr) > 0:
                        recs.append(float(np.mean(sr["y_prob"] >= threshold)))
                lc_rows.append({
                    "scheme": scheme, "model": m, "category": "Mining Sites (All)",
                    "class_name": "mining", "n_locations": sub_mine["location_id"].nunique(),
                    "specificity": np.nan, "fp_rate": np.nan,
                    "recall_mining": float(np.mean(recs)) if recs else np.nan,
                })

        return c_rows, lc_rows

    c_all, lc_all = _one_scheme_breakdowns(loco_oof_df, "LOCO", "heldout_country", "seed")

    if cv_oof_df is not None and len(cv_oof_df) > 0:
        # Filter cv_oof to matched models only for clean side-by-side comparison
        matched_rows = []
        for lm in sorted(loco_oof_df["model"].unique()):
            cm = _match_cv_model_label(lm, cv_oof_df)
            if cm:
                sub = cv_oof_df[cv_oof_df["model"] == cm].copy()
                sub["model"] = lm
                matched_rows.append(sub)
        if matched_rows:
            cv_sub = pd.concat(matched_rows, ignore_index=True)
            rep_c = "repeat" if "repeat" in cv_sub.columns else "seed"
            if rep_c not in cv_sub.columns:
                cv_sub[rep_c] = 0
            c_cv, lc_cv = _one_scheme_breakdowns(cv_sub, "Random CV", "country", rep_c)
            c_all.extend(c_cv)
            lc_all.extend(lc_cv)

    # Country x Land-Cover FP rate matrix on LOCO negatives
    neg_loco = (
        loco_oof_df[loco_oof_df["y_true"] == 0]
        .groupby(["model", "heldout_country", "land_cover_class", "location_id"], as_index=False)["y_prob"]
        .mean()
    )
    neg_loco["is_fp"] = (neg_loco["y_prob"] >= threshold).astype(float)

    fp_rows = []
    for (m, c, lc), grp in neg_loco.groupby(["model", "heldout_country", "land_cover_class"]):
        if pd.isna(lc) or str(lc) in ("", "nan", "None"):
            continue
        n_cell = len(grp)
        fp_rate = float(grp["is_fp"].mean()) if n_cell >= 5 else np.nan
        fp_rows.append({
            "model": m, "country": str(c), "land_cover_class": str(lc),
            "n_locations": n_cell, "fp_rate": fp_rate,
        })
    fp_matrix_df = pd.DataFrame(fp_rows)

    # Plot heatmap for non-Dummy models
    plot_models = [m for m in sorted(loco_oof_df["model"].unique()) if m != "Dummy (prior)"]
    if not plot_models:
        plot_models = sorted(loco_oof_df["model"].unique())

    if len(fp_matrix_df) > 0 and plot_models:
        fig, axes = plt.subplots(1, len(plot_models), figsize=(7.0 * len(plot_models), 5.0), squeeze=False)
        for idx, m in enumerate(plot_models):
            ax = axes[0, idx]
            sub_fp = fp_matrix_df[fp_matrix_df["model"] == m]
            if len(sub_fp) == 0:
                continue
            piv_val = sub_fp.pivot(index="country", columns="land_cover_class", values="fp_rate")
            piv_n = sub_fp.pivot(index="country", columns="land_cover_class", values="n_locations").fillna(0).astype(int)

            im = ax.imshow(piv_val.values, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_xticks(np.arange(len(piv_val.columns)))
            ax.set_xticklabels(piv_val.columns, rotation=30, ha="right", fontsize=8.5)
            ax.set_yticks(np.arange(len(piv_val.index)))
            ax.set_yticklabels(piv_val.index, fontsize=9)
            ax.set_title(f"{m}\nLOCO False-Positive Rate (n<5 masked)")

            for r_i in range(piv_val.shape[0]):
                for c_i in range(piv_val.shape[1]):
                    v = piv_val.values[r_i, c_i]
                    n_c = piv_n.values[r_i, c_i]
                    txt = f"NaN\n(n={n_c})" if np.isnan(v) else f"{v:.2f}\n(n={n_c})"
                    txt_col = "white" if (not np.isnan(v) and v > 0.6) else "black"
                    ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=8, color=txt_col)

        plt.tight_layout()
        plt.savefig(heatmap_path, dpi=150)
        plt.close(fig)

    return pd.DataFrame(c_all), pd.DataFrame(lc_all), fp_matrix_df


def compute_hard_sites(
    loco_oof_df: pd.DataFrame,
    cv_oof_df: Optional[pd.DataFrame],
    locations_df: pd.DataFrame,
    cleaning_report_df: Optional[pd.DataFrame] = None,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analysis E: Computes `consistent_error_score` across main (non-Dummy) models and schemes
    (LOCO + Random CV when available), ranks hardest sites, and retains per-location averaged
    predictions for downstream error profiling and blind audit comparison.
    """
    main_models = [m for m in sorted(loco_oof_df["model"].unique()) if m != "Dummy (prior)"]
    if not main_models:
        main_models = sorted(loco_oof_df["model"].unique())

    # 1. Average LOCO probabilities over seeds per (model, location_id)
    loco_avg = (
        loco_oof_df[loco_oof_df["model"].isin(main_models)]
        .groupby(["model", "location_id"], as_index=False)
        .agg(y_true=("y_true", "first"), p_loco=("y_prob", "mean"))
    )
    loco_avg["scheme"] = "LOCO"
    loco_avg = loco_avg.rename(columns={"p_loco": "p"})

    records = [loco_avg]

    # 2. Average Random-CV probabilities over repeats per (matched model, location_id)
    if cv_oof_df is not None and len(cv_oof_df) > 0:
        for m in main_models:
            cm = _match_cv_model_label(m, cv_oof_df)
            if cm is None:
                continue
            sub_cv = (
                cv_oof_df[cv_oof_df["model"] == cm]
                .groupby("location_id", as_index=False)
                .agg(y_true=("y_true", "first"), p=("y_prob", "mean"))
            )
            sub_cv["model"] = m
            sub_cv["scheme"] = "Random CV"
            records.append(sub_cv[["model", "location_id", "y_true", "p", "scheme"]])

    combined = pd.concat(records, ignore_index=True)
    combined["abs_err"] = np.abs(combined["y_true"].astype(float) - combined["p"].astype(float))
    combined["misclassified"] = ((combined["p"] >= threshold).astype(int) != combined["y_true"].astype(int)).astype(float)

    loc_agg = (
        combined.groupby("location_id", as_index=False)
        .agg(
            label=("y_true", "first"),
            consistent_error_score=("abs_err", "mean"),
            share_misclassified=("misclassified", "mean"),
            mean_prob_all=("p", "mean"),
            n_evaluations=("p", "count"),
        )
    )

    def _err_type(row):
        y_val = int(row["label"])
        mp = float(row["mean_prob_all"])
        if y_val == 1 and mp < threshold:
            return "false_negative"
        elif y_val == 0 and mp >= threshold:
            return "false_positive"
        elif y_val == 1:
            return "true_positive"
        return "true_negative"

    loc_agg["type"] = loc_agg.apply(_err_type, axis=1)

    # Merge location metadata (country, land_cover_class, maps_link)
    meta_cols = ["location_id", "country", "land_cover_class", "maps_link"]
    avail_meta = [c for c in meta_cols if c in locations_df.columns]
    loc_meta = locations_df[avail_meta].copy()
    loc_meta["location_id"] = loc_meta["location_id"].astype(str)
    loc_agg["location_id"] = loc_agg["location_id"].astype(str)
    hard_df = loc_agg.merge(loc_meta, on="location_id", how="left")

    # Optional cleaning_report join for missing_ndvi
    if cleaning_report_df is not None and "location_id" in cleaning_report_df.columns:
        cr_sub = cleaning_report_df[["location_id", "missing_ndvi"]].copy()
        cr_sub["location_id"] = cr_sub["location_id"].astype(str)
        hard_df = hard_df.merge(cr_sub, on="location_id", how="left")
    else:
        hard_df["missing_ndvi"] = np.nan

    cols_order = [
        "location_id", "country", "land_cover_class", "label", "type",
        "consistent_error_score", "share_misclassified", "mean_prob_all",
        "missing_ndvi", "maps_link", "n_evaluations",
    ]
    existing_cols = [c for c in cols_order if c in hard_df.columns]
    hard_df = hard_df[existing_cols].sort_values("consistent_error_score", ascending=False).reset_index(drop=True)

    return hard_df, combined


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """
    Computes Cliff's delta effect size between arrays x and y:
      delta = (count(x_i > y_j) - count(x_i < y_j)) / (len(x) * len(y))
    Returns +1.0 if all x > y, -1.0 if all x < y, 0.0 if balanced.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def compute_error_profiles(
    combined_model_preds: pd.DataFrame,
    dataset: Dict[str, Any],
    output_plot_path: str,
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Analysis F: Computes handcrafted feature error profiles (TP, FN, TN, FP) per model,
    Cliff's delta and Mann-Whitney U p-value (descriptive only; no multiple-testing claim),
    and generates 2x2 unscaled NDVI/VH monthly profile plots.
    Skips groups/comparisons with < 5 sites and reports them cleanly.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = dataset["X"]
    feature_names = dataset["feature_names"]
    lids = [str(x) for x in dataset["location_ids"]]
    lid_to_idx = {lid: i for i, lid in enumerate(lids)}

    X_hc, hc_names = extract_handcrafted_safe(X, feature_names=feature_names)

    # Resolve unscaled raw NDVI & VH channels dynamically by name
    fnames_low = [str(f).lower() for f in feature_names]
    ndvi_ch = next(i for i, s in enumerate(fnames_low) if s == "ndvi" or ("ndvi" in s and not s.startswith("delta_") and not s.startswith("roll")))
    vh_ch = next(i for i, s in enumerate(fnames_low) if s in ("vh_backscatter", "vh") or ("vh" in s and not s.startswith("delta_") and not s.startswith("roll")))

    # Average predictions over schemes (LOCO & Random CV) per (model, location_id)
    avg_by_model = (
        combined_model_preds.groupby(["model", "location_id"], as_index=False)
        .agg(y_true=("y_true", "first"), y_prob=("p", "mean"))
    )

    profile_rows = []
    console_notes = []
    models = sorted(avg_by_model["model"].unique())

    for model in models:
        sub = avg_by_model[avg_by_model["model"] == model]
        groups: Dict[str, List[int]] = {"TP": [], "FN": [], "TN": [], "FP": []}
        for row in sub.itertuples():
            lid = str(row.location_id)
            if lid not in lid_to_idx:
                continue
            idx = lid_to_idx[lid]
            yt = int(row.y_true)
            yp_bin = int(float(row.y_prob) >= threshold)
            if yt == 1 and yp_bin == 1:
                groups["TP"].append(idx)
            elif yt == 1 and yp_bin == 0:
                groups["FN"].append(idx)
            elif yt == 0 and yp_bin == 0:
                groups["TN"].append(idx)
            else:
                groups["FP"].append(idx)

        counts_str = ", ".join(f"{g}={len(idxs)}" for g, idxs in groups.items())
        console_notes.append(f"[Error Profile] {model} group counts: {counts_str}")

        skip_fn_tp = len(groups["FN"]) < 5 or len(groups["TP"]) < 5
        skip_fp_tn = len(groups["FP"]) < 5 or len(groups["TN"]) < 5
        if skip_fn_tp:
            console_notes.append(f"  Skipping {model} FN vs TP feature comparison (n<5: FN={len(groups['FN'])}, TP={len(groups['TP'])}).")
        if skip_fp_tn:
            console_notes.append(f"  Skipping {model} FP vs TN feature comparison (n<5: FP={len(groups['FP'])}, TN={len(groups['TN'])}).")

        for f_i, fname in enumerate(hc_names):
            meds = {
                g: float(np.median(X_hc[idxs, f_i])) if len(idxs) > 0 else np.nan
                for g, idxs in groups.items()
            }

            if not skip_fn_tp:
                fn_vals, tp_vals = X_hc[groups["FN"], f_i], X_hc[groups["TP"], f_i]
                cd_fn_tp = cliffs_delta(fn_vals, tp_vals)
                _, p_fn_tp = mannwhitneyu(fn_vals, tp_vals, alternative="two-sided")
            else:
                cd_fn_tp, p_fn_tp = np.nan, np.nan

            if not skip_fp_tn:
                fp_vals, tn_vals = X_hc[groups["FP"], f_i], X_hc[groups["TN"], f_i]
                cd_fp_tn = cliffs_delta(fp_vals, tn_vals)
                _, p_fp_tn = mannwhitneyu(fp_vals, tn_vals, alternative="two-sided")
            else:
                cd_fp_tn, p_fp_tn = np.nan, np.nan

            profile_rows.append({
                "model": model,
                "feature": fname,
                "n_TP": len(groups["TP"]),
                "n_FN": len(groups["FN"]),
                "n_TN": len(groups["TN"]),
                "n_FP": len(groups["FP"]),
                "median_TP": meds["TP"],
                "median_FN": meds["FN"],
                "cliffs_delta_FN_vs_TP": cd_fn_tp,
                "mannwhitney_p_FN_vs_TP": float(p_fn_tp) if not np.isnan(p_fn_tp) else np.nan,
                "median_TN": meds["TN"],
                "median_FP": meds["FP"],
                "cliffs_delta_FP_vs_TN": cd_fp_tn,
                "mannwhitney_p_FP_vs_TN": float(p_fp_tn) if not np.isnan(p_fp_tn) else np.nan,
                "note": "Descriptive only; no multiple-testing correction applied.",
            })

    # Plot 2x2 median +/- IQR unscaled time-series for primary (first) model
    if models:
        prim_m = models[0]
        sub_p = avg_by_model[avg_by_model["model"] == prim_m]
        p_groups: Dict[str, List[int]] = {"TP": [], "FN": [], "TN": [], "FP": []}
        for row in sub_p.itertuples():
            lid = str(row.location_id)
            if lid in lid_to_idx:
                yt, yp_b = int(row.y_true), int(float(row.y_prob) >= threshold)
                key = ("TP" if yp_b else "FN") if yt == 1 else ("FP" if yp_b else "TN")
                p_groups[key].append(lid_to_idx[lid])

        months = np.arange(1, X.shape[1] + 1)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        panel_specs = [
            (0, 0, ndvi_ch, "NDVI", [("TP", "#2ca02c"), ("FN", "#d62728")], "Mining Sites: NDVI (TP vs FN)"),
            (0, 1, ndvi_ch, "NDVI", [("TN", "#1f77b4"), ("FP", "#ff7f0e")], "Non-Mining Sites: NDVI (TN vs FP)"),
            (1, 0, vh_ch, "VH (dB)", [("TP", "#2ca02c"), ("FN", "#d62728")], "Mining Sites: VH Backscatter (TP vs FN)"),
            (1, 1, vh_ch, "VH (dB)", [("TN", "#1f77b4"), ("FP", "#ff7f0e")], "Non-Mining Sites: VH Backscatter (TN vs FP)"),
        ]
        for r_i, c_i, ch_idx, ylab, gpair, title in panel_specs:
            ax = axes[r_i, c_i]
            for gname, gcol in gpair:
                idxs = p_groups[gname]
                if len(idxs) < 5:
                    ax.plot([], [], label=f"{gname} (n={len(idxs)}, skipped <5)", color=gcol, linestyle=":")
                    continue
                vals = X[idxs, :, ch_idx]
                med = np.median(vals, axis=0)
                q25 = np.percentile(vals, 25, axis=0)
                q75 = np.percentile(vals, 75, axis=0)
                ax.plot(months, med, marker="o", linewidth=2, color=gcol, label=f"{gname} (n={len(idxs)})")
                ax.fill_between(months, q25, q75, color=gcol, alpha=0.18)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_ylabel(ylab)
            if r_i == 1:
                ax.set_xlabel("Month (2024)")
            ax.set_xticks(months)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="best", fontsize=8.5)

        fig.suptitle(f"Error Profile Unscaled Time Series (Median & IQR) — {prim_m}", fontsize=12.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_plot_path, dpi=150)
        plt.close(fig)

    return pd.DataFrame(profile_rows), console_notes


def plot_loco_auc_by_country(
    loco_country_df: pd.DataFrame,
    loco_vs_random_df: Optional[pd.DataFrame],
    output_path: str,
):
    """Plots per-country LOCO ROC-AUC with 95% bootstrap CI and optional Random-CV markers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(loco_country_df["model"].unique())
    if not models:
        return

    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 5.0), squeeze=False, sharey=True)
    for idx, m in enumerate(models):
        ax = axes[0, idx]
        sub = loco_country_df[loco_country_df["model"] == m].sort_values("heldout_country").reset_index(drop=True)
        y_pos = np.arange(len(sub))
        aucs = sub["roc_auc"].values
        err_lo = np.maximum(0.0, aucs - sub["roc_auc_ci_lower"].values)
        err_hi = np.maximum(0.0, sub["roc_auc_ci_upper"].values - aucs)

        ax.errorbar(aucs, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#1f77b4", ecolor="#1f77b4",
                    capsize=4, elinewidth=2, label="LOCO AUC (95% CI)")

        if loco_vs_random_df is not None and len(loco_vs_random_df) > 0:
            sub_cv = loco_vs_random_df[
                (loco_vs_random_df["model"] == m) & (loco_vs_random_df["country"] != "MACRO_AVERAGE")
            ].set_index("country")
            cv_vals = [sub_cv.loc[c, "auc_random_cv"] if c in sub_cv.index else np.nan for c in sub["heldout_country"]]
            ax.scatter(cv_vals, y_pos, marker="D", color="#d62728", s=55, zorder=5, label="Random CV AUC")

        ax.axvline(0.5, color="gray", linestyle="--", alpha=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["heldout_country"].values, fontsize=9.5)
        ax.set_xlabel("ROC-AUC")
        ax.set_title(m, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Stage 6 Generalization: LOCO Per-Country ROC-AUC vs Random CV", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 4. Part B1: Blind Review Sheet Builder
# -----------------------------------------------------------------------------
REVIEW_INSTRUCTIONS_TEXT = """BLIND LABEL-QUALITY AUDIT — REVIEWER INSTRUCTIONS
===================================================
Goal: Independently verify ground-truth site labels using satellite imagery ONLY.
Do NOT look up any dataset labels or model predictions.

For each row (review_id):
1. Open link_maps (Google Maps), link_earth (Google Earth Web — use the historical
   imagery time slider when available), and/or link_eobrowser (Sentinel Hub EO Browser,
   check 2024 Sentinel-2 true color and NDVI).
2. Focus closely on the target coordinate (and its immediate ~50-100m area) during 2024.
3. Fill the following columns:
   - reviewer_name : Your name or initials.
   - verdict       : Choose EXACTLY ONE of:
       * mining_active                    (visible open pit, spoil heaps, haul roads, tailings, active extraction/processing in ~2024)
       * mining_inactive_or_rehabilitated (clear former mine pit/footprint now flooded, revegetated, reclaimed, or visibly abandoned)
       * not_mining                       (natural forest, agriculture, urban area, bare rock/desert, water — no mine footprint visible)
       * unclear                          (heavy cloud cover, low resolution, or genuinely ambiguous)
   - confidence    : 1 = guess, 2 = moderately confident, 3 = certain
   - notes         : Brief observation (optional, e.g., "revegetated quarry pit", "active coal mine", "cropland").
"""


def generate_blind_review_sheet(
    hard_sites_df: pd.DataFrame,
    locations_df: pd.DataFrame,
    output_dir: str,
    dataset: Optional[Dict[str, Any]] = None,
    n_review_hard: int = 60,
    n_review_control: int = 40,
    seed: int = 42,
    with_plots: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Part B1: Generates blind review sheet (`review_sheet_blind.csv`), separate answer key
    (`review_key.csv`), instructions (`review_instructions.txt`), and `review_sheet.html`.
    """
    os.makedirs(output_dir, exist_ok=True)
    hard_sorted = hard_sites_df.sort_values("consistent_error_score", ascending=False).reset_index(drop=True)
    k_hard = min(n_review_hard, len(hard_sorted))

    # Balance class representation in hard sample (neither class > 70% if possible)
    max_per_cls = int(math.floor(0.70 * k_hard))
    top_slice = hard_sorted.head(k_hard)
    pos_in_top = int((top_slice["label"] == 1).sum())
    neg_in_top = k_hard - pos_in_top

    if k_hard >= 4 and (pos_in_top > max_per_cls or neg_in_top > max_per_cls):
        maj_lbl = 1 if pos_in_top > max_per_cls else 0
        min_lbl = 1 - maj_lbl
        maj_rows = hard_sorted[hard_sorted["label"] == maj_lbl].head(max_per_cls)
        need_min = k_hard - len(maj_rows)
        min_rows = hard_sorted[hard_sorted["label"] == min_lbl].head(need_min)
        hard_picked = pd.concat([maj_rows, min_rows], ignore_index=True)
        # If minority class didn't have enough rows total, fill remainder with next hardest
        if len(hard_picked) < k_hard:
            already = set(hard_picked["location_id"].astype(str))
            extra = hard_sorted[~hard_sorted["location_id"].astype(str).isin(already)].head(k_hard - len(hard_picked))
            hard_picked = pd.concat([hard_picked, extra], ignore_index=True)
        print(
            f"[Review Sheet] Re-balanced hard sample (capped majority class label={maj_lbl} at "
            f"{len(maj_rows)}/{k_hard} <= 70%): pos={(hard_picked['label']==1).sum()}, neg={(hard_picked['label']==0).sum()}."
        )
    else:
        hard_picked = top_slice.copy()

    hard_picked["audit_group"] = "hard"
    hard_ids = set(hard_picked["location_id"].astype(str))

    # Control sample: random stratified sample from remaining sites (never overlapping hard sites)
    rem_df = hard_sorted[~hard_sorted["location_id"].astype(str).isin(hard_ids)].copy()
    k_ctrl = min(n_review_control, len(rem_df))
    rng = np.random.default_rng(seed)

    if k_ctrl == 0:
        ctrl_picked = rem_df.head(0).copy()
    elif k_ctrl == len(rem_df):
        ctrl_picked = rem_df.copy()
    else:
        from sklearn.model_selection import train_test_split
        cl_strata = np.array([f"{c}_{l}" for c, l in zip(rem_df["country"], rem_df["label"])])
        u_cl, cnt_cl = np.unique(cl_strata, return_counts=True)
        chosen_idx = None
        if cnt_cl.min() >= 2 and k_ctrl >= len(u_cl):
            try:
                chosen_idx, _ = train_test_split(rem_df.index.values, train_size=k_ctrl, stratify=cl_strata, random_state=seed)
            except ValueError:
                chosen_idx = None
        if chosen_idx is None:
            y_rem = rem_df["label"].values
            u_y, cnt_y = np.unique(y_rem, return_counts=True)
            if cnt_y.min() >= 2 and k_ctrl >= len(u_y):
                chosen_idx, _ = train_test_split(rem_df.index.values, train_size=k_ctrl, stratify=y_rem, random_state=seed)
            else:
                chosen_idx = rng.choice(rem_df.index.values, size=k_ctrl, replace=False)
        ctrl_picked = rem_df.loc[chosen_idx].copy()

    ctrl_picked["audit_group"] = "control"

    combined = pd.concat([hard_picked, ctrl_picked], ignore_index=True)

    # Merge lat/lon from locations_df
    loc_geo = locations_df[["location_id", "latitude", "longitude"]].copy()
    loc_geo["location_id"] = loc_geo["location_id"].astype(str)
    combined["location_id"] = combined["location_id"].astype(str)
    combined = combined.merge(loc_geo, on="location_id", how="left")

    # Randomly shuffle rows so order reveals nothing about group, score, or label
    shuffle_perm = rng.permutation(len(combined))
    combined = combined.iloc[shuffle_perm].reset_index(drop=True)
    combined["review_id"] = [f"R{i+1:03d}" for i in range(len(combined))]

    # Build links strictly from template dict
    blind_rows = []
    key_rows = []
    for row in combined.itertuples():
        lat = float(row.latitude)
        lon = float(row.longitude)
        link_maps = getattr(row, "maps_link", None)
        if not link_maps or pd.isna(link_maps):
            link_maps = IMAGERY_LINK_TEMPLATES["maps"].format(lat=lat, lon=lon)
        link_earth = IMAGERY_LINK_TEMPLATES["earth"].format(lat=lat, lon=lon)
        link_eo = IMAGERY_LINK_TEMPLATES["eobrowser"].format(lat=lat, lon=lon)

        blind_rows.append({
            "review_id": row.review_id,
            "latitude": lat,
            "longitude": lon,
            "country": row.country,
            "link_maps": link_maps,
            "link_earth": link_earth,
            "link_eobrowser": link_eo,
            "reviewer_name": "",
            "verdict": "",
            "confidence": "",
            "notes": "",
        })
        key_rows.append({
            "review_id": row.review_id,
            "location_id": row.location_id,
            "label": int(row.label),
            "group": row.audit_group,
            "consistent_error_score": float(row.consistent_error_score),
            "type": row.type,
            "country": row.country,
            "land_cover_class": getattr(row, "land_cover_class", ""),
        })

    blind_df = pd.DataFrame(blind_rows)
    key_df = pd.DataFrame(key_rows)

    blind_df.to_csv(os.path.join(output_dir, "review_sheet_blind.csv"), index=False)
    key_df.to_csv(os.path.join(output_dir, "review_key.csv"), index=False)
    with open(os.path.join(output_dir, "review_instructions.txt"), "w", encoding="utf-8") as f:
        f.write(REVIEW_INSTRUCTIONS_TEXT)

    # Optional NDVI/VH sparklines (default OFF)
    plot_rel_paths: Dict[str, str] = {}
    if with_plots and dataset is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plots_dir = os.path.join(output_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        X = dataset["X"]
        fnames_low = [str(f).lower() for f in dataset["feature_names"]]
        ndvi_ch = next(i for i, s in enumerate(fnames_low) if s == "ndvi" or ("ndvi" in s and not s.startswith("delta_") and not s.startswith("roll")))
        vh_ch = next(i for i, s in enumerate(fnames_low) if s in ("vh_backscatter", "vh") or ("vh" in s and not s.startswith("delta_") and not s.startswith("roll")))
        lid_to_idx = {str(l): i for i, l in enumerate(dataset["location_ids"])}
        months = np.arange(1, X.shape[1] + 1)

        for row in combined.itertuples():
            lid = str(row.location_id)
            if lid not in lid_to_idx:
                continue
            xi = lid_to_idx[lid]
            fig, ax1 = plt.subplots(figsize=(3.2, 1.3))
            ax1.plot(months, X[xi, :, ndvi_ch], color="#2ca02c", linewidth=1.5, label="NDVI")
            ax1.set_ylim(-0.2, 1.0)
            ax2 = ax1.twinx()
            ax2.plot(months, X[xi, :, vh_ch], color="#1f77b4", linewidth=1.2, linestyle="--", label="VH")
            ax1.set_xticks([1, 6, 12])
            ax1.tick_params(labelsize=7)
            ax2.tick_params(labelsize=7)
            plt.tight_layout(pad=0.2)
            fname = f"{row.review_id}.png"
            plt.savefig(os.path.join(plots_dir, fname), dpi=100)
            plt.close(fig)
            plot_rel_paths[row.review_id] = f"plots/{fname}"

    # Write clean HTML review table (zero label or model columns)
    html_lines = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>Blind Label-Quality Review Sheet</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;} pre{background:#f5f5f5;padding:12px;border-radius:6px;} ",
        "table{border-collapse:collapse;width:100%;font-size:13px;} th,td{border:1px solid #ddd;padding:6px 8px;text-align:left;} ",
        "th{background:#2c3e50;color:#fff;position:sticky;top:0;} tr:nth-child(even){background:#fafafa;}</style>",
        "</head><body>",
        "<h2>Blind Label-Quality Audit Sheet</h2>",
        f"<pre>{REVIEW_INSTRUCTIONS_TEXT}</pre>",
        "<table><thead><tr><th>Review ID</th><th>Lat</th><th>Lon</th><th>Country</th><th>Links</th>",
    ]
    if plot_rel_paths:
        html_lines.append("<th>2024 NDVI/VH</th>")
    html_lines.append("<th>Reviewer</th><th>Verdict</th><th>Confidence (1-3)</th><th>Notes</th></tr></thead><tbody>")

    for row in blind_df.itertuples():
        links_html = (
            f"<a href='{row.link_maps}' target='_blank'>Maps</a> | "
            f"<a href='{row.link_earth}' target='_blank'>Earth</a> | "
            f"<a href='{row.link_eobrowser}' target='_blank'>EO Browser</a>"
        )
        tr = f"<tr><td><b>{row.review_id}</b></td><td>{row.latitude:.5f}</td><td>{row.longitude:.5f}</td><td>{row.country}</td><td>{links_html}</td>"
        if plot_rel_paths:
            src = plot_rel_paths.get(row.review_id, "")
            tr += f"<td><img src='{src}' width='220'/></td>" if src else "<td></td>"
        tr += "<td></td><td></td><td></td><td></td></tr>"
        html_lines.append(tr)

    html_lines.append("</tbody></table></body></html>")
    with open(os.path.join(output_dir, "review_sheet.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(html_lines))

    return blind_df, key_df


# -----------------------------------------------------------------------------
# 5. Part B2: Audit Ingestion, Kappa, Wilson CIs, Three-Way & Sensitivity
# -----------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Exact Wilson score interval for binomial proportion k/n at 95% confidence."""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def _collapse_binary_verdict(v: str) -> Optional[str]:
    if v in ("mining_active", "mining_inactive_or_rehabilitated"):
        return "mining"
    if v == "not_mining":
        return "not_mining"
    return None


def ingest_review_sheets(
    review_sheet_paths: List[str],
    review_key_path: str,
    output_dir: str,
    loco_oof_df: Optional[pd.DataFrame] = None,
    cv_oof_df: Optional[pd.DataFrame] = None,
    hard_sites_df: Optional[pd.DataFrame] = None,
    n_total_locations: Optional[int] = None,
    run_sensitivity: bool = False,
    exclude_categories: Optional[List[str]] = None,
    threshold: float = 0.5,
    base_seed: int = 42,
) -> Dict[str, Any]:
    """
    Ingests one or more completed blind review sheets alongside `review_key.csv`.
    NEVER modifies ground-truth labels in any file.
    """
    os.makedirs(output_dir, exist_ok=True)
    key_df = pd.read_csv(review_key_path)
    key_df["review_id"] = key_df["review_id"].astype(str).str.strip()
    key_df["location_id"] = key_df["location_id"].astype(str).str.strip()

    reviewer_dfs = []
    validation_warnings = []

    for idx, p in enumerate(review_sheet_paths):
        rdf = pd.read_csv(p)
        rdf["review_id"] = rdf["review_id"].astype(str).str.strip()

        # Identify reviewer tag
        rname_vals = [str(v).strip() for v in rdf.get("reviewer_name", pd.Series(dtype=str)).dropna() if str(v).strip() not in ("", "nan")]
        rev_tag = rname_vals[0] if rname_vals else f"reviewer_{idx+1}"
        # Ensure uniqueness if two files omit reviewer_name
        existing_tags = {d["rev_tag"] for d in reviewer_dfs}
        if rev_tag in existing_tags:
            rev_tag = f"{rev_tag}_{idx+1}"

        clean_verdicts = []
        clean_confs = []
        for row_i, row in rdf.iterrows():
            v_orig = str(row.get("verdict", "")).strip()
            v_raw = v_orig.lower()
            if v_raw in ("", "nan", "none"):
                clean_verdicts.append(None)
                validation_warnings.append(f"[{os.path.basename(p)}] {row['review_id']}: missing verdict.")
            elif v_raw not in VALID_VERDICTS:
                clean_verdicts.append(None)
                validation_warnings.append(f"[{os.path.basename(p)}] {row['review_id']}: invalid verdict '{v_orig}' (ignored).")
            else:
                clean_verdicts.append(v_raw)

            try:
                c_val = float(row.get("confidence", np.nan))
                if np.isnan(c_val) or c_val < 1 or c_val > 3:
                    clean_confs.append(np.nan)
                else:
                    clean_confs.append(c_val)
            except Exception:
                clean_confs.append(np.nan)

        sub_clean = pd.DataFrame({
            "review_id": rdf["review_id"],
            "verdict": clean_verdicts,
            "confidence": clean_confs,
        })
        reviewer_dfs.append({"rev_tag": rev_tag, "df": sub_clean})

    # 1. Reviewer agreement (pairwise Cohen's kappa and % agreement)
    agr_rows = []
    if len(reviewer_dfs) >= 2:
        for i in range(len(reviewer_dfs)):
            for j in range(i + 1, len(reviewer_dfs)):
                t1, d1 = reviewer_dfs[i]["rev_tag"], reviewer_dfs[i]["df"].set_index("review_id")
                t2, d2 = reviewer_dfs[j]["rev_tag"], reviewer_dfs[j]["df"].set_index("review_id")
                shared_ids = sorted(set(d1.index) & set(d2.index))

                # 4-category agreement
                v1_4, v2_4 = [], []
                v1_bin, v2_bin = [], []
                for rid in shared_ids:
                    a, b = d1.loc[rid, "verdict"], d2.loc[rid, "verdict"]
                    if a is not None and b is not None:
                        v1_4.append(a)
                        v2_4.append(b)
                        ba, bb = _collapse_binary_verdict(a), _collapse_binary_verdict(b)
                        if ba is not None and bb is not None:
                            v1_bin.append(ba)
                            v2_bin.append(bb)

                pct_4 = float(np.mean([a == b for a, b in zip(v1_4, v2_4)]) * 100.0) if v1_4 else np.nan
                kap_4 = float(cohen_kappa_score(v1_4, v2_4, labels=sorted(VALID_VERDICTS))) if len(v1_4) >= 2 else np.nan

                pct_b = float(np.mean([a == b for a, b in zip(v1_bin, v2_bin)]) * 100.0) if v1_bin else np.nan
                kap_b = float(cohen_kappa_score(v1_bin, v2_bin, labels=["mining", "not_mining"])) if len(v1_bin) >= 2 else np.nan

                agr_rows.append({
                    "reviewer_1": t1, "reviewer_2": t2,
                    "n_paired_4cat": len(v1_4), "pct_agreement_4cat": pct_4, "cohens_kappa_4cat": kap_4,
                    "n_paired_binary": len(v1_bin), "pct_agreement_binary": pct_b, "cohens_kappa_binary": kap_b,
                })

    agreement_df = pd.DataFrame(agr_rows)

    # 2. Per-site consensus & audit category
    # Build lookup rev_tag -> {review_id -> (verdict, conf)}
    rev_lookups = {
        r["rev_tag"]: r["df"].set_index("review_id")[["verdict", "confidence"]].to_dict(orient="index")
        for r in reviewer_dfs
    }

    audit_rows = []
    for row in key_df.itertuples():
        rid = str(row.review_id)
        label_val = int(row.label)
        verdicts, confs = [], []
        per_rev = {}
        for tag, lkp in rev_lookups.items():
            entry = lkp.get(rid, {"verdict": None, "confidence": np.nan})
            v = entry["verdict"]
            c = entry["confidence"]
            per_rev[f"verdict_{tag}"] = v if v is not None else ""
            if v is not None:
                verdicts.append(v)
            if c is not None and not pd.isna(c):
                confs.append(float(c))

        mean_conf = float(np.mean(confs)) if confs else np.nan

        if not verdicts:
            consensus = "unclear"
        else:
            counts = pd.Series(verdicts).value_counts()
            max_cnt = counts.iloc[0]
            tied = counts[counts == max_cnt].index.tolist()
            if len(tied) > 1 or tied[0] == "unclear":
                consensus = "unclear"
            else:
                consensus = str(tied[0])

        # Assign audit category
        if consensus == "unclear":
            cat = "unresolved"
        elif label_val == 1 and consensus == "mining_inactive_or_rehabilitated":
            cat = "time_mismatch"
        elif (label_val == 1 and consensus == "mining_active") or (label_val == 0 and consensus == "not_mining"):
            cat = "label_confirmed"
        elif (
            (label_val == 1 and consensus == "not_mining")
            or (label_val == 0 and consensus == "mining_active")
        ):
            cat = "label_suspect" if (not np.isnan(mean_conf) and mean_conf >= 2.0) else "unresolved"
        else:
            # e.g. label=0 with mining_inactive_or_rehabilitated
            cat = "unresolved"

        rec = {
            "location_id": str(row.location_id),
            "review_id": rid,
            "audit_category": cat,
            "consensus": consensus,
            "mean_confidence": mean_conf,
            "original_label": label_val,
            "group": str(row.group),
            **per_rev,
        }
        audit_rows.append(rec)

    audit_df = pd.DataFrame(audit_rows)

    # 3. Three-way table for the hard group (label vs reviewer consensus vs model pred @ 0.5)
    three_way_rows = []
    if hard_sites_df is not None and len(hard_sites_df) > 0:
        pred_map = dict(zip(hard_sites_df["location_id"].astype(str), hard_sites_df["mean_prob_all"]))
    elif loco_oof_df is not None and len(loco_oof_df) > 0:
        p_tmp = loco_oof_df.groupby("location_id")["y_prob"].mean().to_dict()
        pred_map = {str(k): float(v) for k, v in p_tmp.items()}
    else:
        pred_map = {}

    hard_audit = audit_df[audit_df["group"] == "hard"].copy()
    pattern_counts = {
        "model and reviewer agree against the label": 0,
        "reviewer agrees with the label and the model is wrong": 0,
        "all three differ": 0,
        "unresolved": 0,
    }
    for row in hard_audit.itertuples():
        lbl = int(row.original_label)
        cons_bin = _collapse_binary_verdict(str(row.consensus))
        if cons_bin is None or str(row.location_id) not in pred_map:
            pattern_counts["unresolved"] += 1
            continue
        rev_lbl = 1 if cons_bin == "mining" else 0
        mod_lbl = 1 if pred_map[str(row.location_id)] >= threshold else 0

        if rev_lbl != lbl and mod_lbl == rev_lbl:
            pattern_counts["model and reviewer agree against the label"] += 1
        elif rev_lbl == lbl and mod_lbl != lbl:
            pattern_counts["reviewer agrees with the label and the model is wrong"] += 1
        elif rev_lbl != lbl and mod_lbl != rev_lbl:
            pattern_counts["all three differ"] += 1
        else:
            pattern_counts["unresolved"] += 1

    for pat_name, cnt in pattern_counts.items():
        three_way_rows.append({
            "pattern": pat_name,
            "count": cnt,
            "share_of_hard": float(cnt / len(hard_audit)) if len(hard_audit) > 0 else np.nan,
        })
    three_way_df = pd.DataFrame(three_way_rows)

    # 4. Unbiased population label-noise estimate from control + hard strata
    # Note: Uses reviewers' visual imagery judgement, not true physical ground truth.
    ctrl_df = audit_df[audit_df["group"] == "control"]
    n_ctrl = len(ctrl_df)
    n_hard = len(hard_audit)
    n_pop = int(n_total_locations) if n_total_locations is not None else int(n_hard + n_ctrl)
    n_non_hard_pop = max(0, n_pop - n_hard)

    noise_rows = []
    rng = np.random.default_rng(base_seed)
    for target_name, target_cats in [
        ("label_suspect", {"label_suspect"}),
        ("time_mismatch", {"time_mismatch"}),
        ("combined_noise (label_suspect + time_mismatch)", {"label_suspect", "time_mismatch"}),
    ]:
        k_c = int(ctrl_df["audit_category"].isin(target_cats).sum())
        ctrl_rate, w_lo, w_hi = wilson_ci(k_c, n_ctrl)

        k_h = int(hard_audit["audit_category"].isin(target_cats).sum())
        if n_pop > 0 and n_ctrl > 0:
            pop_est = (k_h + ctrl_rate * n_non_hard_pop) / n_pop
            # Bootstrap 95% CI over control sample
            ctrl_vec = ctrl_df["audit_category"].isin(target_cats).values.astype(float)
            b_rates = [
                (k_h + float(rng.choice(ctrl_vec, size=n_ctrl, replace=True).mean()) * n_non_hard_pop) / n_pop
                for _ in range(2000)
            ]
            pop_lo, pop_hi = float(np.percentile(b_rates, 2.5)), float(np.percentile(b_rates, 97.5))
        else:
            pop_est, pop_lo, pop_hi = np.nan, np.nan, np.nan

        noise_rows.append({
            "metric": target_name,
            "hard_count": k_h,
            "hard_n": n_hard,
            "control_count": k_c,
            "control_n": n_ctrl,
            "control_rate": ctrl_rate,
            "control_wilson_95_lower": w_lo,
            "control_wilson_95_upper": w_hi,
            "population_n": n_pop,
            "stratified_population_rate": pop_est,
            "population_boot_95_lower": pop_lo,
            "population_boot_95_upper": pop_hi,
            "note": "Based on human visual judgement, not field ground truth.",
        })
    noise_df = pd.DataFrame(noise_rows)

    # Save required B2 outputs
    audit_df.to_csv(os.path.join(output_dir, "label_audit.csv"), index=False)
    noise_df.to_csv(os.path.join(output_dir, "label_noise_estimate.csv"), index=False)
    agreement_df.to_csv(os.path.join(output_dir, "reviewer_agreement.csv"), index=False)
    three_way_df.to_csv(os.path.join(output_dir, "audit_three_way.csv"), index=False)

    # 5. Optional exploratory sensitivity exclusion (no retraining, biased warning!)
    sens_df = pd.DataFrame()
    if run_sensitivity and loco_oof_df is not None and len(loco_oof_df) > 0:
        excl_cats = set(exclude_categories) if exclude_categories else {"label_suspect", "time_mismatch"}
        excl_ids = set(audit_df[audit_df["audit_category"].isin(excl_cats)]["location_id"].astype(str))
        total_eval_locs = loco_oof_df["location_id"].nunique()
        share_removed = float(len(excl_ids) / total_eval_locs) if total_eval_locs > 0 else 0.0

        print("\n" + "!" * 85)
        print(f" {SENSITIVITY_WARNING_TEXT}")
        print(f" Excluded {len(excl_ids)}/{total_eval_locs} locations ({share_removed:.1%}) in {sorted(excl_cats)}.")
        print("!" * 85)

        sens_rows = []
        for subset_label, drop_set in [("all_sites", set()), ("excluding_flagged", excl_ids)]:
            # LOCO scheme
            sub_loco = loco_oof_df[~loco_oof_df["location_id"].astype(str).isin(drop_set)]
            if len(sub_loco) > 0:
                pc_df, mac_df, _ = compute_loco_country_and_summary(
                    sub_loco, n_bootstraps=100, base_seed=base_seed, threshold=threshold
                )
                for r in pc_df.itertuples():
                    sens_rows.append({
                        "scheme": "LOCO", "subset": subset_label, "model": r.model,
                        "country": r.heldout_country, "roc_auc": r.roc_auc,
                        "n_sites_excluded": len(drop_set), "share_removed": share_removed if drop_set else 0.0,
                        "warning_note": SENSITIVITY_WARNING_TEXT,
                    })
                for r in mac_df.itertuples():
                    sens_rows.append({
                        "scheme": "LOCO", "subset": subset_label, "model": r.model,
                        "country": "MACRO_AVERAGE", "roc_auc": r.macro_roc_auc,
                        "n_sites_excluded": len(drop_set), "share_removed": share_removed if drop_set else 0.0,
                        "warning_note": SENSITIVITY_WARNING_TEXT,
                    })

            # Random CV scheme if provided
            if cv_oof_df is not None and len(cv_oof_df) > 0:
                sub_cv = cv_oof_df[~cv_oof_df["location_id"].astype(str).isin(drop_set)]
                for lm in sorted(loco_oof_df["model"].unique()):
                    cm = _match_cv_model_label(lm, sub_cv)
                    if cm is None:
                        continue
                    s_cm = sub_cv[sub_cv["model"] == cm]
                    c_aucs = []
                    for c, grp in s_cm.groupby("country"):
                        rep_col = "repeat" if "repeat" in grp.columns else None
                        if rep_col:
                            ra = [_fast_auc(rg["y_true"].values, rg["y_prob"].values) for _, rg in grp.groupby(rep_col)]
                            c_auc = float(np.nanmean(ra))
                        else:
                            c_auc = _fast_auc(grp["y_true"].values, grp["y_prob"].values)
                        c_aucs.append(c_auc)
                        sens_rows.append({
                            "scheme": "Random CV", "subset": subset_label, "model": lm,
                            "country": str(c), "roc_auc": c_auc,
                            "n_sites_excluded": len(drop_set), "share_removed": share_removed if drop_set else 0.0,
                            "warning_note": SENSITIVITY_WARNING_TEXT,
                        })
                    sens_rows.append({
                        "scheme": "Random CV", "subset": subset_label, "model": lm,
                        "country": "MACRO_AVERAGE", "roc_auc": float(np.nanmean(c_aucs)) if c_aucs else np.nan,
                        "n_sites_excluded": len(drop_set), "share_removed": share_removed if drop_set else 0.0,
                        "warning_note": SENSITIVITY_WARNING_TEXT,
                    })

        sens_df = pd.DataFrame(sens_rows)
        sens_df.to_csv(os.path.join(output_dir, "sensitivity_exclusion.csv"), index=False)

    return {
        "validation_warnings": validation_warnings,
        "agreement": agreement_df,
        "label_audit": audit_df,
        "three_way": three_way_df,
        "noise_estimate": noise_df,
        "sensitivity": sens_df,
    }


# -----------------------------------------------------------------------------
# 6. Unified Part A Rebuild Helper (--from_oof / analyze)
# -----------------------------------------------------------------------------
def rebuild_part_a_outputs(
    loco_oof_path: str,
    output_dir: str,
    dataset: Dict[str, Any],
    cv_oof_path: Optional[str] = None,
    cleaning_report_csv: Optional[str] = None,
    n_bootstraps: int = 2000,
    base_seed: int = 42,
    threshold: float = 0.5,
    run_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Computes and persists all Stage 6 Part A analytical tables and plots from OOF files."""
    if not os.path.exists(loco_oof_path):
        raise FileNotFoundError(f"LOCO OOF file not found: {loco_oof_path}")

    os.makedirs(output_dir, exist_ok=True)
    loco_df = pd.read_csv(loco_oof_path, compression="gzip" if loco_oof_path.endswith(".gz") else None)
    cv_df = (
        pd.read_csv(cv_oof_path, compression="gzip" if cv_oof_path.endswith(".gz") else None)
        if cv_oof_path and os.path.exists(cv_oof_path)
        else None
    )
    if cv_oof_path and cv_df is None:
        print(f"[Warning] --cv_oof path not found at {cv_oof_path}; skipping random-CV comparisons.")

    # A. LOCO per-country & macro summary
    per_country_df, summary_df, _ = compute_loco_country_and_summary(
        loco_df, n_bootstraps=n_bootstraps, base_seed=base_seed, threshold=threshold
    )
    per_country_df.to_csv(os.path.join(output_dir, "loco_per_country.csv"), index=False)
    summary_df.to_csv(os.path.join(output_dir, "loco_summary.csv"), index=False)

    # B. LOCO vs Random CV gap
    if cv_df is not None:
        gap_df = compute_loco_vs_random_gap(
            loco_df, cv_df, n_bootstraps=n_bootstraps, base_seed=base_seed
        )
    else:
        gap_df = pd.DataFrame()
    gap_df.to_csv(os.path.join(output_dir, "loco_vs_random.csv"), index=False)

    # Plot LOCO per-country AUC with optional CV markers
    plot_loco_auc_by_country(per_country_df, gap_df, os.path.join(output_dir, "loco_auc_by_country.png"))

    # C. Calibration
    cal_df, cal_warnings = compute_calibration_and_plot(
        loco_df, os.path.join(output_dir, "reliability.png"), threshold=threshold
    )
    cal_df.to_csv(os.path.join(output_dir, "calibration.csv"), index=False)

    # D. Breakdowns & FP matrix
    b_country_df, b_lc_df, fp_matrix_df = compute_breakdowns_and_fp_matrix(
        loco_df, cv_df, os.path.join(output_dir, "fp_rate_heatmap.png"), threshold=threshold
    )
    b_country_df.to_csv(os.path.join(output_dir, "breakdown_country.csv"), index=False)
    b_lc_df.to_csv(os.path.join(output_dir, "breakdown_landcover.csv"), index=False)
    fp_matrix_df.to_csv(os.path.join(output_dir, "fp_rate_matrix.csv"), index=False)

    # E. Hard sites
    loc_csv_path = os.path.join(DATA_DIR, "input_locations.csv")
    locations_df = pd.read_csv(loc_csv_path) if os.path.exists(loc_csv_path) else pd.DataFrame({
        "location_id": dataset["location_ids"],
        "country": dataset["countries"],
        "land_cover_class": dataset["land_cover_classes"],
    })
    if cleaning_report_csv is None:
        cr_default = os.path.join(DATA_DIR, "cleaning_report.csv")
        cleaning_report_csv = cr_default if os.path.exists(cr_default) else None
    cleaning_df = pd.read_csv(cleaning_report_csv) if cleaning_report_csv and os.path.exists(cleaning_report_csv) else None

    hard_df, combined_preds = compute_hard_sites(
        loco_df, cv_df, locations_df, cleaning_report_df=cleaning_df, threshold=threshold
    )
    hard_df.to_csv(os.path.join(output_dir, "hard_sites.csv"), index=False)

    # F. Error profiles
    err_df, err_notes = compute_error_profiles(
        combined_preds, dataset, os.path.join(output_dir, "error_profile_timeseries.png"), threshold=threshold
    )
    err_df.to_csv(os.path.join(output_dir, "error_profiles.csv"), index=False)

    if run_config is not None:
        with open(os.path.join(output_dir, "run_config.json"), "w") as f:
            json.dump(run_config, f, indent=2)

    return {
        "per_country": per_country_df,
        "summary": summary_df,
        "loco_vs_random": gap_df,
        "calibration": cal_df,
        "calibration_warnings": cal_warnings,
        "breakdown_country": b_country_df,
        "breakdown_landcover": b_lc_df,
        "fp_matrix": fp_matrix_df,
        "hard_sites": hard_df,
        "error_profiles": err_df,
        "error_notes": err_notes,
    }

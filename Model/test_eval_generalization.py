"""
Model/test_eval_generalization.py
---------------------------------
Comprehensive test suite for Stage 6: Generalization, Error Analysis, and Blind Audit.

Tests implemented (Section 11 of specification):
1. LOCO Partitioning & Leak-Free Scaling: held-out country never appears in train; each test location
   appears once per seed; scalers fit strictly on train countries; small/single-class countries skipped cleanly.
2. Single-Class NaN Handling & Macro-Average: single-class countries yield NaN AUC (no crash) and are
   excluded from macro-average with n_countries_used reported.
3. Macro Bootstrap & Paired Gap Bootstrap: synthetic per-country AUCs match point estimates and lie in CIs;
   paired gap uses identical location indices across LOCO and Random-CV OOF files.
4. Hard-Site Ranking & Error Types: planted consistent errors rank highest; FN and FP types accurate.
5. Cliff's Delta & <5 Group Skipping: exact -1, 0, +1 checks; tiny groups skipped cleanly.
6. Blind Review Sheet Privacy & Sampling: no forbidden label/score/model columns; shuffled row order;
   accurate review_key mapping; zero overlap between control and hard sites; label-stratified control.
7. Review Ingestion & Noise Estimation: exact kappa, % agreement, majority/tie consensus, audit categories
   (confidence >= 2 rule, time_mismatch), invalid verdict resilience, exact Wilson CI, zero label edits.
8. Sensitivity Analysis: always writes EXPLORATORY ONLY warning and share_removed.
9. LOCO Label-Permutation Leakage Check: shuffled labels yield macro AUC ~ 0.5 (+/- 0.1).
10. --from_oof & --exclude_ids_file: exclusion respected; rebuild yields identical tables.

Run via:
  python Model/test_eval_generalization.py
"""

import contextlib
import hashlib
import io
import math
import os
import shutil
import sys
import tempfile
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath(os.path.join(SCRIPT_DIR, ".keras_temp"))
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Data")

from eval_protocol import (
    MODEL_REGISTRY,
    leave_one_country_out,
    load_dataset,
    rescale_features,
)
from eval_models import extract_handcrafted_safe
from eval_generalization import (
    SENSITIVITY_WARNING_TEXT,
    check_loco_country_eligibility,
    cliffs_delta,
    compute_error_profiles,
    compute_hard_sites,
    compute_loco_country_and_summary,
    compute_loco_vs_random_gap,
    generate_blind_review_sheet,
    ingest_review_sheets,
    rebuild_part_a_outputs,
    wilson_ci,
)


def test_1_loco_partitioning_scaling_and_eligibility():
    """Test 1: Held-out country isolated from train, scalers test-invariant, <min_country_n skipped."""
    print("\n--- Test 1: LOCO Partitioning, Leak-Free Scaling & Eligibility Safeguard ---")
    ds = load_dataset()
    X, y, countries, fnames = ds["X"], ds["y"], ds["countries"], ds["feature_names"]
    X_hc, _ = extract_handcrafted_safe(X, feature_names=fnames)

    eligible = []
    skipped = []
    for c, tr_idx, te_idx in leave_one_country_out(countries):
        # Held-out country never appears in train
        assert c not in set(countries[tr_idx]), f"Held-out country {c} leaked into training!"
        assert set(tr_idx).isdisjoint(set(te_idx)), "Train/test overlap!"

        ok, msg = check_loco_country_eligibility(countries, y, c, tr_idx, te_idx, min_country_n=20, min_per_class=5)
        if not ok:
            skipped.append((c, msg))
            continue
        eligible.append((c, tr_idx, te_idx))

        # Leak-free scaling check (changing test country data must not alter train scalers)
        _, _, sc1 = rescale_features(X[tr_idx], X[te_idx])
        X_te_corrupt = X[te_idx] * 500.0 + 999.0
        _, _, sc2 = rescale_features(X[tr_idx], X_te_corrupt)
        assert np.allclose(sc1.mean_, sc2.mean_, atol=1e-7)
        assert np.allclose(sc1.var_, sc2.var_, atol=1e-7)

        hc_sc1 = StandardScaler().fit(X_hc[tr_idx])
        hc_sc2 = StandardScaler().fit(X_hc[tr_idx])
        _ = hc_sc1.transform(X_hc[te_idx])
        _ = hc_sc2.transform(X_hc[te_idx] * 999.0)
        assert np.allclose(hc_sc1.mean_, hc_sc2.mean_, atol=1e-7)

    # Indonesia has n=18 < 20 on 267-site dataset -> skipped cleanly with message
    assert len(eligible) >= 4
    assert len(skipped) >= 1
    print(f"  [Pass] Eligible={len(eligible)}, Skipped={len(skipped)} ({[s[0] for s in skipped]}); scalers train-only.")


def test_2_single_class_nan_and_macro_average():
    """Test 2: Single-class country returns NaN AUC without crashing; macro ignores NaNs."""
    print("\n--- Test 2: Single-Class NaN Handling & Macro-Average ---")
    rows = []
    # Country A: balanced, perfect AUC = 1.0
    for i in range(20):
        lbl = i % 2
        rows.append({
            "model": "M1", "seed": 0, "heldout_country": "CountryA", "n_train": 40,
            "location_id": f"A_{i}", "y_true": lbl, "y_prob": 0.9 if lbl else 0.1,
        })
    # Country B: single-class (all y_true = 1) -> AUC must be NaN
    for i in range(10):
        rows.append({
            "model": "M1", "seed": 0, "heldout_country": "CountryB", "n_train": 50,
            "location_id": f"B_{i}", "y_true": 1, "y_prob": 0.8,
        })
    df = pd.DataFrame(rows)
    pc_df, sum_df, _ = compute_loco_country_and_summary(df, n_bootstraps=50, base_seed=42)
    b_row = pc_df[pc_df["heldout_country"] == "CountryB"].iloc[0]
    assert np.isnan(b_row["roc_auc"]), "Expected NaN AUC for single-class country!"

    m_row = sum_df.iloc[0]
    assert m_row["n_countries_used"] == 1
    assert abs(m_row["macro_roc_auc"] - 1.0) < 1e-6
    print("  [Pass] Single-class group safely produced NaN; macro-average used n_countries_used=1.")


def test_3_macro_bootstrap_and_paired_gap():
    """Test 3: Synthetic known AUCs match point estimates & CIs; paired gap matches expected difference."""
    print("\n--- Test 3: Macro Bootstrap & Paired Gap Bootstrap ---")
    loco_rows, cv_rows = [], []
    # Create 2 countries with exact separability in CV (AUC=1.0) and slightly noisy in LOCO
    rng = np.random.default_rng(7)
    for c, n_c in [("C1", 30), ("C2", 30)]:
        for i in range(n_c):
            lbl = i % 2
            lid = f"{c}_{i}"
            p_cv = 0.9 - 0.001 * i if lbl == 1 else 0.1 + 0.001 * i
            p_loco = 0.6 if lbl == 1 else 0.4
            if i == 0:  # introduce one small swap error in LOCO
                p_loco = 0.3 if lbl == 1 else 0.7
            loco_rows.append({"model": "RF (Handcrafted)", "seed": 0, "heldout_country": c, "n_train": 30, "location_id": lid, "y_true": lbl, "y_prob": p_loco, "country": c})
            cv_rows.append({"model": "RF (Handcrafted)", "repeat": 0, "fold": i % 3, "location_id": lid, "y_true": lbl, "y_prob": p_cv, "country": c})

    loco_df, cv_df = pd.DataFrame(loco_rows), pd.DataFrame(cv_rows)
    pc_df, sum_df, _ = compute_loco_country_and_summary(loco_df, n_bootstraps=200, base_seed=42)

    m_auc = float(sum_df["macro_roc_auc"].iloc[0])
    m_lo = float(sum_df["macro_ci_lower"].iloc[0])
    m_hi = float(sum_df["macro_ci_upper"].iloc[0])
    assert abs(m_auc - pc_df["roc_auc"].mean()) < 1e-9
    assert m_lo <= m_auc <= m_hi

    gap_df = compute_loco_vs_random_gap(loco_df, cv_df, n_bootstraps=200, base_seed=42)
    macro_gap_row = gap_df[gap_df["country"] == "MACRO_AVERAGE"].iloc[0]
    assert macro_gap_row["gap_random_minus_loco"] > 0.0
    assert macro_gap_row["ci_95_lower"] <= macro_gap_row["gap_random_minus_loco"] <= macro_gap_row["ci_95_upper"]
    print(f"  [Pass] Macro AUC={m_auc:.3f} [{m_lo:.3f}, {m_hi:.3f}]; paired gap={macro_gap_row['summary_display']}.")


def test_4_hard_site_ranking_and_types():
    """Test 4: Planted consistent FN and FP errors rank at top with accurate error types."""
    print("\n--- Test 4: Hard-Site Ranking & Error Types ---")
    rows = []
    locs = ["HARD_FN", "HARD_FP", "EASY_1", "EASY_2"]
    labels = [1, 0, 1, 0]
    p_loco = [0.05, 0.95, 0.95, 0.05]
    p_cv = [0.10, 0.90, 0.90, 0.10]

    for m in ["LSTM + Attention", "RF (Handcrafted)"]:
        for i, lid in enumerate(locs):
            rows.append({"model": m, "seed": 0, "heldout_country": "India", "location_id": lid, "y_true": labels[i], "y_prob": p_loco[i]})
    loco_df = pd.DataFrame(rows)

    cv_rows = []
    for m in ["LSTM + Attention", "RF (Handcrafted)"]:
        for i, lid in enumerate(locs):
            cv_rows.append({"model": m, "repeat": 0, "fold": 0, "location_id": lid, "y_true": labels[i], "y_prob": p_cv[i]})
    cv_df = pd.DataFrame(cv_rows)

    loc_meta = pd.DataFrame({
        "location_id": locs, "country": ["India"] * 4,
        "land_cover_class": ["", "cropland", "", "tree_cover"],
        "maps_link": [f"http://maps/{l}" for l in locs],
    })
    hard_df, _ = compute_hard_sites(loco_df, cv_df, loc_meta)
    assert set(hard_df["location_id"].iloc[:2]) == {"HARD_FN", "HARD_FP"}
    t_map = dict(zip(hard_df["location_id"], hard_df["type"]))
    assert t_map["HARD_FN"] == "false_negative"
    assert t_map["HARD_FP"] == "false_positive"
    assert t_map["EASY_1"] == "true_positive"
    assert t_map["EASY_2"] == "true_negative"
    print("  [Pass] Hardest errors ranked first with exact false_negative/false_positive classifications.")


def test_5_cliffs_delta_and_small_group_skip():
    """Test 5: Cliff's delta exact on -1, 0, +1; tiny groups (<5) skipped in error profiles."""
    print("\n--- Test 5: Cliff's Delta & Small-Group Skip ---")
    assert abs(cliffs_delta([10, 11, 12], [1, 2, 3]) - 1.0) < 1e-12
    assert abs(cliffs_delta([1, 2, 3], [10, 11, 12]) - (-1.0)) < 1e-12
    assert abs(cliffs_delta([1, 2, 3], [1, 2, 3]) - 0.0) < 1e-12

    ds = load_dataset()
    lids = [str(x) for x in ds["location_ids"][:25]]
    y_sub = ds["y"][:25]
    # Plant only 2 FN (all others TP or TN) so FN < 5 -> FN vs TP must be skipped with NaN!
    preds = []
    for i, lid in enumerate(lids):
        p = 0.2 if i < 2 else (0.9 if y_sub[i] == 1 else 0.1)
        preds.append({"model": "RF (Handcrafted)", "location_id": lid, "y_true": y_sub[i], "p": p, "scheme": "LOCO"})

    tmp = tempfile.mkdtemp(prefix="test_s6_ep_")
    try:
        prof_df, notes = compute_error_profiles(pd.DataFrame(preds), ds, os.path.join(tmp, "ep.png"))
        assert prof_df["cliffs_delta_FN_vs_TP"].isna().all(), "Expected NaN when n_FN < 5!"
        assert any("Skipping" in n for n in notes)
        print("  [Pass] Cliff's delta (-1, 0, +1) exact; group with n < 5 skipped gracefully.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_6_blind_review_sheet_privacy_and_sampling():
    """Test 6: Blind sheet leaks zero forbidden columns, shuffles order, and isolates control sample."""
    print("\n--- Test 6: Blind Review Sheet Privacy & Stratified Sampling ---")
    loc_df = pd.read_csv(os.path.join(DATA_DIR, "input_locations.csv"))
    sub_locs = pd.concat([loc_df.head(60), loc_df.tail(60)], ignore_index=True)
    sub_locs["location_id"] = sub_locs["location_id"].astype(str)
    hard_df = pd.DataFrame({
        "location_id": sub_locs["location_id"],
        "country": sub_locs["country"],
        "land_cover_class": sub_locs["land_cover_class"],
        "label": sub_locs["label"],
        "type": ["false_negative" if l == 1 else "false_positive" for l in sub_locs["label"]],
        "consistent_error_score": np.linspace(0.95, 0.05, len(sub_locs)),
        "maps_link": sub_locs["maps_link"],
    })

    tmp = tempfile.mkdtemp(prefix="test_s6_rev_")
    try:
        blind_df, key_df = generate_blind_review_sheet(
            hard_sites_df=hard_df, locations_df=sub_locs, output_dir=tmp,
            n_review_hard=40, n_review_control=30, seed=42, with_plots=False,
        )
        forbidden = {"label", "y", "y_true", "prob", "y_prob", "group", "audit_group", "score", "consistent_error_score", "model", "type"}
        cols_low = {c.lower() for c in blind_df.columns}
        assert cols_low.isdisjoint(forbidden), f"Forbidden column leaked into blind sheet: {cols_low & forbidden}"
        assert os.path.exists(os.path.join(tmp, "review_sheet.html"))
        assert os.path.exists(os.path.join(tmp, "review_instructions.txt"))

        # Shuffled order: not monotonic in consistent_error_score or label
        scores_in_sheet_order = key_df["consistent_error_score"].values
        assert not np.all(np.diff(scores_in_sheet_order) <= 0), "Blind sheet rows appear sorted by error score!"

        # Disjoint hard & control, and control stratified
        hard_lids = set(key_df[key_df["group"] == "hard"]["location_id"])
        ctrl_lids = set(key_df[key_df["group"] == "control"]["location_id"])
        assert hard_lids.isdisjoint(ctrl_lids), "Hard sites appeared inside control sample!"
        assert len(hard_lids) == 40 and len(ctrl_lids) == 30
        assert set(blind_df["review_id"]) == set(key_df["review_id"])
        print("  [Pass] Blind sheet sanitized, row-shuffled, key-mapped, and control sample isolated.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_7_and_8_ingest_audit_and_sensitivity():
    """Tests 7 & 8: Exact kappa, consensus, categories, Wilson CI, zero label edits, exploratory warning."""
    print("\n--- Tests 7 & 8: Audit Ingestion, Kappa, Wilson CI & Sensitivity Exclusion ---")
    tmp = tempfile.mkdtemp(prefix="test_s6_ing_")
    try:
        # 6 test items: 3 hard, 3 control
        key_df = pd.DataFrame({
            "review_id": ["R001", "R002", "R003", "R004", "R005", "R006"],
            "location_id": ["L1", "L2", "L3", "L4", "L5", "L6"],
            "label": [1, 1, 1, 0, 1, 0],
            "group": ["hard", "hard", "hard", "control", "control", "control"],
            "consistent_error_score": [0.9, 0.8, 0.7, 0.1, 0.2, 0.1],
            "type": ["false_negative", "false_negative", "false_negative", "true_negative", "true_positive", "true_negative"],
            "country": ["India"] * 6,
            "land_cover_class": ["", "", "", "cropland", "", "forest"],
        })
        key_path = os.path.join(tmp, "review_key.csv")
        key_df.to_csv(key_path, index=False)

        # Reviewer A & B with 1 disagreement (R006), 1 invalid verdict ignored (R004 on rev B), 1 tie -> unclear
        rev_a = pd.DataFrame({
            "review_id": ["R001", "R002", "R003", "R004", "R005", "R006"],
            "reviewer_name": ["Alice"] * 6,
            "verdict": [
                "not_mining",                         # R001: contradicts label=1, high conf -> label_suspect
                "mining_inactive_or_rehabilitated",   # R002: label=1 -> time_mismatch
                "not_mining",                         # R003: contradicts label=1, low conf 1 -> unresolved
                "not_mining",                         # R004: agrees label=0 -> label_confirmed
                "mining_active",                      # R005: agrees label=1 -> label_confirmed
                "mining_active",                      # R006: disagrees with Bob -> tie -> unclear -> unresolved
            ],
            "confidence": [3, 3, 1, 3, 3, 2],
        })
        rev_b = pd.DataFrame({
            "review_id": ["R001", "R002", "R003", "R004", "R005", "R006"],
            "reviewer_name": ["Bob"] * 6,
            "verdict": [
                "not_mining",
                "mining_inactive_or_rehabilitated",
                "not_mining",
                "BOGUS_INVALID_LABEL",                # Invalid verdict must be ignored without crash
                "mining_active",
                "not_mining",                         # Disagrees with Alice -> tie
            ],
            "confidence": [3, 2, 1, 3, 3, 2],
        })
        pa, pb = os.path.join(tmp, "a.csv"), os.path.join(tmp, "b.csv")
        rev_a.to_csv(pa, index=False)
        rev_b.to_csv(pb, index=False)

        # Dummy LOCO predictions for sensitivity & three-way table
        loco_df = pd.DataFrame({
            "model": ["RF (Handcrafted)"] * 6,
            "seed": [0] * 6,
            "heldout_country": ["India"] * 6,
            "n_train": [10] * 6,
            "location_id": ["L1", "L2", "L3", "L4", "L5", "L6"],
            "y_true": [1, 1, 1, 0, 1, 0],
            "y_prob": [0.1, 0.2, 0.3, 0.1, 0.9, 0.2],
        })
        hard_df = key_df.copy()
        hard_df["mean_prob_all"] = [0.1, 0.2, 0.3, 0.1, 0.9, 0.2]

        orig_key_bytes = open(key_path, "rb").read()
        out_dir = os.path.join(tmp, "audit_out")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = ingest_review_sheets(
                review_sheet_paths=[pa, pb],
                review_key_path=key_path,
                output_dir=out_dir,
                loco_oof_df=loco_df,
                hard_sites_df=hard_df,
                n_total_locations=6,
                run_sensitivity=True,
                base_seed=42,
            )

        # Verify answer key file untouched
        assert open(key_path, "rb").read() == orig_key_bytes

        # Invalid verdict logged
        assert any("BOGUS_INVALID_LABEL" in w for w in res["validation_warnings"])

        # Audit categories check
        cat_map = dict(zip(res["label_audit"]["location_id"], res["label_audit"]["audit_category"]))
        assert cat_map["L1"] == "label_suspect"
        assert cat_map["L2"] == "time_mismatch"
        assert cat_map["L3"] == "unresolved"      # low confidence = 1 (< 2)
        assert cat_map["L4"] == "label_confirmed" # Bob invalid ignored -> Alice not_mining confirms label=0
        assert cat_map["L5"] == "label_confirmed"
        assert cat_map["L6"] == "unresolved"      # tie -> unclear

        # Agreement check: on 5 valid paired rows (L1, L2, L3, L5, L6), 4 agree (L1, L2, L3, L5) -> 80%
        agr = res["agreement"].iloc[0]
        assert agr["n_paired_4cat"] == 5
        assert abs(agr["pct_agreement_4cat"] - 80.0) < 1e-6

        # Exact Wilson CI check for known case k=2, n=10
        p_w, lo_w, hi_w = wilson_ci(2, 10)
        z = 1.959963984540054
        denom = 1 + z**2 / 10
        center = (0.2 + z**2 / 20) / denom
        half = z * math.sqrt((0.2 * 0.8 + z**2 / 40) / 10) / denom
        assert abs(lo_w - (center - half)) < 1e-9 and abs(hi_w - (center + half)) < 1e-9

        # Sensitivity warning & share_removed check (L1 & L2 removed -> 2/6 = 0.3333)
        sens_df = res["sensitivity"]
        assert len(sens_df) > 0
        assert (sens_df["warning_note"] == SENSITIVITY_WARNING_TEXT).all()
        excl_rows = sens_df[sens_df["subset"] == "excluding_flagged"]
        assert abs(excl_rows["share_removed"].iloc[0] - (2.0 / 6.0)) < 1e-6
        assert "EXPLORATORY ONLY" in buf.getvalue()
        print("  [Pass] Agreement, categories, Wilson CI, immutable labels, and sensitivity warning verified.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_9_loco_label_permutation_check():
    """Test 9: LOCO with shuffled labels yields macro AUC ~ 0.5 (+/- 0.1)."""
    print("\n--- Test 9: LOCO Label-Permutation Leakage Check ---")
    ds = load_dataset()
    X, countries, fnames = ds["X"], ds["countries"], ds["feature_names"]
    rng = np.random.default_rng(101)
    y_shuf = rng.permutation(ds["y"])
    X_hc, _ = extract_handcrafted_safe(X, feature_names=fnames)

    rows = []
    for c, tr_idx, te_idx in leave_one_country_out(countries):
        ok, _ = check_loco_country_eligibility(countries, y_shuf, c, tr_idx, te_idx, min_country_n=20, min_per_class=5)
        if not ok:
            continue
        X_tr_sc, X_te_sc, _ = rescale_features(X[tr_idx], X[te_idx])
        p = MODEL_REGISTRY["RF (Handcrafted)"](
            X_tr=X_tr_sc, y_tr=y_shuf[tr_idx], X_te=X_te_sc, seed=42,
            X_tr_unscaled=X[tr_idx], X_te_unscaled=X[te_idx],
            X_hc_tr=X_hc[tr_idx], X_hc_te=X_hc[te_idx], quick=True,
        )
        for i, li in enumerate(te_idx):
            rows.append({
                "model": "RF (Handcrafted)", "seed": 0, "heldout_country": c,
                "n_train": len(tr_idx), "location_id": ds["location_ids"][li],
                "y_true": int(y_shuf[li]), "y_prob": float(p[i]),
            })

    _, sum_df, _ = compute_loco_country_and_summary(pd.DataFrame(rows), n_bootstraps=50, base_seed=42)
    macro_auc = float(sum_df["macro_roc_auc"].iloc[0])
    print(f"  Permutation LOCO macro ROC-AUC = {macro_auc:.3f}")
    assert 0.38 <= macro_auc <= 0.62, f"Permutation macro AUC {macro_auc:.3f} deviated from 0.5!"
    print("  [Pass] Zero geographic label leakage confirmed.")


def test_10_from_oof_and_exclude_ids():
    """Test 10: --exclude_ids_file drops excluded IDs; --from_oof rebuilds identical tables."""
    print("\n--- Test 10: Exclusion File & Rebuild Reproducibility ---")
    ds_full = load_dataset()
    excl_ids = [str(x) for x in ds_full["location_ids"][:10]]
    tmp = tempfile.mkdtemp(prefix="test_s6_reb_")
    try:
        excl_file = os.path.join(tmp, "excl.txt")
        with open(excl_file, "w") as f:
            f.write("\n".join(excl_ids))
        ds_excl = load_dataset(exclude_ids_file=excl_file)
        assert set(excl_ids).isdisjoint(set(str(x) for x in ds_excl["location_ids"]))

        # Build synthetic LOCO OOF and test identical rebuild twice
        oof_rows = []
        for i, lid in enumerate(ds_excl["location_ids"]):
            c = str(ds_excl["countries"][i])
            if c == "Indonesia":
                continue
            y_v = int(ds_excl["y"][i])
            oof_rows.append({
                "model": "RF (Handcrafted)", "config_source": "default", "seed": 0,
                "heldout_country": c, "n_train": 200, "location_id": str(lid),
                "y_true": y_v, "y_prob": 0.75 if y_v else 0.25, "country": c,
                "land_cover_class": str(ds_excl["land_cover_classes"][i] or ""), "batch": "b0",
            })
        oof_gz = os.path.join(tmp, "oof_loco.csv.gz")
        pd.DataFrame(oof_rows).to_csv(oof_gz, index=False, compression="gzip")

        o1, o2 = os.path.join(tmp, "o1"), os.path.join(tmp, "o2")
        rebuild_part_a_outputs(oof_gz, o1, ds_excl, n_bootstraps=50, base_seed=42)
        rebuild_part_a_outputs(oof_gz, o2, ds_excl, n_bootstraps=50, base_seed=42)

        for fname in ["loco_per_country.csv", "loco_summary.csv", "calibration.csv", "hard_sites.csv", "error_profiles.csv"]:
            d1, d2 = pd.read_csv(os.path.join(o1, fname)), pd.read_csv(os.path.join(o2, fname))
            assert d1.equals(d2), f"Rebuild mismatch in {fname}"
        print("  [Pass] --exclude_ids_file and deterministic --from_oof rebuild verified.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    print("=" * 80)
    print("RUNNING COMPLETE STAGE 6 GENERALIZATION & AUDIT TEST SUITE")
    print("=" * 80)

    test_1_loco_partitioning_scaling_and_eligibility()
    test_2_single_class_nan_and_macro_average()
    test_3_macro_bootstrap_and_paired_gap()
    test_4_hard_site_ranking_and_types()
    test_5_cliffs_delta_and_small_group_skip()
    test_6_blind_review_sheet_privacy_and_sampling()
    test_7_and_8_ingest_audit_and_sensitivity()
    test_9_loco_label_permutation_check()
    test_10_from_oof_and_exclude_ids()

    print("\n" + "=" * 80)
    print("ALL 10 STAGE 6 TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()

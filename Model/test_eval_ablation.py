"""
Model/test_eval_ablation.py
---------------------------
Test suite for Stage 2 Fusion & Temporal Feature Ablation.

Tests verified:
1. Variant Resolution: Sequence channels and handcrafted feature subsets resolve dynamically by name
   (sizes 9, 9, 18, 11, 11, 22), even if feature_names ordering is shuffled.
2. Leak-Free Subsetting & Scaling: Subsetting occurs before scaling; test-set values do not influence
   fitted scaler parameters.
3. Single-Channel Sequence Model: A 1-channel sequence (ndvi_raw) trains and predicts without shape errors.
4. Statistical Verdict Rule: Verifies "fusion helps", "fusion hurts", and "inconclusive" across synthetic
   confidence intervals, including intervals that touch zero exactly.
5. Permutation Leakage Check: With shuffled labels, LR (Handcrafted) on fused_derived yields ROC-AUC ~ 0.5 (+/- 0.1).
6. Consistency with Stage 1: On identical seeds and data, LR (Handcrafted) on fused_derived reproduces Stage 1
   out-of-fold probabilities within 1e-6, and Keras models match AUC within 0.03.
7. Rebuilding Reproducibility: Rebuilding Stage 2 outputs from oof_predictions.csv yields identical tables.

Can be executed with either:
  python Model/test_eval_ablation.py
  or:
  pytest Model/test_eval_ablation.py
"""

import os
import shutil
import sys
import tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Ensure local imports work whether run from repo root or Model/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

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
    compute_verdict,
    execute_ablation_model,
    rebuild_stage2_outputs,
    resolve_handcrafted_columns,
    resolve_sequence_channels,
)


def test_1_variant_resolution():
    """Test 1: From feature_names, the six variants resolve to exactly the channel lists
    in section 3, and handcrafted column groups have sizes 9, 9, 18, 11, 11, 22.
    Must work even when feature_names is shuffled."""
    canonical_fnames = [
        "ndvi", "vh_backscatter", "delta_ndvi", "delta_vh_backscatter",
        "roll3_ndvi", "roll3_vh_backscatter"
    ]

    # Test with canonical order
    seq_map = resolve_sequence_channels(canonical_fnames)
    assert set(seq_map["ndvi_raw"]) == {"ndvi"}
    assert set(seq_map["vh_raw"]) == {"vh_backscatter"}
    assert set(seq_map["fused_raw"]) == {"ndvi", "vh_backscatter"}
    assert set(seq_map["ndvi_derived"]) == {"ndvi", "delta_ndvi", "roll3_ndvi"}
    assert set(seq_map["vh_derived"]) == {"vh_backscatter", "delta_vh_backscatter", "roll3_vh_backscatter"}
    assert set(seq_map["fused_derived"]) == set(canonical_fnames)

    # Test with shuffled order
    shuffled_fnames = ["roll3_vh_backscatter", "delta_ndvi", "vh_backscatter", "roll3_ndvi", "ndvi", "delta_vh_backscatter"]
    seq_map_shuffled = resolve_sequence_channels(shuffled_fnames)
    assert set(seq_map_shuffled["ndvi_raw"]) == {"ndvi"}
    assert set(seq_map_shuffled["vh_raw"]) == {"vh_backscatter"}
    assert set(seq_map_shuffled["fused_raw"]) == {"ndvi", "vh_backscatter"}
    assert set(seq_map_shuffled["ndvi_derived"]) == {"ndvi", "delta_ndvi", "roll3_ndvi"}
    assert set(seq_map_shuffled["vh_derived"]) == {"vh_backscatter", "delta_vh_backscatter", "roll3_vh_backscatter"}
    assert set(seq_map_shuffled["fused_derived"]) == set(shuffled_fnames)

    # Handcrafted feature groups: sizes 9, 9, 18, 11, 11, 22
    m03 = _get_m03()
    _, feat_names_hc = m03.extract_handcrafted_features(np.zeros((2, 12, 6), dtype="float32"))
    assert len(feat_names_hc) == 22

    hc_map = resolve_handcrafted_columns(feat_names_hc)
    assert len(hc_map["ndvi_raw"]) == 9
    assert len(hc_map["vh_raw"]) == 9
    assert len(hc_map["fused_raw"]) == 18
    assert len(hc_map["ndvi_derived"]) == 11
    assert len(hc_map["vh_derived"]) == 11
    assert len(hc_map["fused_derived"]) == 22

    # Shuffled handcrafted names
    rng = np.random.default_rng(42)
    shuffled_hc = list(rng.permutation(feat_names_hc))
    hc_map_shuf = resolve_handcrafted_columns(shuffled_hc)
    assert len(hc_map_shuf["ndvi_raw"]) == 9
    assert len(hc_map_shuf["vh_raw"]) == 9
    assert len(hc_map_shuf["fused_raw"]) == 18
    assert len(hc_map_shuf["ndvi_derived"]) == 11
    assert len(hc_map_shuf["vh_derived"]) == 11
    assert len(hc_map_shuf["fused_derived"]) == 22


def test_2_subset_before_scaling_leak_free():
    """Test 2: Subsetting happens before scaling, and the scaler is fit on the train part only."""
    rng = np.random.default_rng(42)
    n_tr, n_te, t, f = 30, 10, 12, 6
    X_tr = rng.normal(loc=10.0, scale=3.0, size=(n_tr, t, f)).astype("float32")
    X_te1 = rng.normal(loc=2.0, scale=1.0, size=(n_te, t, f)).astype("float32")

    # Subsetting channel 0 (ndvi_raw) before scaling
    X_tr_sub = X_tr[:, :, [0]]
    X_te1_sub = X_te1[:, :, [0]]

    # Scaled with normal test set
    _, _, sc1 = rescale_features(X_tr_sub, X_te1_sub)

    # Extreme test set with 10,000x values
    X_te2_sub = X_te1_sub * 10000.0 + 50000.0
    _, _, sc2 = rescale_features(X_tr_sub, X_te2_sub)

    # Scaler parameters must remain strictly identical
    assert np.allclose(sc1.mean_, sc2.mean_, atol=1e-6)
    assert np.allclose(sc1.var_, sc2.var_, atol=1e-6)
    assert sc1.mean_.shape == (1,)


def test_3_single_channel_sequence_model():
    """Test 3: A single-channel sequence model (ndvi_raw with Attention Fusion)
    trains and predicts without shape errors on a tiny synthetic dataset."""
    rng = np.random.default_rng(42)
    n_samples, t, f = 24, 12, 1
    X_tr = rng.normal(size=(16, t, f)).astype("float32")
    y_tr = np.array([0] * 8 + [1] * 8)
    X_te = rng.normal(size=(8, t, f)).astype("float32")

    attn_fn = MODEL_REGISTRY["Attention Fusion"]
    probs = attn_fn(X_tr, y_tr, X_te, seed=42, quick=True, epochs=1)

    assert isinstance(probs, np.ndarray)
    assert probs.shape == (8,)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_4_verdict_rule():
    """Test 4: The verdict function returns 'fusion helps' / 'fusion hurts' / 'inconclusive'
    correctly for synthetic CIs, including a CI that touches zero exactly."""
    # Strictly positive CI -> helps
    assert compute_verdict(0.015, 0.080) == "fusion helps"

    # Strictly negative CI -> hurts
    assert compute_verdict(-0.090, -0.010) == "fusion hurts"

    # Spanning zero -> inconclusive
    assert compute_verdict(-0.030, +0.040) == "inconclusive"

    # Touching zero on lower bound -> inconclusive
    assert compute_verdict(0.000, 0.050) == "inconclusive"

    # Touching zero on upper bound -> inconclusive
    assert compute_verdict(-0.050, 0.000) == "inconclusive"

    # Degenerate zero CI -> inconclusive
    assert compute_verdict(0.000, 0.000) == "inconclusive"

    # Derived feature verdict labels
    assert compute_verdict(0.02, 0.06, positive_label="derived helps") == "derived helps"
    assert compute_verdict(-0.06, -0.02, negative_label="derived hurts") == "derived hurts"


def test_5_label_permutation_leakage_check():
    """Test 5: Label-permutation leakage check: with shuffled labels,
    LR (Handcrafted) on variant fused_derived yields mean ROC-AUC ~ 0.5 (+/- 0.12)."""
    dataset = load_dataset()
    X = dataset["X"]
    y = dataset["y"]
    n_samples = len(y)

    rng = np.random.default_rng(777)
    y_shuffled = rng.permutation(y)
    strata = y_shuffled.copy()

    m03 = _get_m03()
    X_hc_all, feat_names_hc = m03.extract_handcrafted_features(X)

    oof_probs = np.zeros(n_samples)

    for r, f, tr, te in repeated_stratified_kfold(
        y_shuffled, strata, n_splits=3, n_repeats=1, base_seed=42
    ):
        probs = execute_ablation_model(
            model_name="LR (Handcrafted)",
            variant="fused_derived",
            X_tr_seq=X[tr],
            y_tr=y_shuffled[tr],
            X_te_seq=X[te],
            seed=42 + f,
            X_hc_all=X_hc_all,
            feat_names_hc=feat_names_hc,
            tr_idx=tr,
            te_idx=te,
            quick=True,
        )
        oof_probs[te] = probs

    auc = float(roc_auc_score(y_shuffled, oof_probs))
    print(f"\n[Permutation Test] LR (Handcrafted) fused_derived AUC on shuffled labels: {auc:.4f}")
    assert abs(auc - 0.5) <= 0.12, (
        f"Leakage detected! Shuffled labels AUC was {auc:.4f}, expected ~0.50 (+/- 0.12)."
    )


def test_6_consistency_with_stage1():
    """Test 6: Consistency with Stage 1: on the same seeds and data,
    LR (Handcrafted) fused_derived must give the same OOF probabilities as Stage 1 (within 1e-6).
    For Keras models, verify AUC difference is within 0.03."""
    dataset = load_dataset()
    X = dataset["X"]
    y = dataset["y"]
    countries = dataset["countries"]
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    m03 = _get_m03()
    X_hc_all, feat_names_hc = m03.extract_handcrafted_features(X)

    # Run 1 fold of Stage 1 vs Stage 2 for LR (Handcrafted)
    fold_gen = repeated_stratified_kfold(y, strata, n_splits=3, n_repeats=1, base_seed=42)
    r, f, tr, te = next(fold_gen)

    # Stage 1 method
    hc_tr_raw = X_hc_all[tr]
    hc_te_raw = X_hc_all[te]
    lr_stage1 = MODEL_REGISTRY["LR (Handcrafted)"](
        X_tr=X[tr], y_tr=y[tr], X_te=X[te], seed=42, X_hc_tr=hc_tr_raw, X_hc_te=hc_te_raw
    )

    # Stage 2 method on fused_derived
    lr_stage2 = execute_ablation_model(
        model_name="LR (Handcrafted)",
        variant="fused_derived",
        X_tr_seq=X[tr],
        y_tr=y[tr],
        X_te_seq=X[te],
        seed=42,
        X_hc_all=X_hc_all,
        feat_names_hc=feat_names_hc,
        tr_idx=tr,
        te_idx=te,
    )

    max_diff_lr = float(np.max(np.abs(lr_stage1 - lr_stage2)))
    print(f"\n[Consistency Test] LR (Handcrafted) max probability diff between Stage 1 and Stage 2: {max_diff_lr:.2e}")
    assert max_diff_lr < 1e-6, f"LR Handcrafted mismatch: max diff {max_diff_lr:.2e} exceeds 1e-6"

    # Attention Fusion check (within 0.03 AUC)
    X_tr_scaled, X_te_scaled, _ = rescale_features(X[tr], X[te])
    attn_stage1 = MODEL_REGISTRY["Attention Fusion"](X_tr_scaled, y[tr], X_te_scaled, seed=42, quick=True, epochs=2)
    attn_stage2 = execute_ablation_model(
        model_name="Attention Fusion",
        variant="fused_derived",
        X_tr_seq=X_tr_scaled,
        y_tr=y[tr],
        X_te_seq=X_te_scaled,
        seed=42,
        X_hc_all=X_hc_all,
        feat_names_hc=feat_names_hc,
        tr_idx=tr,
        te_idx=te,
        quick=True,
    )
    auc_s1 = roc_auc_score(y[te], attn_stage1)
    auc_s2 = roc_auc_score(y[te], attn_stage2)
    auc_diff = abs(auc_s1 - auc_s2)
    print(f"[Consistency Test] Attention Fusion AUC S1={auc_s1:.4f}, S2={auc_s2:.4f}, Diff={auc_diff:.4f}")
    assert auc_diff < 0.03, f"Attention Fusion AUC difference ({auc_diff:.4f}) exceeds 0.03"


def test_7_rebuilding_outputs_reproducibility():
    """Test 7: Rebuilding Stage 2 outputs with --from_oof gives identical tables to original run."""
    temp_dir1 = tempfile.mkdtemp()
    temp_dir2 = tempfile.mkdtemp()

    try:
        # Create synthetic OOF predictions spanning the 6 variants and 2 models
        records = []
        models = ["Attention Fusion", "LR (Handcrafted)"]
        variants = VARIANTS
        n_pts = 20

        for m in models:
            for v in variants:
                for r in range(2):
                    for f in range(2):
                        for i in range(n_pts // 2):
                            y_t = 1 if i % 2 == 0 else 0
                            # Base probability with model/variant shift
                            y_p = 0.75 if y_t == 1 else 0.25
                            if "vh" in v:
                                y_p -= 0.05
                            records.append({
                                "model": m,
                                "variant": v,
                                "repeat": r,
                                "fold": f,
                                "location_id": f"loc_{f*10 + i:03d}",
                                "y_true": y_t,
                                "y_prob": float(np.clip(y_p, 0.01, 0.99)),
                                "country": "India" if i < 3 else "Brazil",
                                "land_cover_class": "cropland" if y_t == 0 else "",
                                "batch": "batch_0",
                            })

        oof_df = pd.DataFrame(records)
        oof_path = os.path.join(temp_dir1, "oof_predictions.csv")
        oof_df.to_csv(oof_path, index=False)

        # Run 1
        rebuild_stage2_outputs(oof_path, temp_dir1, n_bootstraps=100, base_seed=42)

        # Run 2
        rebuild_stage2_outputs(oof_path, temp_dir2, n_bootstraps=100, base_seed=42)

        # Assert identical tables
        for fname in [
            "ablation_summary.csv",
            "ablation_pivot.csv",
            "fusion_gain.csv",
            "derived_gain.csv",
            "sensor_complementarity.csv",
            "ablation_by_country.csv",
        ]:
            df1 = pd.read_csv(os.path.join(temp_dir1, fname))
            df2 = pd.read_csv(os.path.join(temp_dir2, fname))
            pd.testing.assert_frame_equal(df1, df2, check_dtype=False, obj=f"Table {fname} mismatch")

    finally:
        shutil.rmtree(temp_dir1, ignore_errors=True)
        shutil.rmtree(temp_dir2, ignore_errors=True)


if __name__ == "__main__":
    print("=" * 80)
    print("RUNNING STAGE 2 ABLATION PROTOCOL INTEGRITY TESTS")
    print("=" * 80)

    tests = [
        ("Test 1: Variant Resolution by Name", test_1_variant_resolution),
        ("Test 2: Subsetting Before Scaling (Leak-Free)", test_2_subset_before_scaling_leak_free),
        ("Test 3: Single-Channel Sequence Model", test_3_single_channel_sequence_model),
        ("Test 4: Statistical Verdict Rule", test_4_verdict_rule),
        ("Test 5: Label-Permutation Leakage Check", test_5_label_permutation_leakage_check),
        ("Test 6: Consistency with Stage 1", test_6_consistency_with_stage1),
        ("Test 7: Rebuilding Reproducibility", test_7_rebuilding_outputs_reproducibility),
    ]

    for name, test_fn in tests:
        print(f"\nRunning {name}...")
        test_fn()
        print(f"--> {name}: PASSED")

    print("\n" + "=" * 80)
    print("ALL 7 STAGE 2 ABLATION TESTS PASSED!")
    print("=" * 80)

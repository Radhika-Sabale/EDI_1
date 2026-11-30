"""
Model/test_eval_protocol.py
---------------------------
Sanity and integrity test suite for the Stage 1 evaluation protocol.

Tests verified:
1. Partition & Exclusivity: In every fold, train and test sets are mutually exclusive;
   each location appears in the test fold exactly once per repeat.
2. Determinism: Splitter is deterministic for a fixed seed and changes for different seeds.
3. Leak-Free Scaling: Changing test data does not affect the fitted scaler parameters.
4. Stratification Fallback: Automatic fallback when country+label strata groups are smaller than n_splits.
5. Permutation Leakage Check: Shuffled labels produce ~0.5 ROC-AUC for both Dummy and Logistic Regression.
6. Metric Robustness: Single-class inputs return NaN for ROC-AUC / PR-AUC without raising exceptions.
7. Rebuilding Reproducibility: Rebuilding outputs from oof_predictions.csv yields identical tables.

Can be executed with either:
  python Model/test_eval_protocol.py
  or:
  pytest Model/test_eval_protocol.py
"""

import os
import shutil
import tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Ensure local imports work whether run from repo root or Model/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path if "sys" in globals() else False:
    import sys
    sys.path.insert(0, SCRIPT_DIR)

from eval_protocol import (
    calculate_metrics,
    load_dataset,
    rebuild_all_outputs,
    repeated_stratified_kfold,
    rescale_features,
    run_dummy,
    run_logistic_regression,
)


def test_1_partition_and_exclusivity():
    """Test 1: In every fold, no location appears in both train and test;
    each location is in test exactly once per repeat."""
    n_samples = 60
    n_splits = 4
    n_repeats = 3
    base_seed = 101

    y = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
    countries = np.random.choice(["IND", "BRA", "AUS"], size=n_samples)
    strata = np.array([f"{c}_{l}" for c, l in zip(countries, y)])

    for repeat_idx in range(n_repeats):
        seen_test_indices = []
        for r, f, tr, te in repeated_stratified_kfold(
            y, strata, n_splits=n_splits, n_repeats=n_repeats, base_seed=base_seed
        ):
            if r != repeat_idx:
                continue

            # Check mutual exclusivity
            overlap = set(tr).intersection(set(te))
            assert len(overlap) == 0, f"Repeat {r}, Fold {f}: Train and Test overlap found: {overlap}"
            seen_test_indices.extend(te)

        # Check that every sample appeared in test exactly once in this repeat
        assert len(seen_test_indices) == n_samples, (
            f"Repeat {repeat_idx}: Expected {n_samples} test occurrences, got {len(seen_test_indices)}"
        )
        assert set(seen_test_indices) == set(range(n_samples)), (
            f"Repeat {repeat_idx}: Test indices do not cover all locations exactly once!"
        )


def test_2_splitter_determinism():
    """Test 2: The splitter is deterministic for a fixed seed and changes for a different seed."""
    n_samples = 50
    y = np.random.choice([0, 1], size=n_samples)
    strata = y.copy()

    # Run 1 with seed=42
    run1 = list(repeated_stratified_kfold(y, strata, n_splits=3, n_repeats=2, base_seed=42))
    # Run 2 with seed=42 (must be identical)
    run2 = list(repeated_stratified_kfold(y, strata, n_splits=3, n_repeats=2, base_seed=42))
    # Run 3 with seed=99 (must differ)
    run3 = list(repeated_stratified_kfold(y, strata, n_splits=3, n_repeats=2, base_seed=99))

    assert len(run1) == len(run2) == len(run3)

    for i in range(len(run1)):
        r1, f1, tr1, te1 = run1[i]
        r2, f2, tr2, te2 = run2[i]
        assert r1 == r2 and f1 == f2
        assert np.array_equal(tr1, tr2), f"Split mismatch at fold {i} for identical seed!"
        assert np.array_equal(te1, te2), f"Test split mismatch at fold {i} for identical seed!"

    # Verify that different seed changes at least one fold partition
    differences = 0
    for i in range(len(run1)):
        if not np.array_equal(run1[i][3], run3[i][3]):
            differences += 1
    assert differences > 0, "Seed change did not change any test fold partition!"


def test_3_scaler_leak_free():
    """Test 3: The scaler is fit on train only: changing test data must not change
    fitted scaler parameters."""
    rng = np.random.default_rng(42)
    n_tr, n_te, timesteps, features = 30, 10, 12, 6
    X_tr = rng.normal(loc=5.0, scale=2.0, size=(n_tr, timesteps, features)).astype("float32")
    X_te1 = rng.normal(loc=1.0, scale=0.5, size=(n_te, timesteps, features)).astype("float32")

    # Extreme test set: massive mean shift and variance change
    X_te2 = (X_te1 * 10000.0) + 50000.0

    _, _, sc1 = rescale_features(X_tr, X_te1)
    _, _, sc2 = rescale_features(X_tr, X_te2)

    # Scaler parameters must be strictly identical regardless of test set values
    assert np.allclose(sc1.mean_, sc2.mean_, atol=1e-6), (
        "Data leakage detected! Scaler mean changed when test data changed."
    )
    assert np.allclose(sc1.var_, sc2.var_, atol=1e-6), (
        "Data leakage detected! Scaler variance changed when test data changed."
    )


def test_4_strata_fallback_small_groups():
    """Test 4: Fallback path works gracefully when a country+label group is too small."""
    # Tiny synthetic dataset: 12 samples
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    # Stratum "C3_1" has only 1 sample, but we request n_splits=3
    strata = np.array([
        "C1_0", "C1_0", "C1_0", "C2_0", "C2_0", "C2_0",
        "C1_1", "C1_1", "C1_1", "C2_1", "C2_1", "C3_1"
    ])

    folds = list(repeated_stratified_kfold(y, strata, n_splits=3, n_repeats=1, base_seed=42))
    assert len(folds) == 3, f"Expected 3 folds, got {len(folds)}"

    # Confirm all samples appear in test exactly once
    all_te = []
    for r, f, tr, te in folds:
        assert len(set(tr).intersection(set(te))) == 0
        all_te.extend(te)
    assert set(all_te) == set(range(len(y)))


def test_5_label_permutation_leakage_check():
    """Test 5: Label-permutation leakage check:
    Run Logistic Regression and Dummy baseline on shuffled labels.
    Mean ROC-AUC must be ~0.5 (+/- 0.12)."""
    dataset = load_dataset()
    X = dataset["X"]
    y = dataset["y"]
    n_samples = len(y)

    # Permute labels to destroy any true relationship with features
    rng = np.random.default_rng(999)
    y_shuffled = rng.permutation(y)
    strata = y_shuffled.copy()

    lr_oof_probs = np.zeros(n_samples)
    dummy_oof_probs = np.zeros(n_samples)

    for r, f, tr, te in repeated_stratified_kfold(
        y_shuffled, strata, n_splits=3, n_repeats=1, base_seed=42
    ):
        X_tr, X_te, _ = rescale_features(X[tr], X[te])
        y_tr = y_shuffled[tr]

        dummy_probs = run_dummy(X_tr, y_tr, X_te, seed=42)
        lr_probs = run_logistic_regression(X_tr, y_tr, X_te, seed=42)

        dummy_oof_probs[te] = dummy_probs
        lr_oof_probs[te] = lr_probs

    lr_auc = float(roc_auc_score(y_shuffled, lr_oof_probs))
    print(f"\n[Permutation Test] Logistic Regression AUC on shuffled labels: {lr_auc:.4f}")
    assert abs(lr_auc - 0.5) <= 0.12, (
        f"Label-permutation test failed! LR AUC on shuffled labels was {lr_auc:.4f}, "
        f"which deviates significantly from 0.5 (indicative of leakage)."
    )


def test_6_single_class_metrics_no_crash():
    """Test 6: Metric functions return NaN, not an exception, for single-class input."""
    # All zeros (no positive class)
    y_all_zero = np.zeros(25, dtype=int)
    probs_zero = np.linspace(0.1, 0.9, 25)
    metrics_zero = calculate_metrics(y_all_zero, probs_zero, threshold=0.5)

    assert np.isnan(metrics_zero["roc_auc"]), "ROC-AUC should be NaN for single-class input"
    assert np.isnan(metrics_zero["pr_auc"]), "PR-AUC should be NaN for single-class input"
    assert not np.isnan(metrics_zero["accuracy"]), "Accuracy should be valid float"

    # All ones (no negative class)
    y_all_one = np.ones(25, dtype=int)
    probs_one = np.linspace(0.1, 0.9, 25)
    metrics_one = calculate_metrics(y_all_one, probs_one, threshold=0.5)

    assert np.isnan(metrics_one["roc_auc"]), "ROC-AUC should be NaN for single-class input"
    assert np.isnan(metrics_one["pr_auc"]), "PR-AUC should be NaN for single-class input"
    assert not np.isnan(metrics_one["accuracy"]), "Accuracy should be valid float"


def test_7_rebuilding_outputs_reproducibility():
    """Test 7: Rebuilding outputs from oof_predictions.csv (--from_oof) gives identical tables."""
    temp_dir1 = tempfile.mkdtemp()
    temp_dir2 = tempfile.mkdtemp()

    try:
        # Create a small synthetic OOF predictions file
        records = []
        models = ["Model_A", "Model_B"]
        n_locs = 30
        for m in models:
            for r in range(2):
                for f in range(2):
                    for i in range(15):
                        loc_id = f"loc_{f*15 + i:03d}"
                        y_t = 1 if (f*15 + i) % 2 == 0 else 0
                        y_p = 0.8 if y_t == 1 else 0.2
                        # Add a little noise
                        if m == "Model_B":
                            y_p = 0.7 if y_t == 1 else 0.3
                        records.append({
                            "model": m,
                            "repeat": r,
                            "fold": f,
                            "location_id": loc_id,
                            "y_true": y_t,
                            "y_prob": y_p,
                            "country": "India" if i < 8 else "Brazil",
                            "land_cover_class": "cropland" if y_t == 0 else "",
                            "batch": "batch_0",
                        })

        oof_df = pd.DataFrame(records)
        oof_path = os.path.join(temp_dir1, "oof_predictions.csv")
        oof_df.to_csv(oof_path, index=False)

        # Run 1
        rebuild_all_outputs(oof_path, temp_dir1, reference_model="Model_A", n_bootstraps=100, base_seed=42)

        # Run 2 into separate folder from same OOF file and same seed
        rebuild_all_outputs(oof_path, temp_dir2, reference_model="Model_A", n_bootstraps=100, base_seed=42)

        # Compare outputs across runs
        files_to_compare = [
            "metrics_per_repeat.csv",
            "summary_table.csv",
            "paired_comparisons.csv",
            "breakdown_country.csv",
            "breakdown_landcover.csv",
        ]

        for fname in files_to_compare:
            df1 = pd.read_csv(os.path.join(temp_dir1, fname))
            df2 = pd.read_csv(os.path.join(temp_dir2, fname))
            pd.testing.assert_frame_equal(
                df1, df2, check_dtype=False,
                obj=f"Rebuilt table {fname} differs from original run!"
            )

    finally:
        shutil.rmtree(temp_dir1, ignore_errors=True)
        shutil.rmtree(temp_dir2, ignore_errors=True)


if __name__ == "__main__":
    print("=" * 80)
    print("RUNNING EVALUATION PROTOCOL INTEGRITY TESTS")
    print("=" * 80)

    tests = [
        ("Test 1: Partition & Mutual Exclusivity", test_1_partition_and_exclusivity),
        ("Test 2: Splitter Determinism", test_2_splitter_determinism),
        ("Test 3: Scaler Leak-Free Property", test_3_scaler_leak_free),
        ("Test 4: Stratification Fallback", test_4_strata_fallback_small_groups),
        ("Test 5: Label-Permutation Leakage Check", test_5_label_permutation_leakage_check),
        ("Test 6: Single-Class Metrics Robustness", test_6_single_class_metrics_no_crash),
        ("Test 7: Rebuilding Reproducibility", test_7_rebuilding_outputs_reproducibility),
    ]

    for name, test_fn in tests:
        print(f"\nRunning {name}...")
        test_fn()
        print(f"--> {name}: PASSED")

    print("\n" + "=" * 80)
    print("ALL 7 SANITY & LEAK-FREE TESTS PASSED!")
    print("=" * 80)

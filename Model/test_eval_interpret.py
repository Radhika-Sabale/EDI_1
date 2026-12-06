"""
Model/test_eval_interpret.py
----------------------------
Comprehensive unit and integration tests for Stage 7 (`eval_interpret.py`).
Covers all 12 verification requirements in plain Python (`python Model/test_eval_interpret.py`)
or pytest without modifying any existing project files.
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".keras_temp")
    )
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow import keras
from tensorflow.keras import layers

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from eval_protocol import repeated_stratified_kfold, rescale_features
from eval_models import DEFAULT_CONFIGS, build_neural_model_from_config
from eval_interpret import (
    FAITHFULNESS_THRESHOLDS,
    SUPPORTED_ATTENTION_MODELS,
    _cv_attention_discriminability,
    apply_baseline_replacement,
    compute_attention_concentration_metrics,
    compute_deletion_curves,
    compute_fold_permutation_importance,
    compute_integrated_gradients,
    compute_occlusion_importance,
    explain_cross_fitted,
    extract_attention_keras,
    interpret_faithfulness,
    resolve_channel_roles,
    resolve_stage7_models,
    run_analyses_from_files,
    select_case_studies,
    train_attention_model,
)


def _make_synthetic_dataset(n_per_class: int = 24, t: int = 12, f: int = 6, seed: int = 123):
    rng = np.random.default_rng(seed)
    n = n_per_class * 2
    X = rng.normal(0.0, 0.3, size=(n, t, f)).astype("float32")
    y = np.array([1] * n_per_class + [0] * n_per_class, dtype=int)
    # Plant clear mining drop at month 5 (idx=4) on ndvi and delta_ndvi
    X[:n_per_class, 4, 0] -= 2.5
    X[:n_per_class, 4, 2] -= 2.5
    lids = np.array([f"mine_{i:03d}" for i in range(n_per_class)] + [f"neg_{i:03d}" for i in range(n_per_class)])
    countries = np.array(["India", "Brazil"] * n_per_class)
    lcs = np.array([None] * n_per_class + ["cropland", "grassland"] * (n_per_class // 2), dtype=object)
    batches = np.array(["batch_0"] * n)
    fnames = ["ndvi", "vh_backscatter", "delta_ndvi", "delta_vh_backscatter", "roll3_ndvi", "roll3_vh_backscatter"]
    return {
        "X": X,
        "y": y,
        "location_ids": lids,
        "countries": countries,
        "land_cover_classes": lcs,
        "batches": batches,
        "feature_names": fnames,
        "file_hash": "synthetic_hash",
    }


class TestStage7Interpretability(unittest.TestCase):
    def test_01_attention_shape_and_sum_and_unsupported_rejected(self):
        rng = np.random.default_rng(7)
        X_seq = rng.normal(size=(8, 12, 6)).astype("float32")
        X_hc = rng.normal(size=(8, 22)).astype("float32")

        for fam in SUPPORTED_ATTENTION_MODELS:
            is_hyb = "Hybrid" in fam
            m = build_neural_model_from_config(fam, DEFAULT_CONFIGS[fam], t=12, f=6, n_hc=22)
            probs, weights = extract_attention_keras(m, X_seq, X_hc if is_hyb else None)
            self.assertEqual(probs.shape, (8,))
            self.assertEqual(weights.shape, (8, 12))
            self.assertTrue(np.allclose(weights.sum(axis=1), 1.0, atol=1e-5))
            self.assertTrue(np.all(weights >= 0.0))

        # Reject non-attention model cleanly
        with self.assertRaises(ValueError):
            resolve_stage7_models(requested_models=["RF (Handcrafted)"], config_source="default")
        with self.assertRaises(ValueError):
            resolve_stage7_models(requested_models=["Plain LSTM"], config_source="default")

        # Dynamic channel order resolution
        shuffled = ["roll3_vh_backscatter", "delta_ndvi", "vh_backscatter", "ndvi", "roll3_ndvi", "delta_vh_backscatter"]
        roles = resolve_channel_roles(shuffled)
        self.assertEqual(roles["ndvi"], 3)
        self.assertEqual(roles["vh"], 2)
        self.assertEqual(roles["delta_ndvi"], 1)

    def test_02_cross_fitting_and_leak_free_scaling(self):
        ds = _make_synthetic_dataset(n_per_class=15)
        y = ds["y"]
        strata = np.array([f"{c}_{l}" for c, l in zip(ds["countries"], y)])
        splits = list(repeated_stratified_kfold(y=y, strata=strata, n_splits=3, n_repeats=2, base_seed=42))

        seen_per_repeat = {0: [], 1: []}
        for rep, fold, tr, te in splits:
            # Strict disjoint train & test
            self.assertEqual(len(set(tr) & set(te)), 0)
            seen_per_repeat[rep].extend(te.tolist())
            # Rescale fit strictly on train
            X_tr_sc, _, scaler = rescale_features(ds["X"][tr], ds["X"][te])
            expected_mean = ds["X"][tr].reshape(-1, 6).mean(axis=0)
            self.assertTrue(np.allclose(scaler.mean_, expected_mean, atol=1e-5))
            self.assertTrue(np.allclose(X_tr_sc.reshape(-1, 6).mean(axis=0), 0.0, atol=1e-4))

        for rep in (0, 1):
            self.assertEqual(sorted(seen_per_repeat[rep]), list(range(len(y))))

    def test_03_occlusion_and_deletion_planted_month(self):
        rng = np.random.default_rng(11)
        planted_month = 5
        X = rng.normal(0.0, 0.2, size=(10, 12, 6)).astype("float32")
        X[:5, planted_month, 0] = 3.0
        X[5:, planted_month, 0] = -3.0

        # Tiny stub model relying strictly on month 5 channel 0
        def stub_predict(x_in: np.ndarray) -> np.ndarray:
            logits = 2.0 * x_in[:, planted_month, 0]
            return 1.0 / (1.0 + np.exp(-logits))

        p0 = stub_predict(X)
        occ_mean = compute_occlusion_importance(stub_predict, X, orig_probs=p0, baseline="mean")
        self.assertEqual(occ_mean.shape, (10, 12))
        for i in range(10):
            self.assertEqual(int(np.argmax(occ_mean[i])), planted_month)

        # Tiny Keras linear model depending strictly on month 5 channel 0 to verify IG ranks it #1
        inp = keras.Input(shape=(12, 6))
        flat = layers.Flatten()(inp)
        w = np.zeros((72, 1), dtype="float32")
        w[planted_month * 6 + 0, 0] = 2.0
        dense = layers.Dense(1, activation="sigmoid", use_bias=False)(flat)
        tiny_k = keras.Model(inp, dense)
        tiny_k.layers[-1].set_weights([w])

        ig_res = compute_integrated_gradients(tiny_k, X, ig_steps=30)
        ig_abs_m = np.abs(ig_res["attr_seq"]).sum(axis=-1)
        for i in range(10):
            self.assertEqual(int(np.argmax(ig_abs_m[i])), planted_month)

        # Deletion curves check
        planted_attn = np.full((10, 12), 0.01, dtype=float)
        planted_attn[:, planted_month] = 0.89

        dc1 = compute_deletion_curves(
            stub_predict, X, orig_probs=p0,
            rankings_scores={"attention": planted_attn, "occlusion": occ_mean},
            baseline="mean", n_random_orders=5, seed=99, include_reversed_attention=True,
        )
        dc2 = compute_deletion_curves(
            stub_predict, X, orig_probs=p0,
            rankings_scores={"attention": planted_attn, "occlusion": occ_mean},
            baseline="mean", n_random_orders=5, seed=99, include_reversed_attention=True,
        )
        # Random ranking determinism
        p_r1 = dc1[dc1["ranking"] == "random"]["p_class"].values
        p_r2 = dc2[dc2["ranking"] == "random"]["p_class"].values
        self.assertTrue(np.allclose(p_r1, p_r2))

        # k=0 equals original predicted class probability
        p0_cls = np.where(p0 >= 0.5, p0, 1.0 - p0)
        att_k0 = dc1[(dc1["ranking"] == "attention") & (dc1["k"] == 0)].sort_values("site_idx")["p_class"].values
        self.assertTrue(np.allclose(att_k0, p0_cls, atol=1e-5))

        auc_by_rank = dc1.groupby("ranking")["p_class"].mean()
        self.assertLess(auc_by_rank["attention"], auc_by_rank["random"])
        self.assertGreater(auc_by_rank["attention_reversed"], auc_by_rank["attention"])

    def test_04_integrated_gradients_completeness_and_zero_baseline(self):
        rng = np.random.default_rng(21)
        inp = keras.Input(shape=(12, 6))
        h = layers.LSTM(8, return_sequences=False)(inp)
        out = layers.Dense(1, activation="sigmoid")(h)
        model = keras.Model(inp, out)

        X_test = rng.normal(size=(6, 12, 6)).astype("float32")
        res = compute_integrated_gradients(model, X_test, ig_steps=50)
        self.assertLess(res["mean_rel_error"], 0.05)

        # IG at exact baseline (zeros) == 0
        X_zero = np.zeros((3, 12, 6), dtype="float32")
        res_z = compute_integrated_gradients(model, X_zero, ig_steps=20)
        self.assertTrue(np.allclose(res_z["attr_seq"], 0.0, atol=1e-7))

    def test_05_interp_baseline_matches_manual_linear_interp(self):
        rng = np.random.default_rng(5)
        seq = rng.normal(size=(12, 6)).astype("float32")
        # Remove interior months (2, 3) and edge months (0, 11)
        mask = np.zeros(12, dtype=bool)
        mask[[0, 2, 3, 11]] = True
        out = apply_baseline_replacement(seq, mask, baseline="interp")

        for c in range(6):
            s = seq[:, c].astype(float).copy()
            s[mask] = np.nan
            manual = pd.Series(s).interpolate(method="linear", limit_direction="both").to_numpy()
            self.assertTrue(np.allclose(out[:, c], manual, atol=1e-5))

        # Check keeping >= 1 month edge case (mask 11 months -> copies single kept month)
        mask11 = np.ones(12, dtype=bool)
        mask11[7] = False
        out11 = apply_baseline_replacement(seq, mask11, baseline="interp")
        for t_i in range(12):
            self.assertTrue(np.allclose(out11[t_i], seq[7], atol=1e-5))

    def test_06_permutation_importance_peaks_at_planted_month_and_channel(self):
        rng = np.random.default_rng(17)
        X = rng.normal(size=(60, 12, 6)).astype("float32")
        # Target depends ONLY on month index 2 (month 3, 1-indexed) and channel 0
        y = (X[:, 2, 0] > 0.0).astype(int)
        fnames = ["ndvi", "vh_backscatter", "delta_ndvi", "delta_vh_backscatter", "roll3_ndvi", "roll3_vh_backscatter"]

        def stub_fn(x_in: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-5.0 * x_in[:, 2, 0]))

        perm_df = compute_fold_permutation_importance(stub_fn, X, y, fnames, perm_repeats=5, seed=42)
        m_df = perm_df[perm_df["kind"] == "month"].set_index("name")["auc_drop"]
        c_df = perm_df[perm_df["kind"] == "channel"].set_index("name")["auc_drop"]

        self.assertEqual(m_df.idxmax(), "3")
        self.assertGreater(m_df["3"], 0.35)
        for m_str, val in m_df.items():
            if m_str != "3":
                self.assertAlmostEqual(val, 0.0, delta=0.05)

        self.assertEqual(c_df.idxmax(), "ndvi")
        self.assertGreater(c_df["ndvi"], 0.35)
        for c_str, val in c_df.items():
            if c_str != "ndvi":
                self.assertAlmostEqual(val, 0.0, delta=0.05)

    def test_07_concentration_metrics(self):
        uniform = np.full((2, 12), 1.0 / 12.0)
        one_hot = np.zeros((2, 12))
        one_hot[:, 4] = 1.0

        c_u = compute_attention_concentration_metrics(uniform)
        c_o = compute_attention_concentration_metrics(one_hot)

        self.assertTrue(np.allclose(c_u["normalized_entropy"], 1.0, atol=1e-5))
        self.assertTrue(np.allclose(c_u["effective_months"], 12.0, atol=1e-4))
        self.assertTrue(np.allclose(c_o["normalized_entropy"], 0.0, atol=1e-5))
        self.assertTrue(np.allclose(c_o["effective_months"], 1.0, atol=1e-4))

    def test_08_interpret_faithfulness_and_boundary(self):
        def _mk_pair(imp_interp=0.10, imp_mean=0.08, v_interp="helps", v_mean="helps", v_ig="inconclusive"):
            return pd.DataFrame([
                {"subset": "all_sites", "baseline": "interp", "comparison": "attention vs random", "verdict": v_interp, "improvement_B_minus_A": imp_interp},
                {"subset": "all_sites", "baseline": "mean", "comparison": "attention vs random", "verdict": v_mean, "improvement_B_minus_A": imp_mean},
                {"subset": "all_sites", "baseline": "interp", "comparison": "attention vs ig_abs", "verdict": v_ig, "improvement_B_minus_A": 0.0},
            ])

        def _mk_ra(sp_mean=0.5, sp_lo=0.35):
            return pd.DataFrame([
                {"subset": "all_sites", "pair": "attention vs occlusion", "spearman_mean": sp_mean, "spearman_ci_lower": sp_lo}
            ])

        def _mk_san(v="helps"):
            return pd.DataFrame([
                {"sanity_model": "random_init", "check_type": "deletion_vs_trained", "baseline": "interp", "verdict": v},
                {"sanity_model": "label_shuffled", "check_type": "deletion_vs_trained", "baseline": "interp", "verdict": v},
            ])

        del_sum = pd.DataFrame([
            {"subset": "all_sites", "baseline": "interp", "ranking": "occlusion", "deletion_auc_mean": 0.62},
            {"subset": "all_sites", "baseline": "interp", "ranking": "ig_abs", "deletion_auc_mean": 0.58},
        ])

        # Faithful case -> recommended attention
        r_f = interpret_faithfulness(_mk_pair(), _mk_ra(0.5, 0.35), del_sum, _mk_san("helps"))
        self.assertEqual(r_f["verdict"], "faithful")
        self.assertEqual(r_f["recommended_display_method"], "attention")

        # Exact boundary CI lower == 0.3 -> strictly NOT > 0.3 => partially faithful & rec ig_abs (0.58 < 0.62)
        r_b = interpret_faithfulness(_mk_pair(), _mk_ra(0.45, 0.30), del_sum, _mk_san("helps"))
        self.assertEqual(r_b["verdict"], "partially faithful")
        self.assertEqual(r_b["recommended_display_method"], "ig_abs")

        # Sanity failed => partially faithful
        r_sf = interpret_faithfulness(_mk_pair(), _mk_ra(0.5, 0.35), del_sum, _mk_san("inconclusive"))
        self.assertEqual(r_sf["verdict"], "partially faithful")

        # One baseline fails random => not faithful
        r_nf = interpret_faithfulness(_mk_pair(v_mean="inconclusive"), _mk_ra(0.5, 0.35), del_sum, _mk_san("helps"))
        self.assertEqual(r_nf["verdict"], "not faithful")

    def test_09_case_selection_attention_free_and_deterministic(self):
        ds = _make_synthetic_dataset(n_per_class=20)
        n = len(ds["y"])
        # Assign clear cropland amplitude contrast in unscaled channel 0
        for i in range(20, 40):
            amp = float(i - 19) * 0.1
            ds["X"][i, :6, 0] = amp
            ds["X"][i, 6:, 0] = 0.0

        obs_mask = np.ones((n, 12), dtype=bool)
        obs_mask[0, :4] = False   # mine_000 cloud heavy
        obs_mask[20, :4] = False  # neg_000 cloud heavy

        rng = np.random.default_rng(7)
        y_probs = np.where(ds["y"] == 1, 0.90, 0.10)
        # Plant one failure per class & one fooled cropland FP
        y_probs[1] = 0.15   # FN
        y_probs[39] = 0.88  # FP on top-amplitude cropland neg_019

        oof_df = pd.DataFrame({
            "model": "LSTM + Attention",
            "repeat": 0,
            "seed": 0,
            "location_id": ds["location_ids"],
            "y_true": ds["y"],
            "y_prob": y_probs + rng.uniform(-0.01, 0.01, size=n),
        })
        loc_df = pd.DataFrame({
            "location_id": ds["location_ids"],
            "country": ds["countries"],
            "land_cover_class": ds["land_cover_classes"],
            "maps_link": [f"https://maps.example/{lid}" for lid in ds["location_ids"]],
        })

        c1 = select_case_studies(oof_df, ds, obs_mask, loc_df, n_candidates=2, seed=42)
        c2 = select_case_studies(oof_df, ds, obs_mask, loc_df, n_candidates=2, seed=42)
        # Signature does not even take exp_df / attention weights; deterministic
        self.assertEqual(c1["location_id"].tolist(), c2["location_id"].tolist())
        # Verify harvest_drop_cropland candidates come strictly from top NDVI amplitude quintile of cropland negatives
        crop_negs = c1[c1["case_type"] == "harvest_drop_cropland"]
        self.assertGreater(len(crop_negs), 0)
        all_crop_amps = []
        for i in range(n):
            if ds["y"][i] == 0 and ds["land_cover_classes"][i] == "cropland":
                all_crop_amps.append(np.percentile(ds["X"][i, :, 0], 95) - np.percentile(ds["X"][i, :, 0], 5))
        q80 = np.percentile(all_crop_amps, 80)
        self.assertTrue((crop_negs["ndvi_amplitude_p95_p5"] >= q80 - 1e-6).all())

        # Verify no matching cropland class raises ValueError
        with self.assertRaises(ValueError):
            select_case_studies(oof_df, ds, obs_mask, loc_df, cropland_match="nonexistent_lc")

    def test_10_and_11_sanity_models_and_label_permutation_chance_auc(self):
        rng = np.random.default_rng(101)
        n = 80
        X = rng.normal(0.0, 0.4, size=(n, 12, 6)).astype("float32")
        y = np.array([1] * (n // 2) + [0] * (n // 2), dtype=int)
        # Strong localized signal for real training in month 4
        X[: n // 2, 4, 0] += 2.5
        X[n // 2 :, 4, 0] -= 2.5

        cfg = dict(DEFAULT_CONFIGS["LSTM + Attention"], units=16, attention_units=16, lr=5e-3)
        X_tr_sc, X_te_sc, _ = rescale_features(X, X)

        m_trained = train_attention_model("LSTM + Attention", cfg, X_tr_sc, y, seed=42, epochs_override=12)
        m_rand = train_attention_model("LSTM + Attention", cfg, X_tr_sc, y, seed=999, train_weights=False)
        _, att_tr = extract_attention_keras(m_trained, X_te_sc)
        _, att_rd = extract_attention_keras(m_rand, X_te_sc)
        self.assertFalse(np.allclose(att_tr, att_rd, atol=1e-3))

        # Label-shuffled training across 3 CV folds
        strata = y.copy()
        y_shuf = rng.permutation(y)
        oof_p = np.zeros(n)
        att_shuf_oof = np.zeros((n, 12))
        for _, fold_i, tr, te in repeated_stratified_kfold(y=y_shuf, strata=strata, n_splits=4, n_repeats=1, base_seed=77):
            xtr, xte, _ = rescale_features(X[tr], X[te])
            ms = train_attention_model("LSTM + Attention", cfg, xtr, y_shuf[tr], seed=77 + fold_i, epochs_override=8)
            p_s, a_s = extract_attention_keras(ms, xte)
            oof_p[te] = p_s
            att_shuf_oof[te] = a_s

        from sklearn.metrics import roc_auc_score
        shuf_auc = float(roc_auc_score(y_shuf, oof_p))
        self.assertGreaterEqual(shuf_auc, 0.35)
        self.assertLessEqual(shuf_auc, 0.65)

        boot = rng.choice(n, size=(50, n), replace=True)
        c_shuf = _cv_attention_discriminability(att_shuf_oof, y_shuf, boot, base_seed=77, n_splits=4, n_repeats=2)
        self.assertGreaterEqual(c_shuf["roc_auc_mean"], 0.35)
        self.assertLessEqual(c_shuf["roc_auc_mean"], 0.65)

    def test_12_from_files_exclude_ids_and_resume(self):
        tmp_dir = tempfile.mkdtemp(prefix="stage7_test_")
        try:
            ds = _make_synthetic_dataset(n_per_class=12)
            # Exclude 4 IDs cleanly
            excl_ids = {"mine_000", "neg_000"}
            keep = np.array([lid not in excl_ids for lid in ds["location_ids"]], dtype=bool)
            ds_sub = {
                **{k: v[keep] if isinstance(v, np.ndarray) else v for k, v in ds.items()}
            }
            obs_sub = np.ones((len(ds_sub["y"]), 12), dtype=bool)
            specs, _, _ = resolve_stage7_models(["LSTM + Attention"], config_source="default")

            dir_full = os.path.join(tmp_dir, "full")
            dir_res = os.path.join(tmp_dir, "resumed")

            # Uninterrupted mini run
            explain_cross_fitted(
                ds_sub, specs, dir_full, n_repeats=1, n_splits=2, n_seeds=1,
                base_seed=42, ig_steps=5, perm_repeats=2, n_random_orders=2,
                skip_sanity=True, quick=True, epochs_override=1,
                _precomputed_obs_mask=obs_sub,
            )
            res1 = run_analyses_from_files(dir_full, ds_sub, n_bootstraps=50, base_seed=42)
            # Rebuild from files -> identical tables
            res2 = run_analyses_from_files(dir_full, ds_sub, n_bootstraps=50, base_seed=42)
            pd.testing.assert_frame_equal(res1["f1_summary"], res2["f1_summary"])
            pd.testing.assert_frame_equal(res1["f2"], res2["f2"])

            # Verify excluded IDs never appear
            oof_df = pd.read_csv(os.path.join(dir_full, "oof_predictions.csv.gz"), compression="gzip")
            self.assertEqual(len(set(oof_df["location_id"]) & excl_ids), 0)

            # Simulate interrupted run (keep only fold 0 rows), then resume
            explain_cross_fitted(
                ds_sub, specs, dir_res, n_repeats=1, n_splits=2, n_seeds=1,
                base_seed=42, ig_steps=5, perm_repeats=2, n_random_orders=2,
                skip_sanity=True, quick=True, epochs_override=1,
                _precomputed_obs_mask=obs_sub,
            )
            # Simulate crash after fold 0 completed (drop fold 1 from oof_predictions)
            oof_res_p = os.path.join(dir_res, "oof_predictions.csv.gz")
            d_oof = pd.read_csv(oof_res_p, compression="gzip")
            d_oof[d_oof["fold"] == 0].to_csv(oof_res_p, index=False, compression="gzip")
            explain_cross_fitted(
                ds_sub, specs, dir_res, n_repeats=1, n_splits=2, n_seeds=1,
                base_seed=42, ig_steps=5, perm_repeats=2, n_random_orders=2,
                skip_sanity=True, quick=True, epochs_override=1,
                _precomputed_obs_mask=obs_sub,
            )
            oof_resumed = pd.read_csv(oof_res_p, compression="gzip")
            del_full = pd.read_csv(os.path.join(dir_full, "deletion_curves.csv.gz"), compression="gzip")
            del_resumed = pd.read_csv(os.path.join(dir_res, "deletion_curves.csv.gz"), compression="gzip")
            self.assertEqual(sorted(oof_resumed["location_id"]), sorted(oof_df["location_id"]))
            self.assertEqual(len(del_resumed), len(del_full))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

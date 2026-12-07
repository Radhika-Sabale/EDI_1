# Stage 1–7 Smoke Test Report (839-Site Audited Dataset, 671 Eligible)

- **Test command pattern:** `--quick --exclude_ids_file Data/audit/frozen_test_ids.txt --run_name smoke_839_stageX` (`all --quick` for `09`, `11`, `12`)
- **Eligible sites after excluding `168` frozen test IDs:** **671** (`320` mining / `351` non-mining)
- **Code / data changes made:** None (strictly read-only verification on existing code and `Data/`).

---

## 1. Runner Execution Summary

| Runner | Status | Runtime | Printed `n` | Class Balance | Provisional `< 1000` Note | Output Folder | Earlier Stage Results Read |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Model/06_run_protocol.py` | Success (`0`) | `778.9s` (`13.0m`) | `671` | `320` mining / `351` non-mining (`47.7% / 52.3%`) | **None printed** | `Model/results/stage1/smoke_839_stage1` | None (unless `--from_oof`) |
| `Model/07_run_ablation.py` | Success (`0`) | `584.8s` (`9.7m`) | `671` | `320` mining / `351` non-mining (`47.7% / 52.3%`) | Printed at start & end | `Model/results/stage2/smoke_839_stage2` | None (optional `--reuse_stage1_oof` / `--from_oof`) |
| `Model/08_run_cloud_stress.py` | Success (`0`) | `228.3s` (`3.8m`) | `671` (OOF) / `839` (recon & missingness) | `320` mining / `351` non-mining (OOF) | Printed at end | `Model/results/stage3/smoke_839_stage3` | None (unless `--from_oof`) |
| `Model/09_run_model_selection.py all` | Success (`0`) | `2375.0s` (`39.6m`) | `671` | `320` mining / `351` non-mining | Printed + in `decision.json` | `Model/results/stage4/smoke_839_stage4` | None (Phase 2/3/4 chain from Phase 1 in same run dir) |
| `Model/10_run_learning_curve.py` | Success (`0`) | `277.7s` (`4.6m`) | `671` | `320` mining / `351` non-mining | Printed at end | `Model/results/stage5/smoke_839_stage5` | Auto-picked latest Stage 4 (`smoke_839_stage4/best_configs.json`) |
| `Model/11_run_generalization.py all` | Success (`0`) | `259.5s` (`4.3m`) | `671` | `320` mining / `351` non-mining | Printed at end | `Model/results/stage6/smoke_839_stage6` | Auto-picked latest Stage 4 (`smoke_839_stage4/decision.json` & `best_configs.json`); `--cv_oof` was `None` |
| `Model/12_run_interpretability.py all` | Success (`0`) | `509.8s` (`8.5m`) | `671` | `320` mining / `351` non-mining | Printed at end | `Model/results/stage7/smoke_839_stage7` | Auto-picked latest Stage 4 (`smoke_839_stage4/decision.json`, `best_configs.json`, `leaderboard.csv`) |

---

## 2. Frozen Test IDs Check (`Data/audit/frozen_test_ids.txt`, `168` IDs)

- **Stages 1, 2, 4, 5, 6, 7 (`06`, `07`, `09`, `10`, `11`, `12`):** **0** frozen test IDs appeared in any `.csv`, `.csv.gz`, `.json`, `.txt`, `.html`, or case-study filename; every OOF/table covers strictly the `671` eligible IDs.
- **Stage 3 (`08_run_cloud_stress.py`):**
  - `oof_predictions.csv.gz` and `real_gap_buckets.csv` have **0** frozen test IDs (`671` unique IDs).
  - **HOWEVER**, `reconstruction_report.csv` contains all **839** IDs (including all **168 frozen test IDs**), and `missingness_label_check.csv` computes missingness-label correlation on **`n_samples = 839`** (including the frozen test split), because `reconstruct_raw_gaps()` was called on unfiltered `Data/features_sequences.npz` without aligning/filtering to `dataset["location_ids"]`.

---

## 3. Earlier Results Picked Up & `Model/12` `config_source` Trace

- **Hardcoded vs auto-discovered paths:** `06`–`09` read only `Data/features_sequences.npz` and `Data/input_locations.csv` (plus `Data/timeseries_data.csv` & `Data/cleaning_report.csv` in `08`). Stages `10`, `11`, and `12` use `find_latest_best_configs()` / `find_latest_stage4_file()`, which scans `Model/results/stage4/` via `sorted(os.listdir(s4_root), reverse=True)` rather than hardcoding a folder name.
- **267-site & `smoke_839_` shadowing risks in `Model/results/stage4/`:**
  1. If Stages `10`, `11`, or `12` are run **before** Stage 4 (`09`) has been run on the new data (with no `smoke_839_stage4` folder present), they silently pick up `Model/results/stage4/20261201_191344/` (an **old 267-site** Stage 4 folder!).
  2. Conversely, now that `Model/results/stage4/smoke_839_stage4/` exists inside `Model/results/stage4/`, `'smoke_839_stage4'` sorts alphabetically **above** `'2026...'` (`ord('s') > ord('2')`). Therefore, **any future real timestamped Stage 4 run (e.g. `20261207_200000`) would be ignored in favor of `smoke_839_stage4`** unless `--best_configs` / `--decision_json` are passed explicitly or `smoke_*` folders are excluded/sorted by timestamp.
- **`Model/12_run_interpretability.py` `config_source` behavior:**
  - CLI `--config_source` defaults to `"tuned"`.
  - Because `09` (`smoke_839_stage4`) already existed, Stage 7 auto-picked `smoke_839_stage4/decision.json` (which selected `"Hybrid LSTM"`), found `"Hybrid LSTM"` inside `smoke_839_stage4/best_configs.json`, and ran with `config_source = "tuned"` (`config_hash = 6c112cd81587`, hyperparameters `{attention_units: 32, batch_size: 32, dropout: 0.3, feature_units: 64, l2: 1.091e-05, lr: 0.001319, n_lstm_layers: 2, units: 64}`).
  - If `best_configs.json` is missing OR a requested model (e.g., `"LSTM + Attention"`) is absent from `best_configs.json`, `eval_interpret.resolve_stage7_models()` sets per-model `config_source = "default_fallback"` and falls back to `eval_models.DEFAULT_CONFIGS[family]`.

---

## 4. Feature Scaling Audit (`eval_*.py`)

- **`Data/features_sequences.npz` is unscaled** (`ndvi` mean=`0.326`, std=`0.261`; `vh_backscatter` mean=`-18.709`, std=`4.986`).
- **None** of `06`–`12` read `Data/train_test_split.npz` or its pre-scaled arrays (only legacy `Model/01`–`05` use `train_test_split.npz`).
- Inside every fold of `06`–`12`, `StandardScaler` is fitted **globally across all training countries in that fold** (not per-country) strictly on `tr_idx` (or nested `sub_idx` in Stage 5), using `eval_protocol.rescale_features()` for sequences and `StandardScaler().fit(hc_tr_raw)` for handcrafted features.
- **Outer test fold (`te_idx`) and the `168` frozen test IDs are never included** in any scaler fit.
- **Minor inner-validation nuance:** For Keras neural models, `rescale_features(X[tr_idx], X[te_idx])` scales all of `tr_idx` *before* Keras carves out `validation_split=0.15` for `EarlyStopping`. Thus, the internal 15% early-stopping slice contributes to that fold's training scaler statistics (standard for `validation_split` wrappers, zero leakage from CV test folds `te_idx` or frozen test IDs).

---

## 5. `< 1000` Provisional Threshold

- Purely a **printed/logged caveat string** (`"These results are provisional if n_locations < 1000."` in `07`–`12`, and stored inside `decision.json["caveats"]` in `09`/`eval_models.py`). It does **not** alter splits, training, early stopping, or statistical tests.
- Exception: `06_run_protocol.py` (Stage 1) omits the `< 1000` check and does not print any provisional notice.

---

## 6. Cross-Validation Split Construction & Spatial Independence

- **Stages 1, 2, 3, 4, 5, 7 (`06`, `07`, `08`, `09`, `10`, `12`):** Built via `eval_protocol.repeated_stratified_kfold(y, strata=country_label)`, stratifying by **both `country` and `label`** (with automatic fallback to label-only if a stratum has `< n_splits` members). None use spatial `GroupKFold`.
- **Stage 6 (`11`):** Built via `eval_protocol.leave_one_country_out(countries)`, grouping strictly by **`country`** (all 5 countries passed `min_country_n=20, min_per_class=5`: `Indonesia` `n=43: 17/26`).
- **Spatial independence:** Because Stage A2 removed all pairs within `2.0 km` (`min pairwise distance = 2.1486 km` across all `839` kept sites), all CV folds across the `671` eligible sites are already mutually separated by `> 2.0 km`.

---

## 7. Problems Found (Ranked by Severity) & Recommended Fixes

1. **[CRITICAL / HIGH] Stage 3 (`08_run_cloud_stress.py` + `eval_cloud.py`) positional index mismatch under `--exclude_ids_file` + frozen test inclusion in `reconstruction_report.csv` & `missingness_label_check.csv`**
   - *Details:* `reconstruct_raw_gaps()` returns `(raw_ndvi, observed_mask, recon_df)` of length `839` aligned to full `features_sequences.npz`, while `load_dataset(exclude_ids_file=...)` filters `X`, `y`, `location_ids` down to `671` rows. In `eval_cloud.py` (`mask_ndvi()` line 323 and `generate_training_augmentation()` line 391), `raw_ndvi[i]` / `observed_mask[orig_i]` are indexed by `0..670` instead of mapping by `location_id`—pairing the **wrong location's cloud mask & raw NDVI** with `original_X[i]`. Additionally, `reconstruction_report.csv` writes all `839` IDs (including `168` frozen IDs), and `missingness_label_check.csv` runs on `n_samples=839`.
   - *Recommended fix:* Slice and align `(raw_ndvi, observed_mask, recon_df)` to `dataset["location_ids"]` immediately after `reconstruct_raw_gaps()` in `08_run_cloud_stress.py` (just like `eval_interpret.align_reconstruction_to_dataset()` in Stage 7), so all downstream masking, augmentation, `missingness_label_check`, and `reconstruction_report.csv` cover strictly the `671` eligible sites with exact ID alignment.

2. **[HIGH] Stage 4 folder auto-discovery (`sorted(os.listdir, reverse=True)`) causes `smoke_839_stage4` to shadow future timestamped runs and risks picking 267-site runs**
   - *Details:* In `eval_curve.py`, `eval_generalization.py`, and `eval_interpret.py`, `find_latest_stage4_file()` / `find_latest_best_configs()` sorts subfolder names reverse-alphabetically. Because `'smoke_839_stage4'` > `'2026...'` in ASCII, future real runs in `Model/results/stage4/20261207_...` will be ignored unless `--best_configs`/`--decision_json` are specified explicitly. Conversely, before a new Stage 4 run existed, it would silently pick `20261201_191344` (`267` sites).
   - *Recommended fix:* Filter out non-real folders (e.g., prefixes `smoke_` / `_`) and sort Stage 4 folders by timestamp / `run_config.json` `created_at` (or file mtime) instead of raw ASCII directory name—or archive/move `smoke_839_stage4` outside `Model/results/stage4/` before real runs. Also pass `--best_configs` / `--decision_json` explicitly in real runs.

3. **[MEDIUM] `06_run_protocol.py` (Stage 1) omits the `< 1000` provisional note and does not reduce `n_bootstraps` under `--quick`**
   - *Details:* Stage 1 finished all 27 fits in `269.8s`, then spent `~509s` running all `2,000` bootstrap iterations despite `--quick`, and printed no provisional notice for `n_locations = 671 < 1000`.
   - *Recommended fix:* Cap `n_bootstraps` (e.g., `200`) when `--quick` is enabled and print `"These results are provisional if n_locations < 1000."` consistently with Stages 2–7.

4. **[LOW] Stage 6 (`11_run_generalization.py`) writes an empty 0-byte `loco_vs_random.csv` when `--cv_oof` is omitted**
   - *Details:* `eval_generalization.py` writes an empty DataFrame (`0` bytes, no headers), causing `pd.errors.EmptyDataError` if any script reads `loco_vs_random.csv` without catching empty files.
   - *Recommended fix:* Either omit writing `loco_vs_random.csv` when `cv_df is None` or write expected headers; pass `--cv_oof` from Stage 4 Phase 2 when running full Stage 6.

5. **[LOW / INFO] `09_run_model_selection.py` joblib/loky WMIC `UserWarning` on Windows**
   - *Details:* Sklearn/loky prints `UserWarning: Could not find the number of physical cores ... [WinError 2]` to stderr during Stage 4 (harmless fallback to logical cores).
   - *Recommended fix:* Ignore or filter `UserWarning` for `loky` physical core probing.

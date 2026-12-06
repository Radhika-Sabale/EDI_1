# Illegal Mining Detection — Teammate Project Guide

Welcome! This guide explains how the **Cloud-Resilient Illegal Mining Detection** repository works, from pulling satellite imagery in Google Earth Engine (GEE) all the way through our 6-stage scientific evaluation pipeline.

---

## 1. What Are We Building and Why?

Detecting illegal or unauthorized mining from a **single satellite photo** fails often because:
1. **Clouds hide optical imagery** (especially during monsoon/rainy seasons in countries like India and Indonesia).
2. **Seasonal changes look like cleared land** (harvested crops, droughts, or wildfires also drop vegetation greenness).

To solve both problems, our project tracks **12 monthly satellite steps (Jan–Dec 2024)** per location using **two complementary sensors**:
* **Sentinel-2 Optical (`ndvi`)**: Measures vegetation health. Mining clears vegetation sharply and keeps NDVI low persistently rather than bouncing back seasonally.
* **Sentinel-1 SAR Radar (`vh_backscatter`)**: Radar penetrates clouds, rain, and darkness, capturing changes in surface roughness and bare-earth pit geometry year-round.

From those 2 raw channels, we compute 4 derived temporal channels (`delta_ndvi`, `delta_vh_backscatter`, `roll3_ndvi`, `roll3_vh_backscatter`), giving each site a **`(12 months, 6 features)`** time series for binary classification (`1 = mining`, `0 = non-mining`).

---

## 2. Current Dataset Snapshot

Right now, the repository contains:
* **Location & raw time-series CSVs (recently expanded to 600 sites):**
  * `Data/mining_sites.csv`: **300** positive coordinates (`India: 96, Brazil: 75, Australia: 54, South Africa: 43, Indonesia: 32`)
  * `Data/negative_sites.csv`: **300** negative coordinates across the same country mix and 6 WorldCover classes (`cropland`, `tree_cover`, `grassland`, `shrubland`, `built_up`, `bare_sparse_vegetation`)
  * `Data/input_locations.csv`: **600** combined locations (`192` India, `150` Brazil, `108` Australia, `86` South Africa, `64` Indonesia)
  * `Data/timeseries_data.csv`: **7,200** monthly rows (`600 × 12` months)
* **Preprocessed sequence tensors (still from the original 267-site batch):**
  * `Data/features_sequences.npz`: currently `(267, 12, 6)` unscaled sequences.

> **Important Note Before Running Models on the 600+ Sites:**  
> Whenever new rows are added to `Data/timeseries_data.csv`, you must re-run `Data/05_clean_and_reshape.py` and `Data/07_compute_derived_features.py` (from inside `Data/`) so `cleaned_sequences.npz` and `features_sequences.npz` rebuild with all new sites!

---

## 3. Repository Structure

```text
Illegal Mining Detection/
├── Data/                         # GEE data collection, cleaning, derived features
│   ├── 01_get_mining_sites.py    # Samples mining centroids from Maus et al. global polygons
│   ├── 02_get_negative_sites.py  # Samples ESA WorldCover negatives (>= 2 km from mines)
│   ├── 03_combine_locations.py   # Merges mining + negative CSVs into input_locations.csv
│   ├── 04_gee_extract_timeseries.py # Batch-extracts 12-month NDVI & VH backscatter via GEE
│   ├── 05_clean_and_reshape.py   # Interpolates gaps (NDVI <=4, VH <=2) -> cleaned_sequences.npz
│   ├── 06_replace_zero_coverage_sites.py # Swaps out zero-SAR locations
│   ├── 07_compute_derived_features.py    # Adds deltas & 3-mo rolling means -> features_sequences.npz
│   └── 08..11_*.py               # Original split, shared metrics, and initial baselines
│
└── Model/                        # Architectures & Stages 1–6 Scientific Evaluation Suite
    ├── 01_attention_fusion.py    # Initial LSTM + Temporal Attention prototype
    ├── 02_multiseed_evaluation.py# Initial 10-split benchmark (LR, RF, LSTM, Attention)
    ├── 03_handcrafted_features_baselines.py # Extracts 22 domain summary features
    ├── 04_tune_attention_model.py# Early small LSTM/Transformer tuning grid
    ├── 05_seed_ensemble.py       # 5-seed Transformer ensemble baseline
    │
    ├── eval_protocol.py          # [Stage 1] Leak-free CV, scalers, bootstrap CIs, OOF writer
    ├── eval_ablation.py          # [Stage 2] Sensor/feature ablation + statistical verdict rule
    ├── eval_cloud.py             # [Stage 3] Cloud-masking simulation & resilience curves
    ├── eval_models.py            # [Stage 4] Hybrids, search spaces, ensembles, decide() rule
    ├── eval_curve.py             # [Stage 5] Nested learning curves & gap slopes
    ├── eval_generalization.py    # [Stage 6] LOCO CV, error profiles, blind human audit
    │
    ├── 06_run_protocol.py .. 11_run_generalization.py  # CLI runners for Stages 1–6
    ├── test_eval_*.py            # Verification test suites for every stage
    └── results/                  # Outputs grouped by stage1/ .. stage6/
```

---

## 4. How the Data Pipeline Works (`Data/`)

1. **Collect Sites (`01` & `02`):** Mining points come from the Maus et al. global mining polygons dataset in GEE. Non-mining points come from ESA WorldCover (`v200`) across 6 land covers in the same countries, rejecting anything within **2 km** of a known mine.
2. **Merge (`03`):** Creates `input_locations.csv` with unique `location_id`, coordinates, `label`, `country`, Google Maps link, and `land_cover_class` (negatives only).
3. **Pull Satellite Time Series (`04`):** Queries Sentinel-2 SR (`NDVI`) and Sentinel-1 GRD (`VH` with `VV` fallback) in batches of 20 locations across the 12 months of 2024 using a 30 m buffer.
4. **Clean & Interpolate (`05`):** Uses linear interpolation (`limit_direction="both"`) for small gaps. Drops sites missing more than **4** months of NDVI or **2** months of VH, logging every decision in `Data/cleaning_report.csv`.
5. **Derived Features (`07`):** Computes month-to-month deltas (`delta_*`, month 0 = `0`) and trailing 3-month rolling means (`roll3_*`, expanding at months 0–1) → saves unscaled `(N, 12, 6)` sequences to `Data/features_sequences.npz`.

---

## 5. The 6-Stage Research & Evaluation Pipeline (`Model/`)

Each stage answers a specific research question with **zero data leakage** (scalers, handcrafted normalization, and early-stopping validation slices are strictly fit on training folds only), paired bootstrap confidence intervals, and automated tests.

| Stage | Runner | Question Answered | What It Does |
| :--- | :--- | :--- | :--- |
| **Stage 1: Protocol** | `06_run_protocol.py` | *What is the true leak-free baseline performance?* | Runs 5×5 repeated stratified CV (`country + label`), fits scalers inside folds, saves OOF predictions, and computes location-level bootstrap 95% CIs. |
| **Stage 2: Fusion Ablation** | `07_run_ablation.py` | *Does combining NDVI + VH and derived features actually help?* | Tests a 2×3 grid (`NDVI`, `VH`, `Fused` × `Raw`, `Raw+Derived`) dynamically by feature name and checks whether gains exclude zero via paired bootstrap (`helps` / `hurts` / `inconclusive`). |
| **Stage 3: Cloud Stress** | `08_run_cloud_stress.py` | *Does sensor fusion stay accurate when clouds erase optical NDVI?* | Removes $k \in \{0,1,2,3,4,5,6,8\}$ NDVI months (random & contiguous monsoon-block patterns), re-interpolates + recomputes features realistically, evaluates clean vs cloud-augmented training (`fused_aug`), and checks natural missingness correlation. |
| **Stage 4: Model Selection** | `09_run_model_selection.py` | *Do deep/hybrid attention models beat handcrafted RF/LR/GBM?* | **Phase 1** random search (seed 101) screens `Plain LSTM`, `LSTM + Attention`, `Transformer + Attention`, `Hybrid LSTM`, `Hybrid Transformer`, `RF`, `LR`, `GBM`. **Phase 2** confirms top-K on fresh splits (seed 202). Builds averaging/rank/logit-stacking ensembles and runs a fixed decision rule (`decide()`). |
| **Stage 5: Learning Curves** | `10_run_learning_curve.py` | *Does the gap between deep models and RF shrink as training data grows?* | Trains on strictly nested subsets (`25%, 50%, 75%, 100%`) evaluated on the **same fixed test fold**, measures AUC gain per doubling ($\log_2$ slope), and classifies the trend via `interpret_gap()`. |
| **Stage 6: Generalization & Audit** | `11_run_generalization.py` | *Do models transfer to an unseen country, and are errors actually noisy labels?* | **Part A:** Leave-One-Country-Out (LOCO) CV, calibration shift plots, Country × Land-Cover FP matrices, Cliff's delta error profiles, and top hard sites.<br>**Part B:** Generates a **blind** human review sheet (`review_sheet_blind.csv` + HTML links to Maps/Earth/EO Browser) combining hard + random control sites, then ingests reviewer verdicts (Cohen's $\kappa$, Wilson noise-rate CI, without modifying labels). |

> **Why Hybrid Models Exist:**  
> `Hybrid LSTM` and `Hybrid Transformer` feed **both** the scaled 12-month sequence (through Temporal Attention) **and** the 22 handcrafted summary features (computed from unscaled data, then standardized per fold) into a late-fusion classifier—keeping per-month attention weights (`get_attention()`) for interpretability.

---

## 6. Quick Commands Reference

Run commands from the project root (`Illegal Mining Detection/`):

### Environment Setup (Windows)
```bash
python -m venv venv
venv\Scripts\activate
pip install numpy pandas scikit-learn tensorflow scipy matplotlib earthengine-api
```

### Rebuild Features After Adding New Sites
```bash
cd Data
python 05_clean_and_reshape.py
python 07_compute_derived_features.py
cd ..
```

### Run Verification Tests (No Retraining Wait)
```bash
python Model/test_eval_protocol.py
python Model/test_eval_ablation.py
python Model/test_eval_cloud.py
python Model/test_eval_models.py
python Model/test_eval_curve.py
python Model/test_eval_generalization.py
```

### Fast Dry Runs (`--quick`) vs Full Runs
```bash
# Stage 1
python Model/06_run_protocol.py --quick
python Model/06_run_protocol.py --n_repeats 5 --n_splits 5

# Stage 2
python Model/07_run_ablation.py --quick --models "LR (Handcrafted)"
python Model/07_run_ablation.py --n_repeats 5 --n_splits 5

# Stage 3
python Model/08_run_cloud_stress.py --quick --models "RF (Handcrafted)"
python Model/08_run_cloud_stress.py --n_repeats 5 --n_splits 5

# Stage 4 (resumable phases)
python Model/09_run_model_selection.py all --quick --families "Hybrid LSTM,RF (Handcrafted)"
# Real run: search -> confirm -> ensemble -> decide

# Stage 5
python Model/10_run_learning_curve.py --quick --models "RF (Handcrafted)"
python Model/10_run_learning_curve.py --n_repeats 3 --n_splits 5 --n_subsample_draws 3

# Stage 6
python Model/11_run_generalization.py all --quick --models "RF (Handcrafted)" --cv_oof Model/results/stage1/benchmark_check/oof_predictions.csv
```

> **Note on Dataset Scale:** All stages print `"These results are provisional if n_locations < 1000."` until the dataset reaches 1,000+ clean locations. Also remember to hold out a frozen evaluation list with `--exclude_ids_file` if you reserve a final blind test set!

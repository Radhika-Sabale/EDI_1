# Stage A2 Data Fix & Re-Audit Report

- Reproducible script: `Data/audit/stage_a2_fix.py`

## Step 1: Pre-Audit Backup (`Data/pre_audit_856/`)

- Manifest path: `Data/pre_audit_856/manifest.txt` (`10` files backed up & SHA256-verified):

| file | sha256 | bytes |
| --- | --- | --- |
| cleaned_sequences.npz | 170f05b1091bffb08a96b4f47e941f3c8fbdf94640ac1daa6a7fd5f3b2b45b16 | 199698 |
| cleaning_report.csv | dba7e2e5c7def7a178f9dc49b786fef9049a392b3a7de1fd74e4ddc7e7e8fa2b | 37683 |
| features_sequences.npz | cd4d2d6348cf9b821f1a36a563660060c307c0925255edceabccf50f975027df | 528780 |
| input_locations.csv | 2559a679ad1d0ae2e8a820e001f0ca2c1386cddb43ebaf538cebb77befdb8875 | 122744 |
| mining_sites.csv | 7fe5308650af6d1601af22ba901f0249f111de803b228ac0ca51c26ccf6b0cf4 | 32978 |
| negative_sites.csv | 2d0e91887cdb303880a105ae50985fdaec98353652b81a494985a6c375e1d386 | 35986 |
| replacement_sites.csv | f0bc012f4e3a5217ab5f4790f09c56892a77196d65280f262761c309e2f860e9 | 5518 |
| scaler_params.npz | 82f307211ce92b721034d815576743edea278e93009cb40b86f5bf704bb55ff6 | 1338 |
| timeseries_data.csv | 5e1462826726149815d4880a64cfdfc48b62474366948c699fb1fed1aaa319b1 | 661924 |
| train_test_split.npz | 4b82b8685f519f590febca622daf7c063ffcfc618ea589ea785f81f41fd02f21 | 529534 |

## Step 2: Drop-Reason Analysis (Read-Only on `cleaning_report.csv`)

- **Dropping rule in `Data/05_clean_and_reshape.py`:** A site is `DROPPED` if out of the 12 months in 2024 it is missing **more than 4 months of NDVI (`missing_ndvi > 4`) OR more than 2 months of VH backscatter (`missing_vh > 2`)**. Sites within both limits (`missing_ndvi <= 4` and `missing_vh <= 2`) are kept (`COMPLETE` if `0` missing in both; `INTERPOLATED` linearly across time with `limit_direction='both'` otherwise).
- **VH completeness among the 144 dropped sites:**
  - Complete VH (`missing_vh == 0`): **57** sites (all dropped solely due to `missing_ndvi > 4` — predominantly Indonesia & Brazil cloud cover)
  - Near-complete VH (`1 <= missing_vh <= 2`): **4** sites (also dropped solely due to `missing_ndvi > 4`)
  - Total dropped with acceptable VH (`missing_vh <= 2`): **61** / 144
  - Dropped for missing VH (`missing_vh > 2`): **83** / 144

### 2.1 Dropped Sites Missingness by Country & Label

| country | label | n_dropped | ndvi_miss_mean | ndvi_miss_min | ndvi_miss_max | vh_miss_mean | vh_miss_min | vh_miss_max | vh_complete_0 | vh_near_complete_le2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Australia | 0 | 14 | 0.0000 | 0 | 0 | 11.6429 | 9 | 12 | 0 | 0 |
| Australia | 1 | 31 | 0.0000 | 0 | 0 | 11.6774 | 10 | 12 | 0 | 0 |
| Brazil | 0 | 20 | 0.7500 | 0 | 5 | 10.0500 | 0 | 12 | 1 | 1 |
| Brazil | 1 | 23 | 2.3043 | 0 | 7 | 8.1739 | 0 | 12 | 7 | 7 |
| Indonesia | 0 | 23 | 5.6087 | 2 | 10 | 0.7391 | 0 | 7 | 18 | 21 |
| Indonesia | 1 | 32 | 5.8438 | 5 | 9 | 0.0312 | 0 | 1 | 31 | 32 |
| South Africa | 1 | 1 | 0.0000 | 0 | 0 | 11.0000 | 11 | 11 | 0 | 0 |

### 2.2 Kept Counts per Country x Label (Pre-Filter 856 vs Post-Filter Final — LOCO Feasibility)

Pre-Step-3 (856 sites):

| country | non_mining_0 | mining_1 | All |
| --- | --- | --- | --- |
| Australia | 76 | 59 | 135 |
| Brazil | 103 | 102 | 205 |
| India | 156 | 162 | 318 |
| Indonesia | 33 | 22 | 55 |
| South Africa | 73 | 70 | 143 |
| All | 441 | 415 | 856 |

Post-Step-3 (839 sites):

| country | non_mining_0 | mining_1 | All |
| --- | --- | --- | --- |
| Australia | 75 | 59 | 134 |
| Brazil | 102 | 98 | 200 |
| India | 156 | 153 | 309 |
| Indonesia | 32 | 21 | 53 |
| South Africa | 73 | 70 | 143 |
| All | 438 | 401 | 839 |

## Step 3: Removal List (`Data/audit/removed_sites.csv`)

- Total sites removed from the 856 kept set: **17** -> Remaining kept sites: **839**
- Post-removal minimum pairwise distance across kept sites: **2.1486 km** (`0` pairs <= 2.0 km)
- Post-removal minimum distance from any kept negative to ALL 502 raw mining sites: **4.0922 km** (`0` violations <= 2.0 km)

| location_id | reason | kept_partner | distance_km |
| --- | --- | --- | --- |
| neg_401 | cross_class_within_2km_of_raw_mine | mine_395 | 1.4593 |
| mine_154 | same_class_within_2km_cluster | mine_010 | 1.5217 |
| mine_020 | same_class_within_2km_cluster | mine_012 | 3.7209 |
| mine_028 | same_class_within_2km_cluster | mine_012 | 1.7645 |
| mine_165 | same_class_within_2km_cluster | mine_012 | 2.5668 |
| mine_174 | same_class_within_2km_cluster | mine_014 | 0.6893 |
| mine_037 | same_class_within_2km_cluster | mine_023 | 0.9984 |
| mine_032 | same_class_within_2km_cluster | mine_030 | 1.1009 |
| mine_163 | same_class_within_2km_cluster | mine_030 | 2.2350 |
| mine_006 | same_class_within_2km_cluster | mine_031 | 1.4079 |
| mine_054 | same_class_within_2km_cluster | mine_049 | 1.3234 |
| mine_076 | same_class_within_2km_cluster | mine_059 | 1.7137 |
| mine_140 | same_class_within_2km_cluster | mine_132 | 1.0970 |
| mine_226 | same_class_within_2km_cluster | mine_212 | 1.7809 |
| mine_077 | same_class_within_2km_cluster | mine_224 | 1.6903 |
| neg_483 | same_class_within_2km_cluster | neg_132 | 1.4161 |
| neg_438 | same_class_within_2km_cluster | neg_435 | 1.5812 |

## Step 4 & 5: Filtered Data, Synced CSVs & Split Regeneration

- Path-usage check: `Model/` runners (`01`–`12` + `eval_*.py`) hardcode `Data/features_sequences.npz` and `Data/train_test_split.npz`, so filtered `cleaned_sequences.npz` and `features_sequences.npz` were written in place with originals preserved in `Data/pre_audit_856/`.
- `Data/mining_sites.csv`: **502** rows | `Data/negative_sites.csv`: **498** rows (synced from `input_locations.csv`, exact column names/order preserved).
- Country lookup check on `cleaned_sequences.npz` via synced CSVs: **0** `UNKNOWN` rows.
- Regenerated `Data/train_test_split.npz` and `Data/scaler_params.npz` by running untouched `Data/08_train_test_split.py` (`test_size=0.2, random_state=42, stratify=country_label`, single global `StandardScaler` fit on train partition only):
  - Train: **671** (`320` mining / `351` non-mining) | Test: **168** (`81` mining / `87` non-mining)
  - Train/test disjoint & union == filtered `839` kept IDs: **True**

| country | train_total | train_mining | train_nonmining | test_total | test_mining | test_nonmining | test_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Australia | 107 | 47 | 60 | 27 | 12 | 15 | 0.2015 |
| Brazil | 160 | 78 | 82 | 40 | 20 | 20 | 0.2000 |
| India | 247 | 122 | 125 | 62 | 31 | 31 | 0.2006 |
| Indonesia | 43 | 17 | 26 | 10 | 4 | 6 | 0.1887 |
| South Africa | 114 | 56 | 58 | 29 | 14 | 15 | 0.2028 |

## Step 6: Frozen Test IDs

- Archived old frozen test IDs to `Data/audit/frozen_test_ids_OLD_unused.txt`: **True**
- New `Data/audit/frozen_test_ids.txt`: **168** IDs | SHA-256: `4beef19e600565a2d0d96c676c656702dab89868ce9065412fbe4be1b7016d16` | `--exclude_ids_file` round-trip match: **True**

## Step 7: Post-Fix Re-Audit Summary (`stage_a_audit.run_audit_checks`)

- Final kept sites: **839** (**401 mining** / **438 non-mining**)
| country | total_kept | mining | non_mining | mining_pct |
| --- | --- | --- | --- | --- |
| India | 309 | 153 | 156 | 49.5146 |
| Brazil | 200 | 98 | 102 | 49.0000 |
| South Africa | 143 | 70 | 73 | 48.9510 |
| Australia | 134 | 59 | 75 | 44.0299 |
| Indonesia | 53 | 21 | 32 | 39.6226 |

- Kept site pairs within 2.0 km: **0**
- Kept cross-class (mining vs non-mining) pairs within 2.0 km: **0** (min neg-to-mine distance across kept set: **4.0922 km**)
- Cross-split (train/test) pairs within 2.0 km: **0**
- Remaining audit items flagged by `stage_a_audit`:
  1. **[HIGH]** Differential site drop rate by class (chi2=6.55, p=0.01046): mining=17.3% vs non-mining=11.4%.
  2. **[HIGH]** 1 raw negative site(s) (0 in the kept set) lie <= 2.0 km from a mining site (min distance kept=4.092 km), violating the original 2 km exclusion buffer.
  3. **[LOW]** Kept dataset has 839 sites (< 1,000 target due to 144 VH-gap drops), so Stage 5-7 outputs remain labeled provisional.
  4. **[INFO]** Legacy scripts Model/02-05 overwrite fixed top-level Model/*.csv paths (already archived to Model/results_provisional_267/); Stages 1-7 use timestamped folders unless --run_name collides.

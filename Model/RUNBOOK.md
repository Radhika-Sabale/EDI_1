# Full-run runbook (839-site audited dataset)

Run everything from the project root. Every command keeps the 168 frozen test sites out
with `--exclude_ids_file`. Data is already built (`Data/features_sequences.npz` is 839 x 12 x 6),
so no `Data/` script needs to run again.

## 0. One-time cleanup

The old 267-site result folders in `Model/results/stage1..6` are byte-for-byte copies of
`Model/results_provisional_267/`. Delete them so no later stage can pick them up:

```bash
rm -rf Model/results/stage1/20261130_202523 Model/results/stage1/benchmark_check Model/results/stage1/quick_all_models
rm -rf Model/results/stage2/20261201_011337 Model/results/stage2/test_quick_seq
rm -rf Model/results/stage3/20261201_022230
rm -rf Model/results/stage4/20261201_191344
rm -rf Model/results/stage5/20261201_195551 Model/results/stage5/_smoke_deep_vs_rf
rm -rf Model/results/stage6/20261203_002728
```

(On Windows use `rmdir /s /q <folder>`.) Keep the `smoke_839_*` folders; they are skipped automatically now.

## 1. Evaluation stages (in this order)

```bash
set EX=--exclude_ids_file Data/audit/frozen_test_ids.txt        # Windows (bash: EX="...")

python Model/06_run_protocol.py      %EX% --n_repeats 5 --n_splits 5 --run_name full_stage1
python Model/07_run_ablation.py      %EX% --n_repeats 5 --n_splits 5 --run_name full_stage2
python Model/08_run_cloud_stress.py  %EX% --n_repeats 5 --n_splits 5 --run_name full_stage3
python Model/09_run_model_selection.py all %EX% --run_name full_stage4
```

Stages 5-7 read Stage 4's choice. Pass the files explicitly:

```bash
set S4=Model/results/stage4/full_stage4

python Model/10_run_learning_curve.py %EX% --best_configs %S4%/best_configs.json --n_repeats 3 --n_splits 5 --n_subsample_draws 3 --run_name full_stage5
python Model/11_run_generalization.py all %EX% --best_configs %S4%/best_configs.json --decision_json %S4%/decision.json --cv_oof %S4%/phase2/oof_predictions.csv --with_plots --run_name full_stage6
python Model/12_run_interpretability.py all %EX% --best_configs %S4%/best_configs.json --decision_json %S4%/decision.json --run_name full_stage7
```

Stages 1-3 do not depend on each other and can run in parallel terminals. Stage 4 is the longest
(about 40 min with `--quick`; expect several hours at full settings). It is resumable: rerun the
same command with the same `--run_name` after an interruption.

## 2. Final model (new)

Train on all 671 non-frozen sites and save to disk:

```bash
python Model/13_train_final_model.py --role deployed --decision_json %S4%/decision.json --best_configs %S4%/best_configs.json
python Model/13_train_final_model.py --role winner   --decision_json %S4%/decision.json --best_configs %S4%/best_configs.json
```

`deployed` = the attention model Stage 4 recommends; `winner` = the benchmark winner
(the comparison baseline). Output: `Model/final_model/<family>/`.

## 3. Frozen test set, ONCE (new)

Only after every choice is final:

```bash
python Model/14_evaluate_frozen_test.py --model_dirs Model/final_model/<deployed_family> Model/final_model/<winner_family>
```

This is the number for the report. It writes a lock file into each model folder and refuses a
second run unless `--force` is given.

## 4. Demo (new)

```bash
python Model/15_demo_predict.py --location_id mine_213
python Model/15_demo_predict.py --lat 23.7958 --lon 86.3775
python Model/15_demo_predict.py --frozen_only
```

Layer 1 = final model. Layer 2 = `Data/demo_registry/legal_registry_simulated.csv`
(simulated, 1 km lease buffer). Use frozen test sites in the demo: the model never saw them.
`--lat/--lon` only works for points that already have a time series (within 0.5 km).

## 5. Landing page demo (new)

The landing page (`index.html` in the project root) talks to the final model through a small
local server. It needs no extra packages.

```bash
python Model/16_demo_server.py            # picks the model in Model/final_model/
# or: python Model/16_demo_server.py --model_dir Model/final_model/<deployed_family>
```

Open http://127.0.0.1:8000, scroll to the map, and use the "Check a location" panel.
Demo coordinates (licensed mine, not mining, unlicensed mine) are chosen by the server at
startup: sites the model never saw in training first, India first, where the model's call
matches the data. Start the server only after step 3, because it scores the frozen sites.

Opening `index.html` by double-clicking still shows the globe and map, but locations can
only be scored when the server is running. The satellite map tiles need internet; the globe,
three.js and Leaflet are bundled in `assets/` so they work offline.

### Scoring any coordinate (live Earth Engine)

Points that are not dataset sites are fetched live from Google Earth Engine with the same
2024 pipeline as `Data/04`, `05` and `07` (`Model/live_gee.py`). One-time setup:

```bash
pip install earthengine-api
earthengine authenticate
python Model/16_demo_server.py --gee_project <your-cloud-project-id>
```

The Cloud project needs the Earth Engine API enabled (Data/04 uses `stable-matter-508305-h2`,
which is the default). Fetched points are cached in `Data/live_cache.csv`, so try your demo
coordinates once before the review and they will load instantly, even offline.
Run with `--no_live` to switch live fetching off.

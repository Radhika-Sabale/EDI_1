"""
Stage 9: ONE-TIME evaluation of saved final model(s) on the 168 frozen test sites.

This is the unbiased number for the report. Run it once, after every choice
(features, model family, hyperparameters, threshold) is final. The script writes a
lock file per model so an accidental second look is refused unless --force is given.

Examples (run from the project root):
  python Model/14_evaluate_frozen_test.py --model_dirs Model/final_model/hybrid_lstm Model/final_model/lr_handcrafted

Output: Model/results/final_test/<run_name>/
  metrics.csv            ROC-AUC, PR-AUC, F1, precision, recall, accuracy + 95% bootstrap CI per model
  per_country.csv        same metrics per country
  predictions.csv        one row per frozen site per model
  paired_difference.csv  AUC difference between the first two models with a paired bootstrap CI
"""
import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import final_model as fm  # noqa: E402
from eval_protocol import calculate_metrics, load_dataset  # noqa: E402

LOCK_NAME = "FROZEN_TEST_USED.json"


def parse_args():
    p = argparse.ArgumentParser(description="One-time evaluation on the frozen test set.")
    p.add_argument("--model_dirs", nargs="+", required=True, help="Folders written by 13_train_final_model.py")
    p.add_argument("--frozen_ids_file", type=str, default=fm.DEFAULT_FROZEN)
    p.add_argument("--n_bootstraps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--force", action="store_true", help="Re-evaluate even if a model was already scored.")
    return p.parse_args()


def bootstrap_ci(y, p, n_boot, rng, metric="roc_auc"):
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(calculate_metrics(y[idx], p[idx])[metric])
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def main():
    args = parse_args()
    run_name = args.run_name or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(fm.RESULTS_DIR, "final_test", run_name)

    frozen = fm.read_ids(args.frozen_ids_file)
    ds = load_dataset()  # full dataset, no exclusion
    ids = np.array([str(i) for i in ds["location_ids"]])
    row = {lid: i for i, lid in enumerate(ids)}
    missing = [lid for lid in frozen if lid not in row]
    if missing:
        sys.exit(f"{len(missing)} frozen IDs are not in features_sequences.npz, e.g. {missing[:5]}")
    sel = np.array([row[lid] for lid in frozen])
    X, y = ds["X"][sel], ds["y"][sel].astype(int)
    countries = ds["countries"][sel]

    print(f"Frozen test set: {len(sel)} sites ({int(y.sum())} mining / {int((y == 0).sum())} non-mining)")

    bundles = []
    for d in args.model_dirs:
        lock = os.path.join(d, LOCK_NAME)
        if os.path.exists(lock) and not args.force:
            with open(lock) as fh:
                prev = json.load(fh)
            sys.exit(f"{d} was already scored on the frozen test set at {prev.get('evaluated_at')}. "
                     "Re-scoring after changes turns the test set into a validation set. "
                     "Use --force only if you will report it.")
        b = fm.load_final_model(d)
        overlap = set(fm.read_ids(os.path.join(d, "train_ids.txt"))).intersection(frozen)
        if overlap:
            sys.exit(f"{d}: {len(overlap)} frozen IDs were used in training. Retrain with 13_train_final_model.py.")
        bundles.append((d, b))

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    metric_rows, country_rows, pred_frames, probs_by_model = [], [], [], {}

    for d, b in bundles:
        label = b["card"]["family"]
        p = fm.predict(b, X)
        probs_by_model[label] = p
        thr = float(b["card"].get("threshold", 0.5))
        m = calculate_metrics(y, p, threshold=thr)
        lo, hi = bootstrap_ci(y, p, args.n_bootstraps, rng)
        metric_rows.append({"model": label, "n": len(y), "threshold": thr, **m,
                            "roc_auc_ci_low": lo, "roc_auc_ci_high": hi, "model_dir": d})
        for c in sorted(np.unique(countries)):
            mask = countries == c
            country_rows.append({"model": label, "country": c, "n": int(mask.sum()),
                                 "n_mining": int(y[mask].sum()),
                                 **calculate_metrics(y[mask], p[mask], threshold=thr)})
        pred_frames.append(pd.DataFrame({
            "location_id": ids[sel], "country": countries, "label": y,
            "model": label, "prob_mining": p, "pred": (p >= thr).astype(int),
        }))
        with open(os.path.join(d, LOCK_NAME), "w") as fh:
            json.dump({"evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
                       "results_dir": os.path.relpath(out_dir, SCRIPT_DIR),
                       "roc_auc": m["roc_auc"]}, fh, indent=2)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    pd.DataFrame(country_rows).to_csv(os.path.join(out_dir, "per_country.csv"), index=False)
    pd.concat(pred_frames).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    if len(probs_by_model) >= 2:
        (a, pa), (b_, pb) = list(probs_by_model.items())[:2]
        diffs = []
        for _ in range(args.n_bootstraps):
            idx = rng.integers(0, len(y), len(y))
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(calculate_metrics(y[idx], pa[idx])["roc_auc"] - calculate_metrics(y[idx], pb[idx])["roc_auc"])
        point = calculate_metrics(y, pa)["roc_auc"] - calculate_metrics(y, pb)["roc_auc"]
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        verdict = "A better" if lo > 0 else ("B better" if hi < 0 else "inconclusive")
        pd.DataFrame([{"model_a": a, "model_b": b_, "auc_diff_a_minus_b": point,
                       "ci_low": lo, "ci_high": hi, "verdict": verdict}]) \
            .to_csv(os.path.join(out_dir, "paired_difference.csv"), index=False)
        print(f"\nPaired AUC difference ({a} - {b_}): {point:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict}")

    print("\nFrozen test results:")
    cols = ["model", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "pr_auc", "f1", "precision", "recall", "accuracy"]
    print(metrics[cols].round(3).to_string(index=False))
    if len(ids) < 1000:
        print("\nThese results are provisional if n_locations < 1000.")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()

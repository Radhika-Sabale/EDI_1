"""
Stage 8: Train the FINAL model on all eligible sites and save it to disk.

Run this only after Stage 4 (09_run_model_selection.py) has picked the model.
The 168 frozen test sites are excluded from training (checked, not assumed).

Examples (run from the project root):
  # Deployed attention model chosen by Stage 4 (reads decision.json "recommended_deployed")
  python Model/13_train_final_model.py --role deployed

  # Benchmark winner (usually the handcrafted baseline) for the frozen-test comparison
  python Model/13_train_final_model.py --role winner

  # Any family explicitly, with explicit Stage 4 files
  python Model/13_train_final_model.py --family "Hybrid LSTM" \
      --best_configs Model/results/stage4/<run>/best_configs.json

Output: Model/final_model/<family_slug>/
  model_card.json, train_ids.txt, hc_scaler.joblib, seq_scaler.npz (neural),
  model_seed<k>.weights.h5 (neural) or model_seed<k>.joblib (sklearn)
"""
import argparse
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import final_model as fm  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Train and save the final model on all non-frozen sites.")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--role", choices=["deployed", "winner", "parsimonious", "best_handcrafted"],
                   default="deployed", help="Which Stage 4 decision.json pick to train (default: deployed).")
    g.add_argument("--family", type=str, default=None, help="Model family name, e.g. 'Hybrid LSTM'.")
    p.add_argument("--decision_json", type=str, default=None,
                   help="Stage 4 decision.json (default: newest non-smoke Stage 4 run).")
    p.add_argument("--best_configs", type=str, default=None,
                   help="Stage 4 best_configs.json (default: newest non-smoke Stage 4 run).")
    p.add_argument("--exclude_ids_file", type=str, default=fm.DEFAULT_FROZEN,
                   help="Frozen test IDs to keep out of training.")
    p.add_argument("--n_seeds", type=int, default=None,
                   help="Seeds to average (default: 5 for neural, 1 for sklearn).")
    p.add_argument("--base_seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60, help="Max epochs (early stopping as in Stages 1-7).")
    p.add_argument("--out_dir", type=str, default=None)
    return p.parse_args()


ROLE_KEYS = {
    "deployed": "recommended_deployed",
    "winner": "benchmark_winner",
    "parsimonious": "parsimonious_pick",
    "best_handcrafted": "best_handcrafted",
}


def main():
    args = parse_args()
    t0 = time.time()

    best_path = args.best_configs or fm.find_latest_stage4_file("best_configs.json")
    if not best_path or not os.path.exists(best_path):
        sys.exit("No Stage 4 best_configs.json found. Run 09_run_model_selection.py first, "
                 "or pass --best_configs explicitly.")
    with open(best_path) as fh:
        best = json.load(fh)

    decision_path = None
    if args.family:
        family = args.family
    else:
        decision_path = args.decision_json or fm.find_latest_stage4_file("decision.json")
        if not decision_path or not os.path.exists(decision_path):
            sys.exit("No Stage 4 decision.json found. Pass --decision_json or --family.")
        with open(decision_path) as fh:
            decision = json.load(fh)
        pick = decision.get(ROLE_KEYS[args.role]) or {}
        family = pick.get("family")
        if not family:
            sys.exit(f"decision.json has no '{ROLE_KEYS[args.role]}' family. Pass --family instead.")
        if str(pick.get("deployment_form", "single_model")) != "single_model":
            print(f"[Note] Stage 4 suggested deployment form '{pick.get('deployment_form')}'. "
                  "This script trains the single-model family with seed averaging.")

    if family not in best:
        sys.exit(f"'{family}' not in {best_path}. Available: {list(best)}")
    entry = best[family]
    config = entry.get("hyperparameters", {})

    from eval_models import FAMILY_META  # after sys.path is set
    is_neural = FAMILY_META[family]["is_neural"]
    n_seeds = args.n_seeds or (5 if is_neural else 1)
    out_dir = args.out_dir or os.path.join(fm.FINAL_ROOT, fm.slugify(family))

    print("=" * 72)
    print(f"Training FINAL model: {family}  [{entry.get('model_label', '')}]")
    print(f"  best_configs : {best_path}")
    if decision_path:
        print(f"  decision     : {decision_path}  (role = {args.role})")
    print(f"  hyperparams  : {config}")
    print(f"  excluded IDs : {args.exclude_ids_file}")
    print(f"  seeds        : {n_seeds}   output: {out_dir}")
    print("=" * 72)

    card = fm.train_final_model(
        family=family,
        config=config,
        exclude_ids_file=args.exclude_ids_file,
        out_dir=out_dir,
        n_seeds=n_seeds,
        base_seed=args.base_seed,
        epochs=args.epochs,
        provenance={
            "best_configs": os.path.relpath(best_path, SCRIPT_DIR),
            "decision_json": os.path.relpath(decision_path, SCRIPT_DIR) if decision_path else None,
            "role": None if args.family else args.role,
            "model_label": entry.get("model_label"),
            "config_hash": entry.get("config_hash"),
            "phase2_roc_auc_mean": entry.get("phase2_roc_auc_mean"),
        },
    )
    print(f"\nTrained on {card['n_train']} sites "
          f"({card['n_train_mining']} mining / {card['n_train_non_mining']} non-mining).")
    if card["n_train"] < 1000:
        print("These results are provisional if n_locations < 1000.")
    print(f"Saved to {out_dir}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()

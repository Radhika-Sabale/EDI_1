"""
Demo: Layer 1 (model) + Layer 2 (SIMULATED lease registry) for one site or a list of sites.

Flow for each site:
  1. Look up its 12-month time series in Data/features_sequences.npz
  2. Final model -> probability of mining (+ which months the attention focused on)
  3. Only if the model says "mining": check the simulated legal registry
       inside a lease buffer  -> LICENSED
       outside every lease    -> SUSPECTED UNAUTHORIZED (refer for verification)

The registry in Data/demo_registry/ is SIMULATED (a split of the known mining sites),
so say so in the demo. Real lease polygons can replace it later without code changes
to Layer 1.

Examples (run from the project root):
  python Model/15_demo_predict.py --location_id mine_087
  python Model/15_demo_predict.py --lat 23.7958 --lon 86.3775
  python Model/15_demo_predict.py --frozen_only          # all 168 unseen test sites -> CSV
  python Model/15_demo_predict.py --ids_file Data/demo_registry/illegal_demo_sites.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import final_model as fm  # noqa: E402

REG_DIR = os.path.join(fm.DATA_DIR, "demo_registry")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def parse_args():
    p = argparse.ArgumentParser(description="Model verdict + simulated registry check.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--location_id", type=str)
    src.add_argument("--lat", type=float)
    src.add_argument("--ids_file", type=str, help="CSV with a location_id column, or a text file of IDs.")
    src.add_argument("--frozen_only", action="store_true", help="Run on all frozen test sites.")
    p.add_argument("--lon", type=float)
    p.add_argument("--model_dir", type=str, default=None,
                   help="Default: the only folder in Model/final_model/, else required.")
    p.add_argument("--registry", type=str, default=os.path.join(REG_DIR, "legal_registry_simulated.csv"))
    p.add_argument("--snap_km", type=float, default=0.5,
                   help="For --lat/--lon: max distance to a site that already has a time series.")
    p.add_argument("--out_csv", type=str, default=None)
    return p.parse_args()


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def registry_check(lat, lon, reg):
    d = haversine_km(lat, lon, reg["latitude"].to_numpy(), reg["longitude"].to_numpy())
    i = int(np.argmin(d))
    inside = d[i] <= float(reg["lease_radius_km"].iloc[i])
    return inside, str(reg["location_id"].iloc[i]), float(d[i])


def resolve_model_dir(arg):
    if arg:
        return arg
    dirs = [os.path.join(fm.FINAL_ROOT, d) for d in sorted(os.listdir(fm.FINAL_ROOT))] \
        if os.path.isdir(fm.FINAL_ROOT) else []
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "model_card.json"))]
    if len(dirs) == 1:
        return dirs[0]
    sys.exit(f"Pass --model_dir. Found: {dirs or 'none (run 13_train_final_model.py first)'}")


def main():
    args = parse_args()
    if args.lat is not None and args.lon is None:
        sys.exit("--lat needs --lon")

    model_dir = resolve_model_dir(args.model_dir)
    bundle = fm.load_final_model(model_dir)
    card = bundle["card"]
    thr = float(card.get("threshold", 0.5))
    train_ids = set(fm.read_ids(os.path.join(model_dir, "train_ids.txt")))

    feats = np.load(os.path.join(fm.DATA_DIR, "features_sequences.npz"), allow_pickle=True)
    X_all = feats["X"].astype("float32")
    y_all = feats["y"].astype(int)
    npz_ids = [str(i) for i in feats["location_ids"]]
    row = {lid: i for i, lid in enumerate(npz_ids)}
    locs = pd.read_csv(os.path.join(fm.DATA_DIR, "input_locations.csv")).set_index("location_id")
    reg = pd.read_csv(args.registry)

    # ---- which sites?
    if args.location_id:
        wanted = [args.location_id]
    elif args.lat is not None:
        cand = locs.loc[locs.index.isin(npz_ids)]
        d = haversine_km(args.lat, args.lon, cand["latitude"].to_numpy(), cand["longitude"].to_numpy())
        i = int(np.argmin(d))
        if d[i] > args.snap_km:
            sys.exit(f"No site with a time series within {args.snap_km} km (nearest: {cand.index[i]} at "
                     f"{d[i]:.2f} km). Extract this point with Data/04_gee_extract_timeseries.py, "
                     "then rebuild features (05, 07) before predicting.")
        wanted = [cand.index[i]]
        print(f"Snapped ({args.lat}, {args.lon}) to {wanted[0]} ({d[i]:.2f} km away)")
    elif args.frozen_only:
        wanted = fm.read_ids(fm.DEFAULT_FROZEN)
    else:
        if args.ids_file.endswith(".csv"):
            wanted = pd.read_csv(args.ids_file)["location_id"].astype(str).tolist()
        else:
            wanted = fm.read_ids(args.ids_file)

    skipped = [w for w in wanted if w not in row]
    wanted = [w for w in wanted if w in row]
    if skipped:
        print(f"[Skip] {len(skipped)} site(s) have no cleaned time series (dropped in Data/05 or the audit): "
              f"{', '.join(skipped[:8])}{' ...' if len(skipped) > 8 else ''}")
    if not wanted:
        sys.exit("Nothing to predict.")

    idx = np.array([row[w] for w in wanted])
    probs, attn = fm.predict(bundle, X_all[idx], with_attention=True)

    reg_ids = set(reg["location_id"].astype(str))
    out = []
    for k, lid in enumerate(wanted):
        lat, lon = float(locs.loc[lid, "latitude"]), float(locs.loc[lid, "longitude"])
        p = float(probs[k])
        is_mining = p >= thr
        if is_mining:
            inside, lease_id, dist = registry_check(lat, lon, reg)
            verdict = "LICENSED (simulated registry)" if inside else "SUSPECTED UNAUTHORIZED - refer for verification"
        else:
            lease_id, dist, verdict = None, None, "NO MINING DETECTED - registry check not needed"
        top = None
        if attn is not None:
            order = np.argsort(attn[k])[::-1][:3]
            top = ", ".join(f"{MONTHS[m]} {attn[k][m]:.2f}" for m in order)
        out.append({
            "location_id": lid, "country": locs.loc[lid, "country"], "latitude": lat, "longitude": lon,
            "true_label": int(y_all[row[lid]]),
            "in_simulated_registry": lid in reg_ids,
            "seen_in_training": lid in train_ids,
            "prob_mining": round(p, 4), "model_says": "mining" if is_mining else "not mining",
            "nearest_lease": lease_id, "nearest_lease_km": None if dist is None else round(dist, 2),
            "verdict": verdict, "top_attention_months": top,
        })

    df = pd.DataFrame(out)
    if len(df) == 1:
        r = df.iloc[0]
        print("\n" + "=" * 64)
        print(f"Site {r.location_id} ({r.country})  {r.latitude:.5f}, {r.longitude:.5f}")
        print(f"Model: {card['family']}   P(mining) = {r.prob_mining:.3f}  -> {r.model_says}")
        if r.top_attention_months:
            print(f"Months the model focused on: {r.top_attention_months}")
        if r.nearest_lease:
            print(f"Nearest lease in registry: {r.nearest_lease} at {r.nearest_lease_km} km")
        print(f"VERDICT: {r.verdict}")
        if r.seen_in_training:
            print("[Note] This site was in the training data. For an honest demo, use frozen test sites.")
        print("=" * 64)
    else:
        print(df["verdict"].value_counts().to_string())
        print(f"\nAccuracy of Layer 1 on these sites: "
              f"{((df.prob_mining >= thr).astype(int) == df.true_label).mean():.3f}")

    out_csv = args.out_csv or os.path.join(fm.RESULTS_DIR, "demo", "demo_predictions.csv")
    if len(df) > 1 or args.out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"Saved {len(df)} rows to {out_csv}")


if __name__ == "__main__":
    main()

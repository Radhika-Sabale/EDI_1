"""
Demo server for the landing page (index.html at the project root).

Serves the page and a small JSON API that connects it to the final model and the
SIMULATED lease registry. Uses only the Python standard library on top of the
project's existing dependencies (no Flask needed).

Run from the project root, AFTER 13_train_final_model.py (and ideally after the
one-time frozen test in 14_evaluate_frozen_test.py):

    python Model/16_demo_server.py
    python Model/16_demo_server.py --model_dir Model/final_model/hybrid_lstm --port 8000

Then open http://127.0.0.1:8000

Coordinates that are not one of the dataset sites are fetched live from Google Earth
Engine (same 2024 Sentinel-1/2 pipeline as Data/04, 05, 07; see Model/live_gee.py).
That needs `earthengine authenticate` once. Use --no_live to switch it off.

API
  GET  /api/health     model + dataset summary for the page
  GET  /api/examples   demo coordinates: licensed mine, non-mining site, unlicensed mine
  GET  /api/registry   simulated legal leases (for the 1 km lease circles on the map)
  POST /api/predict    {"lat": .., "lon": ..} -> model verdict + registry verdict + 12-month series
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import final_model as fm  # noqa: E402
import live_gee  # noqa: E402

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def format_month_labels(ym_list):
    """Format ['2025-12', '2026-01', ...] -> [\"Dec '25\", \"Jan '26\", ...]."""
    out = []
    for ym in ym_list:
        s = str(ym)
        if len(s) >= 7 and s[4] == "-":
            yy, mm = s[:4], int(s[5:7])
            out.append(f"{MONTHS[mm - 1]} '{yy[2:]}")
        else:
            out.append(s)
    return out

MODEL_DISPLAY = {
    "hybrid_lstm": ("Hybrid LSTM", 0),
    "lr_handcrafted": ("Logistic Regression", 1),
    "rf_handcrafted": ("Random Forest", 2),
}
AUTO_TRAIN_TARGETS = [
    ("hybrid_lstm", "Hybrid LSTM"),
    ("lr_handcrafted", "LR (Handcrafted)"),
    ("rf_handcrafted", "RF (Handcrafted)"),
]
SMOKE_STAGE4_DIR = os.path.join(fm.RESULTS_DIR, "stage4", "smoke_839_stage4")


def ensure_comparison_models():
    """Train missing lr_handcrafted / rf_handcrafted (or hybrid_lstm) models from Stage 4 smoke configs."""
    best_cfg = os.path.join(SMOKE_STAGE4_DIR, "best_configs.json")
    if not os.path.exists(best_cfg):
        return
    train_script = os.path.join(SCRIPT_DIR, "13_train_final_model.py")
    for slug, family in AUTO_TRAIN_TARGETS:
        card_path = os.path.join(fm.FINAL_ROOT, slug, "model_card.json")
        if os.path.exists(card_path):
            continue
        print(f"Training missing model '{family}' into Model/final_model/{slug} ...")
        try:
            subprocess.run(
                [sys.executable, train_script, "--family", family, "--best_configs", best_cfg],
                cwd=ROOT,
                check=True,
            )
        except Exception as e:
            print(f"[Warning] Could not auto-train '{family}' ({slug}): {e}; skipping.")


def discover_model_dirs():
    """Return all trained model directories in Model/final_model/ in preferred display order."""
    if not os.path.isdir(fm.FINAL_ROOT):
        return []
    dirs = [os.path.join(fm.FINAL_ROOT, d) for d in os.listdir(fm.FINAL_ROOT)]
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "model_card.json"))]
    dirs.sort(key=lambda d: (
        MODEL_DISPLAY.get(os.path.basename(d), (os.path.basename(d), 99))[1],
        os.path.basename(d),
    ))
    return dirs


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def resolve_model_dir(arg):
    if arg:
        return arg
    dirs = []
    if os.path.isdir(fm.FINAL_ROOT):
        dirs = [os.path.join(fm.FINAL_ROOT, d) for d in sorted(os.listdir(fm.FINAL_ROOT))]
        dirs = [d for d in dirs if os.path.exists(os.path.join(d, "model_card.json"))]
    if len(dirs) == 1:
        return dirs[0]
    if not dirs:
        sys.exit("No trained model found. Run Model/13_train_final_model.py first, or pass --model_dir.")
    # Prefer the attention model Stage 4 recommended for deployment
    for d in dirs:
        with open(os.path.join(d, "model_card.json")) as fh:
            if json.load(fh).get("provenance", {}).get("role") == "deployed":
                return d
    for d in dirs:
        if os.path.basename(d) == "hybrid_lstm":
            return d
    sys.exit(f"Several models found, pass --model_dir. Found: {dirs}")


class DemoState:
    """Everything loaded once at startup; every site is scored once so requests are instant."""

    def __init__(self, model_dir, registry_csv, illegal_csv, snap_km, live=True, gee_project=None):
        t0 = time.time()
        self.snap_km = snap_km
        self.live = live
        self.gee_project = gee_project
        self.cache = live_gee.LiveCache(os.path.join(fm.DATA_DIR, "live_cache.csv"))
        primary_abs = os.path.abspath(model_dir)
        self.bundle = fm.load_final_model(model_dir)
        self.card = self.bundle["card"]
        self.thr = float(self.card.get("threshold", 0.5))

        feats = np.load(os.path.join(fm.DATA_DIR, "features_sequences.npz"), allow_pickle=True)
        self.X = feats["X"].astype("float32")
        self.y = feats["y"].astype(int)
        self.ids = [str(i) for i in feats["location_ids"]]
        self.fnames = [str(f) for f in feats["feature_names"]]
        self.row = {lid: i for i, lid in enumerate(self.ids)}

        self.locs = pd.read_csv(os.path.join(fm.DATA_DIR, "input_locations.csv"))
        self.locs["location_id"] = self.locs["location_id"].astype(str)
        loc_idx = self.locs.set_index("location_id")
        self.site_lat = loc_idx.loc[self.ids, "latitude"].to_numpy(float)
        self.site_lon = loc_idx.loc[self.ids, "longitude"].to_numpy(float)
        self.site_country = loc_idx.loc[self.ids, "country"].astype(str).to_numpy()

        self.registry = pd.read_csv(registry_csv)
        self.registry["location_id"] = self.registry["location_id"].astype(str)
        self.reg_ids = set(self.registry["location_id"])
        self.illegal_ids = set(pd.read_csv(illegal_csv)["location_id"].astype(str)) \
            if os.path.exists(illegal_csv) else set()
        self.train_ids = set(fm.read_ids(os.path.join(model_dir, "train_ids.txt")))

        probs, attn = fm.predict(self.bundle, self.X, with_attention=True)
        self.probs = np.asarray(probs, dtype=float)
        self.attn = None if attn is None else np.asarray(attn, dtype=float)

        # Load all available models in Model/final_model/ for side-by-side comparison
        self.models = []
        seen_dirs = set()
        candidate_dirs = discover_model_dirs()
        if primary_abs not in {os.path.abspath(d) for d in candidate_dirs}:
            candidate_dirs.insert(0, model_dir)
        for d in candidate_dirs:
            d_abs = os.path.abspath(d)
            if d_abs in seen_dirs:
                continue
            seen_dirs.add(d_abs)
            slug = os.path.basename(d_abs)
            is_primary = (d_abs == primary_abs)
            try:
                if is_primary:
                    b, c, p_arr = self.bundle, self.card, self.probs
                else:
                    b = fm.load_final_model(d)
                    c = b["card"]
                    if list(c.get("feature_names", [])) != self.fnames:
                        print(f"[Warning] Skipping '{slug}': feature order mismatch.")
                        continue
                    p_arr = np.asarray(fm.predict(b, self.X, with_attention=False), dtype=float)
                display_name = MODEL_DISPLAY.get(slug, (c["family"], 99))[0]
                self.models.append({
                    "key": slug,
                    "name": display_name,
                    "family": c["family"],
                    "bundle": b,
                    "card": c,
                    "thr": float(c.get("threshold", 0.5)),
                    "probs": p_arr,
                    "is_primary": is_primary,
                })
            except Exception as e:
                print(f"[Warning] Failed to load model '{slug}' from {d}: {e}; skipping.")
        self.models.sort(key=lambda m: (MODEL_DISPLAY.get(m["key"], (m["name"], 99))[1], not m["is_primary"], m["key"]))

        rl, ro = self.registry["latitude"].to_numpy(float), self.registry["longitude"].to_numpy(float)
        rr = self.registry["lease_radius_km"].to_numpy(float)
        self.lease_idx = np.empty(len(self.ids), dtype=int)
        self.lease_km = np.empty(len(self.ids), dtype=float)
        for i in range(len(self.ids)):
            d = haversine_km(self.site_lat[i], self.site_lon[i], rl, ro)
            j = int(np.argmin(d))
            self.lease_idx[i], self.lease_km[i] = j, float(d[j])
        self.lease_inside = self.lease_km <= rr[self.lease_idx]

        if self.fnames != live_gee.FEATURE_NAMES:
            raise RuntimeError(f"Feature order {self.fnames} != live pipeline {live_gee.FEATURE_NAMES}")
        self.reg_lat, self.reg_lon, self.reg_r = rl, ro, rr
        self.lock = threading.Lock()
        self.examples = self._pick_examples()
        loaded = ", ".join(m["name"] for m in self.models)
        print(f"Scored {len(self.ids)} sites with [{loaded}] in {time.time() - t0:.1f}s")

    @staticmethod
    def _format_model_score(m, prob_val):
        p = float(prob_val)
        says_mining = p >= m["thr"]
        return {
            "key": m["key"],
            "name": m["name"],
            "family": m["family"],
            "prob_mining": round(p, 4),
            "prob_pct": int(round(p * 100)),
            "threshold": m["thr"],
            "says": "mining" if says_mining else "not mining",
            "label": "Mining" if says_mining else "Not mining",
            "is_primary": m["is_primary"],
        }

    # ------------------------------------------------------------------ helpers
    def _verdict(self, i):
        if self.probs[i] < self.thr:
            return "no_mining"
        return "licensed" if self.lease_inside[i] else "suspected"

    def _pick_examples(self, per_category=3):
        """Prefer sites the model never saw, then India, then the most confident correct call."""
        cats = {
            "licensed": ("Licensed mine", lambda i: self.y[i] == 1 and self.ids[i] in self.reg_ids),
            "not_mining": ("Not mining", lambda i: self.y[i] == 0),
            "unlicensed": ("Unlicensed mine", lambda i: self.y[i] == 1 and self.ids[i] in self.illegal_ids),
        }
        out = {}
        for key, (label, truth) in cats.items():
            members = [i for i in range(len(self.ids)) if truth(i)]
            correct = [i for i in members if self._verdict(i) == {
                "licensed": "licensed", "not_mining": "no_mining", "unlicensed": "suspected"}[key]]
            pool = correct or members
            conf = lambda i: self.probs[i] if key != "not_mining" else 1 - self.probs[i]  # noqa: E731
            pool.sort(key=lambda i: (self.ids[i] in self.train_ids, self.site_country[i] != "India", -conf(i)))
            out[key] = [{
                "category": key, "label": label, "location_id": self.ids[i],
                "country": self.site_country[i],
                "lat": round(float(self.site_lat[i]), 5), "lon": round(float(self.site_lon[i]), 5),
                "unseen": self.ids[i] not in self.train_ids,
                "model_agrees": i in correct,
            } for i in pool[:per_category]]
        return out

    def health(self):
        _, w_months = live_gee.rolling_window()
        return {
            "ready": True,
            "model": {
                "family": self.card["family"], "seeds": len(self.card["seeds"]),
                "n_train": self.card["n_train"], "threshold": self.thr,
                "attention": bool(self.attn is not None),
            },
            "models": [
                {"key": m["key"], "name": m["name"], "family": m["family"], "is_primary": m["is_primary"]}
                for m in self.models
            ],
            "data": {
                "sites": int(len(self.locs)),
                "mining": int((self.locs["label"] == 1).sum()),
                "non_mining": int((self.locs["label"] == 0).sum()),
                "sequences": len(self.ids),
                "countries": int(self.locs["country"].nunique()),
            },
            "registry": {"leases": int(len(self.registry)), "simulated": True,
                         "radius_km": float(self.registry["lease_radius_km"].iloc[0])},
            "snap_km": self.snap_km,
            "live": self.live,
            "window": f"{w_months[0]} to {w_months[-1]}" if self.live else "2024-01 to 2024-12",
        }

    def registry_points(self):
        r = self.registry
        return [{"id": a, "lat": round(float(b), 5), "lon": round(float(c), 5), "r_km": float(d)}
                for a, b, c, d in zip(r["location_id"], r["latitude"], r["longitude"], r["lease_radius_km"])]

    def predict(self, lat, lon):
        d = haversine_km(lat, lon, self.site_lat, self.site_lon)
        i = int(np.argmin(d))
        nearest = {"location_id": self.ids[i], "country": self.site_country[i],
                   "lat": round(float(self.site_lat[i]), 5), "lon": round(float(self.site_lon[i]), 5),
                   "distance_km": round(float(d[i]), 3)}
        if d[i] > self.snap_km:
            if not self.live:
                return {"status": "no_series", "query": {"lat": lat, "lon": lon}, "nearest": nearest,
                        "message": (f"No satellite time series within {self.snap_km} km of this point, "
                                    "and live Earth Engine fetching is switched off (--no_live).")}
            return self._predict_live(lat, lon, nearest)

        p = float(self.probs[i])
        verdict = self._verdict(i)
        lease = self.registry.iloc[int(self.lease_idx[i])]
        fi = {n: k for k, n in enumerate(self.fnames)}
        series = {
            "months": MONTHS,
            "ndvi": [round(float(v), 4) for v in self.X[i, :, fi["ndvi"]]],
            "vh": [round(float(v), 3) for v in self.X[i, :, fi["vh_backscatter"]]],
        }
        return {
            "status": "ok",
            "query": {"lat": lat, "lon": lon},
            "site": {**nearest, "true_label": int(self.y[i]),
                     "seen_in_training": self.ids[i] in self.train_ids,
                     "in_registry": self.ids[i] in self.reg_ids},
            "model": {"family": self.card["family"], "prob_mining": round(p, 4),
                      "says": "mining" if p >= self.thr else "not mining", "threshold": self.thr,
                      "attention": None if self.attn is None else [round(float(a), 4) for a in self.attn[i]]},
            "model_scores": [self._format_model_score(m, m["probs"][i]) for m in self.models],
            "registry": None if verdict == "no_mining" else {
                "inside": bool(self.lease_inside[i]),
                "nearest_lease": str(lease["location_id"]),
                "lease_lat": round(float(lease["latitude"]), 5),
                "lease_lon": round(float(lease["longitude"]), 5),
                "radius_km": float(lease["lease_radius_km"]),
                "distance_km": round(float(self.lease_km[i]), 2),
            },
            "verdict": verdict,
            "series": series,
            "source": "dataset",
        }

    def _predict_live(self, lat, lon, nearest):
        q = {"lat": lat, "lon": lon}
        try:
            lf = live_gee.live_features(lat, lon, self.cache, self.gee_project)
        except live_gee.LiveFetchError as e:
            return {"status": "live_error", "query": q, "nearest": nearest, "message": str(e)}
        if lf["status"] != "ok":
            return {"status": "insufficient", "query": q, "nearest": nearest,
                    "message": ("Not enough clear satellite data at this point to score it "
                                f"({lf['reason']}). The dataset drops sites like this too.")}
        X = lf["X"][None].astype("float32")
        model_scores = []
        p = None
        attn = None
        with self.lock:
            for m in self.models:
                if m["is_primary"]:
                    probs, attn = fm.predict(m["bundle"], X, with_attention=True)
                    mp = float(probs[0])
                    p = mp
                else:
                    probs = fm.predict(m["bundle"], X, with_attention=False)
                    mp = float(probs[0])
                model_scores.append(self._format_model_score(m, mp))
            if p is None:
                probs, attn = fm.predict(self.bundle, X, with_attention=True)
                p = float(probs[0])
        says_mining = p >= self.thr
        dl = haversine_km(lat, lon, self.reg_lat, self.reg_lon)
        j = int(np.argmin(dl))
        inside = bool(dl[j] <= self.reg_r[j])
        verdict = "no_mining" if not says_mining else ("licensed" if inside else "suspected")
        lease = self.registry.iloc[j]
        return {
            "status": "ok",
            "query": q,
            "site": {"location_id": "new location", "country": None, "lat": round(lat, 5), "lon": round(lon, 5),
                     "distance_km": 0.0, "true_label": None, "seen_in_training": False, "in_registry": False},
            "model": {"family": self.card["family"], "prob_mining": round(p, 4),
                      "says": "mining" if says_mining else "not mining", "threshold": self.thr,
                      "attention": None if attn is None else [round(float(a), 4) for a in attn[0]]},
            "model_scores": model_scores,
            "registry": None if verdict == "no_mining" else {
                "inside": inside, "nearest_lease": str(lease["location_id"]),
                "lease_lat": round(float(lease["latitude"]), 5), "lease_lon": round(float(lease["longitude"]), 5),
                "radius_km": float(lease["lease_radius_km"]), "distance_km": round(float(dl[j]), 2),
            },
            "verdict": verdict,
            "series": {"months": format_month_labels(lf["months"]),
                       "ndvi": [round(float(v), 4) for v in lf["X"][:, 0]],
                       "vh": [round(float(v), 3) for v in lf["X"][:, 1]]},
            "source": lf["source"],
            "gaps_filled": lf["missing"],
        }


def make_handler(state):
    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if self.path.startswith("/api/"):
                sys.stderr.write("[api] " + fmt % args + "\n")

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def end_headers(self):
            if not self.path.startswith("/api/"):
                self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/health":
                return self._json(state.health())
            if path == "/api/examples":
                return self._json(state.examples)
            if path == "/api/registry":
                return self._json(state.registry_points())
            if path.startswith("/api/"):
                return self._json({"error": "not found"}, 404)
            return super().do_GET()

        def do_POST(self):
            if urlparse(self.path).path != "/api/predict":
                return self._json({"error": "not found"}, 404)
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                lat, lon = float(body["lat"]), float(body["lon"])
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    raise ValueError
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                return self._json({"status": "error", "message": "Send {\"lat\": number, \"lon\": number}."}, 400)
            return self._json(state.predict(lat, lon))

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Landing page + model API for the demo.")
    ap.add_argument("--model_dir", type=str, default=None)
    ap.add_argument("--registry", type=str,
                    default=os.path.join(fm.DATA_DIR, "demo_registry", "legal_registry_simulated.csv"))
    ap.add_argument("--illegal", type=str,
                    default=os.path.join(fm.DATA_DIR, "demo_registry", "illegal_demo_sites.csv"))
    ap.add_argument("--snap_km", type=float, default=0.5)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no_live", action="store_true", help="Do not fetch new coordinates from Earth Engine.")
    ap.add_argument("--gee_project", type=str, default=None,
                    help="Google Cloud project for Earth Engine (default: EE_PROJECT env var, then Data/04's project).")
    args = ap.parse_args()

    ensure_comparison_models()
    model_dir = resolve_model_dir(args.model_dir)
    print(f"Loading primary model from {model_dir} (plus comparison models in Model/final_model/)")
    state = DemoState(model_dir, args.registry, args.illegal, args.snap_km,
                      live=not args.no_live, gee_project=args.gee_project)
    if state.live:
        try:
            live_gee.init_ee(args.gee_project)
            print("Earth Engine ready: any coordinate can be scored live.")
        except live_gee.LiveFetchError as e:
            print(f"[Warning] {e}\n          Dataset sites still work; new coordinates will show this message.")
    server = ThreadingHTTPServer((args.host, args.port), partial(make_handler(state), directory=ROOT))
    print(f"\nDemo running at http://{args.host}:{args.port}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

"""
Live time-series for ANY coordinate: pulls the same 12-month Sentinel-2 NDVI and
Sentinel-1 VH series from Google Earth Engine that Data/04 pulled for the dataset,
then applies the same cleaning (Data/05) and derived features (Data/07), so the
result can go straight into the final model.

Kept identical to the dataset pipeline on purpose:
  - window: 2024-01 to 2024-12 (the model was trained on 2024; another year would
    be a different input distribution)
  - NDVI: S2_SR_HARMONIZED, CLOUDY_PIXEL_PERCENTAGE < 60, SCL cloud mask, monthly median
  - VH:   S1_GRD IW, monthly mean VH with VV fallback
  - mean over a 30 m buffer at 10 m scale
  - gaps: NDVI <= 4 missing months, VH <= 2, linear interpolation (both directions);
    more missing months -> the point is not scored, same as a dropped site
  - features: [ndvi, vh, delta_ndvi, delta_vh, roll3_ndvi, roll3_vh]

Results are cached in Data/live_cache.csv, so a point fetched once works again
instantly (and without internet) during a demo.

Earth Engine setup (once per machine):
    pip install earthengine-api
    earthengine authenticate
and a Google Cloud project with the Earth Engine API enabled (pass it with
--gee_project, or set the EE_PROJECT environment variable).
"""
import os
import threading

import numpy as np
import pandas as pd

START_DATE = "2024-01-01"
NUM_MONTHS = 12
SCALE = 10
BUFFER_M = 30
MAX_MISSING = {"ndvi": 4, "vh_backscatter": 2}
ROLL = 3
DEFAULT_PROJECT = "stable-matter-508305-h2"  # same project as Data/04_gee_extract_timeseries.py

_ee = None
_ee_lock = threading.Lock()


class LiveFetchError(RuntimeError):
    """Earth Engine is unavailable (not installed, not authenticated, network, quota)."""


def init_ee(project=None):
    global _ee
    with _ee_lock:
        if _ee is not None:
            return _ee
        try:
            import ee  # noqa: WPS433
        except ImportError as e:
            raise LiveFetchError("earthengine-api is not installed (pip install earthengine-api).") from e
        try:
            ee.Initialize(project=project or os.environ.get("EE_PROJECT") or DEFAULT_PROJECT)
        except Exception as e:  # auth/project problems surface here
            raise LiveFetchError(f"Earth Engine could not start: {e}. Run 'earthengine authenticate' "
                                 "and check the Cloud project.") from e
        _ee = ee
        return ee


def fetch_raw(lat, lon, project=None):
    """One Earth Engine round trip for all 12 months. Returns DataFrame[month, ndvi, vh_backscatter]."""
    ee = init_ee(project)
    geom = ee.Geometry.Point([float(lon), float(lat)]).buffer(BUFFER_M)
    start = ee.Date(START_DATE)

    def mask_s2(img):
        scl = img.select("SCL")
        good = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7)).Or(scl.eq(11))
        return img.updateMask(good)

    def one_month(i):
        m0 = start.advance(i, "month")
        m1 = m0.advance(1, "month")
        s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(m0, m1)
              .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60)).map(mask_s2))
        ndvi = s2.median().normalizedDifference(["B8", "B4"]).rename("ndvi")
        s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterDate(m0, m1)
              .filter(ee.Filter.eq("instrumentMode", "IW")))
        vh = s1.filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")).select("VH").mean()
        vv = s1.filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).select("VV").mean()
        sar = vh.rename("vh_backscatter").unmask(vv.rename("vh_backscatter"))
        stats = ndvi.addBands(sar).reduceRegion(reducer=ee.Reducer.mean(), geometry=geom, scale=SCALE)
        return stats.set("month", m0.format("YYYY-MM"))  # masked month -> value is null

    try:
        rows = ee.List.sequence(0, NUM_MONTHS - 1).map(lambda i: one_month(ee.Number(i))).getInfo()
    except Exception as e:
        raise LiveFetchError(f"Earth Engine request failed: {e}") from e
    df = pd.DataFrame([{"month": r.get("month"), "ndvi": r.get("ndvi"),
                        "vh_backscatter": r.get("vh_backscatter")} for r in rows])
    for c in ("ndvi", "vh_backscatter"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def clean(raw):
    """Data/05 rule. Returns (array (12, 2) or None, info dict)."""
    raw = raw.copy()
    for c in MAX_MISSING:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    missing = {c: int(raw[c].isna().sum()) for c in MAX_MISSING}
    over = [f"{c} missing {missing[c]} of 12 months (max {MAX_MISSING[c]})"
            for c in MAX_MISSING if missing[c] > MAX_MISSING[c]]
    if over:
        return None, {"missing": missing, "reason": "; ".join(over)}
    filled = raw[list(MAX_MISSING)].apply(pd.to_numeric, errors="coerce").astype(float) \
        .interpolate(method="linear", limit_direction="both")
    return filled.to_numpy(dtype=float), {"missing": missing, "reason": ""}


def derive(seq):
    """Data/07 features. seq (12, 2) -> (12, 6) in the dataset's feature order."""
    deltas = np.zeros_like(seq)
    deltas[1:] = seq[1:] - seq[:-1]
    roll = np.zeros_like(seq)
    for t in range(seq.shape[0]):
        roll[t] = seq[max(0, t - ROLL + 1): t + 1].mean(axis=0)
    return np.concatenate([seq, deltas, roll], axis=1)


FEATURE_NAMES = ["ndvi", "vh_backscatter", "delta_ndvi", "delta_vh_backscatter",
                 "roll3_ndvi", "roll3_vh_backscatter"]


class LiveCache:
    """Raw monthly values per (lat, lon) rounded to 5 decimals (~1 m)."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(
            columns=["key", "lat", "lon", "month", "ndvi", "vh_backscatter"])

    @staticmethod
    def key(lat, lon):
        return f"{round(float(lat), 5)},{round(float(lon), 5)}"

    def get(self, lat, lon):
        rows = self.df[self.df["key"] == self.key(lat, lon)]
        return None if rows.empty else rows.sort_values("month")[["month", "ndvi", "vh_backscatter"]].reset_index(drop=True)

    def put(self, lat, lon, raw):
        add = raw.assign(key=self.key(lat, lon), lat=round(float(lat), 5), lon=round(float(lon), 5))
        with self.lock:
            self.df = pd.concat([self.df[self.df["key"] != self.key(lat, lon)], add], ignore_index=True)
            self.df.to_csv(self.path, index=False)


def live_features(lat, lon, cache, project=None):
    """Returns dict: status ok -> X (12, 6) + raw series; status insufficient -> reason."""
    raw = cache.get(lat, lon)
    source = "cache"
    if raw is None:
        raw = fetch_raw(lat, lon, project)
        cache.put(lat, lon, raw)
        source = "earth_engine"
    seq, info = clean(raw)
    out = {"source": source, "months": raw["month"].tolist(), "missing": info["missing"],
           "raw_ndvi": [None if pd.isna(v) else float(v) for v in raw["ndvi"]],
           "raw_vh": [None if pd.isna(v) else float(v) for v in raw["vh_backscatter"]]}
    if seq is None:
        return {**out, "status": "insufficient", "reason": info["reason"]}
    return {**out, "status": "ok", "X": derive(seq)}

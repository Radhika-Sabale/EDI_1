"""
Live time-series for ANY coordinate: pulls the same 12-month Sentinel-2 NDVI and
Sentinel-1 VH series from Google Earth Engine that Data/04 pulled for the dataset,
then applies the same cleaning (Data/05) and derived features (Data/07), so the
result can go straight into the final model.

Kept identical to the dataset pipeline on purpose:
  - window: trailing 12 completed months ending at the month before current month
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
import datetime as _dt
import os
import threading

import numpy as np
import pandas as pd

NUM_MONTHS = 12
SCALE = 10
BUFFER_M = 30
MAX_MISSING = {"ndvi": 4, "vh_backscatter": 2}
ROLL = 3
DEFAULT_PROJECT = "stable-matter-508305-h2"  # same project as Data/04_gee_extract_timeseries.py


def rolling_window(ref_date=None):
    """Return (start_date 'YYYY-MM-01', ['YYYY-MM', ...]) for the 12 months before current month."""
    today = ref_date or _dt.datetime.now(_dt.timezone.utc).date()
    cur_ym = today.year * 12 + (today.month - 1)
    start_ym = cur_ym - NUM_MONTHS
    sy, sm0 = divmod(start_ym, 12)
    start_date = f"{sy:04d}-{sm0 + 1:02d}-01"
    months = [f"{y:04d}-{m0 + 1:02d}" for y, m0 in (divmod(start_ym + i, 12) for i in range(NUM_MONTHS))]
    return start_date, months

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


def fetch_raw(lat, lon, project=None, start_date=None):
    """One Earth Engine round trip for all 12 months. Returns DataFrame[month, ndvi, vh_backscatter]."""
    ee = init_ee(project)
    geom = ee.Geometry.Point([float(lon), float(lat)]).buffer(BUFFER_M)
    start = ee.Date(start_date or rolling_window()[0])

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
    """Raw monthly values per (lat, lon, start_month), coordinates rounded to 5 decimals (~1 m)."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(
            columns=["key", "lat", "lon", "month", "ndvi", "vh_backscatter"])

    @staticmethod
    def key(lat, lon, start_month=""):
        base = f"{round(float(lat), 5)},{round(float(lon), 5)}"
        return f"{base}@{start_month}" if start_month else base

    def get(self, lat, lon, expected_months=None):
        start_month = expected_months[0] if expected_months else ""
        k = self.key(lat, lon, start_month)
        with self.lock:
            rows = self.df[self.df["key"] == k]
        if rows.empty:
            return None
        rows = rows.sort_values("month")[["month", "ndvi", "vh_backscatter"]].reset_index(drop=True)
        if expected_months is not None and rows["month"].astype(str).tolist() != list(expected_months):
            return None
        return rows

    def put(self, lat, lon, raw):
        start_month = str(sorted(raw["month"].astype(str))[0]) if not raw.empty else ""
        k = self.key(lat, lon, start_month)
        add = raw.assign(key=k, lat=round(float(lat), 5), lon=round(float(lon), 5))
        with self.lock:
            self.df = pd.concat([self.df[self.df["key"] != k], add], ignore_index=True)
            self.df.to_csv(self.path, index=False)


def live_features(lat, lon, cache, project=None, ref_date=None):
    """Returns dict: status ok -> X (12, 6) + raw series; status insufficient -> reason."""
    start_date, expected_months = rolling_window(ref_date)
    raw = cache.get(lat, lon, expected_months=expected_months)
    source = "cache"
    if raw is None:
        raw = fetch_raw(lat, lon, project, start_date=start_date)
        cache.put(lat, lon, raw)
        source = "earth_engine"
    seq, info = clean(raw)
    out = {"source": source, "months": raw["month"].tolist(), "missing": info["missing"],
           "raw_ndvi": [None if pd.isna(v) else float(v) for v in raw["ndvi"]],
           "raw_vh": [None if pd.isna(v) else float(v) for v in raw["vh_backscatter"]]}
    if seq is None:
        return {**out, "status": "insufficient", "reason": info["reason"]}
    return {**out, "status": "ok", "X": derive(seq)}

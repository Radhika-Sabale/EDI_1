"""
Data/audit/stage_a_audit.py
---------------------------
Stage A Data Audit Script (Strictly Read-Only on existing Data/ & Model/ files).
Reproduces all audit analyses, integrity checks, frozen test ID export, and `audit_report.md`
for the updated dataset before any model reruns.

Outputs written strictly inside Data/audit/:
  - audit_report.md
  - frozen_test_ids.txt
  - frozen_test_ids.sha256
  - dropped_sites_details.csv
  - spatial_pairs_within_2km.csv
  - batch_attribution.csv
"""

import hashlib
import io
import os
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree

AUDIT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(AUDIT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(DATA_DIR, ".."))
MODEL_DIR = os.path.join(REPO_ROOT, "Model")
ARCHIVE_DIR = os.path.join(MODEL_DIR, "results_provisional_267")

EARTH_RADIUS_KM = 6371.0088
BUFFER_KM = 2.0

# Generous geographic bounding boxes (lat_min, lat_max, lon_min, lon_max) covering national extents
COUNTRY_BOUNDS: Dict[str, Tuple[float, float, float, float]] = {
    "India": (6.4, 35.8, 68.1, 97.5),
    "Brazil": (-33.8, 5.4, -74.0, -34.7),
    "Australia": (-43.7, -9.0, 112.9, 153.7),
    "South Africa": (-35.0, -22.1, 16.4, 33.0),
    "Indonesia": (-11.1, 6.2, 95.0, 141.1),
}


def _df_to_md(df: pd.DataFrame, max_rows: Optional[int] = None) -> str:
    """Formats a DataFrame as a clean GitHub-flavored Markdown table without extra dependencies."""
    if len(df) == 0:
        return "_None._"
    sub = df.head(max_rows) if max_rows is not None else df
    cols = [str(c) for c in sub.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for rec in sub.itertuples(index=False):
        vals = []
        for v in rec:
            if isinstance(v, (float, np.floating)):
                vals.append("" if np.isnan(v) else f"{v:.4f}")
            elif pd.isna(v):
                vals.append("")
            else:
                vals.append(str(v).replace("|", "/"))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def _git_output(args: List[str]) -> Optional[str]:
    try:
        return subprocess.check_output(["git"] + args, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None


# -----------------------------------------------------------------------------
# STEP 1: Verify Archive & Overwrite Risk Scan
# -----------------------------------------------------------------------------
def audit_step1_archive() -> Dict[str, Any]:
    archive_exists = os.path.isdir(ARCHIVE_DIR)
    top_items = sorted(os.listdir(ARCHIVE_DIR)) if archive_exists else []
    n_files = 0
    total_bytes = 0
    if archive_exists:
        for root, _, files in os.walk(ARCHIVE_DIR):
            for fn in files:
                fp = os.path.join(root, fn)
                n_files += 1
                total_bytes += os.path.getsize(fp)

    # Programmatically check overwrite behavior in Model/*.py
    fixed_csv_writers = []
    stage_runners = []
    for fn in sorted(os.listdir(MODEL_DIR)):
        if not fn.endswith(".py") or fn.startswith("test_") or fn.startswith("eval_"):
            continue
        p = os.path.join(MODEL_DIR, fn)
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        if "RESULTS_ROOT" in txt:
            m = re.search(r'RESULTS_ROOT\s*=\s*os\.path\.join\(([^)]+)\)', txt)
            stage_runners.append((fn, m.group(1) if m else "results/<stage>"))
        for m in re.finditer(r'os\.path\.join\(SCRIPT_DIR,\s*"([^"]+\.csv)"\)', txt):
            fixed_csv_writers.append((fn, f"Model/{m.group(1)}"))

    return {
        "archive_exists": archive_exists,
        "top_items": top_items,
        "n_files": n_files,
        "total_bytes": total_bytes,
        "fixed_csv_writers": fixed_csv_writers,
        "stage_runners": stage_runners,
    }


# -----------------------------------------------------------------------------
# STEP 2: Dropped-Site Analysis
# -----------------------------------------------------------------------------
def audit_step2_dropped(loc_df: pd.DataFrame, clean_df: pd.DataFrame, write_csv: bool = True) -> Dict[str, Any]:
    loc = loc_df.copy()
    clean = clean_df.copy()
    loc["location_id"] = loc["location_id"].astype(str)
    clean["location_id"] = clean["location_id"].astype(str)

    merged = clean.merge(loc, on="location_id", how="outer", indicator=True)
    unmatched = merged[merged["_merge"] != "both"]

    j = merged[merged["_merge"] == "both"].copy()
    j["action_str"] = j["action"].astype(str)
    j["is_dropped"] = j["action_str"] == "DROPPED"
    j["status"] = np.where(j["is_dropped"], "dropped", "kept")
    j["action_cat"] = np.where(
        j["action_str"] == "DROPPED",
        "dropped",
        np.where(j["action_str"] == "COMPLETE", "complete", "interpolated"),
    )
    j["label_name"] = np.where(j["label"] == 1, "mining (1)", "non-mining (0)")
    j["lc_display"] = np.where(
        j["label"] == 1,
        "mining (N/A)",
        j["land_cover_class"].fillna("missing_lc").astype(str),
    )

    def _drop_table(group_col: str) -> pd.DataFrame:
        rows = []
        for grp, sub in j.groupby(group_col, dropna=False):
            tot = len(sub)
            drp = int(sub["is_dropped"].sum())
            kpt = tot - drp
            rows.append({
                group_col: grp,
                "total": tot,
                "kept": kpt,
                "dropped": drp,
                "drop_rate_pct": (100.0 * drp / tot) if tot else np.nan,
            })
        return pd.DataFrame(rows).sort_values("drop_rate_pct", ascending=False).reset_index(drop=True)

    by_label = _drop_table("label_name")
    by_country = _drop_table("country")
    by_lc = _drop_table("lc_display")

    # 2x2 Chi-square test: label x [kept, dropped]
    cont = pd.crosstab(j["label"], j["status"])[["kept", "dropped"]]
    chi2, p_val, dof, _ = chi2_contingency(cont.values)
    r_mine = float(j.loc[j["label"] == 1, "is_dropped"].mean() * 100.0)
    r_non = float(j.loc[j["label"] == 0, "is_dropped"].mean() * 100.0)

    # Drop reasons summary + detailed per-site breakdown
    dropped_df = j[j["is_dropped"]].copy().sort_values(["label", "country", "location_id"])
    dropped_df["reason_str"] = dropped_df["reason"].fillna("").astype(str)
    reason_summary = (
        dropped_df.groupby(["reason_str", "label_name"], as_index=False)
        .agg(count=("location_id", "count"))
        .sort_values(["count", "reason_str"], ascending=[False, True])
        .reset_index(drop=True)
    )
    dropped_details = dropped_df[
        ["location_id", "label", "country", "land_cover_class", "missing_ndvi", "missing_vh", "reason_str"]
    ].rename(columns={"reason_str": "reason"})
    if write_csv:
        dropped_details.to_csv(os.path.join(AUDIT_DIR, "dropped_sites_details.csv"), index=False)

    # Missing NDVI months before interpolation (kept sites, by label)
    kept_df = j[~j["is_dropped"]].copy()
    miss_stats_rows = []
    for lbl_name, sub in kept_df.groupby("label_name"):
        v = sub["missing_ndvi"].astype(float)
        miss_stats_rows.append({
            "label_name": lbl_name,
            "n_kept": len(v),
            "mean": float(v.mean()),
            "std": float(v.std()),
            "median": float(v.median()),
            "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)),
            "min": int(v.min()),
            "max": int(v.max()),
        })
    miss_stats_df = pd.DataFrame(miss_stats_rows)

    miss_dist_df = pd.crosstab(kept_df["label_name"], kept_df["missing_ndvi"]).reset_index()

    # Complete / interpolated / dropped by label and by country
    action_by_label = pd.crosstab(j["label_name"], j["action_cat"])[["complete", "interpolated", "dropped"]].reset_index()
    action_by_country = pd.crosstab(j["country"], j["action_cat"])[["complete", "interpolated", "dropped"]].reset_index()

    return {
        "joined": j,
        "unmatched_count": len(unmatched),
        "by_label": by_label,
        "by_country": by_country,
        "by_lc": by_lc,
        "chi2": float(chi2),
        "p_val": float(p_val),
        "dof": int(dof),
        "mining_drop_pct": r_mine,
        "nonmining_drop_pct": r_non,
        "reason_summary": reason_summary,
        "dropped_details": dropped_details,
        "miss_stats": miss_stats_df,
        "miss_dist": miss_dist_df,
        "action_by_label": action_by_label,
        "action_by_country": action_by_country,
    }


# -----------------------------------------------------------------------------
# STEP 3: Dataset Composition (856 Kept) & Git Batch Attribution
# -----------------------------------------------------------------------------
def audit_step3_composition(kept_df: pd.DataFrame, loc_df: pd.DataFrame, write_csv: bool = True) -> Dict[str, Any]:
    kept_lids = set(kept_df["location_id"].astype(str))
    n_kept = len(kept_df)
    n_mine = int((kept_df["label"] == 1).sum())
    n_non = n_kept - n_mine

    per_country_rows = []
    for c, sub in kept_df.groupby("country"):
        nm = int((sub["label"] == 1).sum())
        nn = len(sub) - nm
        per_country_rows.append({
            "country": c,
            "total_kept": len(sub),
            "mining": nm,
            "non_mining": nn,
            "mining_pct": 100.0 * nm / len(sub),
        })
    per_country_df = pd.DataFrame(per_country_rows).sort_values("total_kept", ascending=False).reset_index(drop=True)

    # Country x land_cover_class per label
    kept_non = kept_df[kept_df["label"] == 0].copy()
    kept_non["lc"] = kept_non["land_cover_class"].fillna("missing_lc").astype(str)
    country_lc_neg = pd.crosstab(kept_non["country"], kept_non["lc"], margins=True).reset_index()

    kept_pos = kept_df[kept_df["label"] == 1].copy()
    kept_pos["lc"] = kept_pos["land_cover_class"].fillna("(empty/NaN by design)").astype(str)
    country_lc_pos = pd.crosstab(kept_pos["country"], kept_pos["lc"], margins=True).reset_index()

    # Check batch/source column & git history attribution
    has_batch_col = any(c.lower() in ("batch", "source", "subset") for c in loc_df.columns)
    log_raw = _git_output(["log", "--reverse", "--format=%H|%an|%ae|%ad|%s", "--", "Data/input_locations.csv"])
    git_commits_info = []
    first_seen_id: Dict[str, Tuple[str, str, str]] = {}
    first_seen_coord: Dict[Tuple[float, float, int], Tuple[str, str, str]] = {}
    coord_changes_across_commits: List[Dict[str, Any]] = []
    prev_coords_by_id: Dict[str, Tuple[float, float, int, str]] = {}

    if log_raw:
        for line in [l for l in log_raw.strip().splitlines() if l.strip()]:
            chash, author, email, date_s, msg = line.split("|", 4)
            csv_txt = _git_output(["show", f"{chash}:Data/input_locations.csv"])
            if csv_txt is None:
                continue
            cdf = pd.read_csv(io.StringIO(csv_txt))
            cdf["location_id"] = cdf["location_id"].astype(str)
            short_tag = f"{chash[:7]} ({author})"

            new_by_id = 0
            new_by_coord = 0
            reused_id_diff_coord = 0
            for row in cdf.itertuples():
                lid = str(row.location_id)
                lat_r = round(float(row.latitude), 6)
                lon_r = round(float(row.longitude), 6)
                lbl = int(row.label)
                ckey = (lat_r, lon_r, lbl)

                if lid not in first_seen_id:
                    first_seen_id[lid] = (chash[:7], author, msg)
                    new_by_id += 1
                else:
                    p_lat, p_lon, p_lbl, p_tag = prev_coords_by_id[lid]
                    if (p_lat, p_lon, p_lbl) != ckey:
                        reused_id_diff_coord += 1
                        if len(coord_changes_across_commits) < 20:
                            coord_changes_across_commits.append({
                                "location_id": lid,
                                "prev_commit": p_tag,
                                "curr_commit": chash[:7],
                                "prev_coord": f"({p_lat}, {p_lon}, y={p_lbl})",
                                "curr_coord": f"({lat_r}, {lon_r}, y={lbl})",
                            })
                prev_coords_by_id[lid] = (lat_r, lon_r, lbl, chash[:7])

                if ckey not in first_seen_coord:
                    first_seen_coord[ckey] = (chash[:7], author, msg)
                    new_by_coord += 1

            git_commits_info.append({
                "commit": chash[:7],
                "author": author,
                "date": date_s,
                "message": msg,
                "total_rows": len(cdf),
                "new_location_ids": new_by_id,
                "new_unique_coords": new_by_coord,
                "existing_id_changed_coord": reused_id_diff_coord,
            })

    # Attribute each of the 856 kept sites by BOTH location_id first appearance AND coordinate first appearance
    batch_rows = []
    for row in kept_df.itertuples():
        lid = str(row.location_id)
        ckey = (round(float(row.latitude), 6), round(float(row.longitude), 6), int(row.label))
        c_id, a_id, _ = first_seen_id.get(lid, ("unknown", "unknown", ""))
        c_co, a_co, _ = first_seen_coord.get(ckey, ("unknown", "unknown", ""))
        batch_rows.append({
            "location_id": lid,
            "label": int(row.label),
            "country": str(row.country),
            "land_cover_class": "" if pd.isna(row.land_cover_class) else str(row.land_cover_class),
            "batch_by_id_commit": f"{c_id} ({a_id})",
            "batch_by_coord_commit": f"{c_co} ({a_co})",
        })
    batch_df = pd.DataFrame(batch_rows)
    if write_csv:
        batch_df.to_csv(os.path.join(AUDIT_DIR, "batch_attribution.csv"), index=False)

    # Summary by coordinate-first-appearance commit (true provenance if IDs were renumbered!)
    batch_summary_coord = (
        batch_df.groupby(["batch_by_coord_commit", "country"], as_index=False)
        .agg(
            kept_sites=("location_id", "count"),
            mining=("label", lambda s: int((s == 1).sum())),
            non_mining=("label", lambda s: int((s == 0).sum())),
        )
    )
    batch_totals_coord = (
        batch_df.groupby("batch_by_coord_commit", as_index=False)
        .agg(
            kept_sites=("location_id", "count"),
            mining=("label", lambda s: int((s == 1).sum())),
            non_mining=("label", lambda s: int((s == 0).sum())),
        )
    )
    batch_totals_id = (
        batch_df.groupby("batch_by_id_commit", as_index=False)
        .agg(
            kept_sites=("location_id", "count"),
            mining=("label", lambda s: int((s == 1).sum())),
            non_mining=("label", lambda s: int((s == 0).sum())),
        )
    )

    return {
        "n_kept": n_kept,
        "n_mining": n_mine,
        "n_nonmining": n_non,
        "per_country": per_country_df,
        "country_lc_neg": country_lc_neg,
        "country_lc_pos": country_lc_pos,
        "has_batch_col": has_batch_col,
        "git_commits": pd.DataFrame(git_commits_info),
        "coord_changes_sample": pd.DataFrame(coord_changes_across_commits),
        "batch_totals_coord": batch_totals_coord,
        "batch_totals_id": batch_totals_id,
        "batch_by_coord_country": batch_summary_coord,
        "n_kept_matching_lids": len(kept_lids),
    }


# -----------------------------------------------------------------------------
# STEP 4: Integrity, Duplicates, 2km Spatial Pairs & Country Bounds
# -----------------------------------------------------------------------------
def audit_step4_integrity(
    loc_df: pd.DataFrame,
    ts_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    kept_ids_set: set,
    train_ids_set: set,
    test_ids_set: set,
    write_csv: bool = True,
) -> Dict[str, Any]:
    file_checks = []
    for name, df_obj, id_col in [
        ("Data/input_locations.csv", loc_df, "location_id"),
        ("Data/cleaning_report.csv", clean_df, "location_id"),
    ]:
        s = df_obj[id_col].astype(str)
        file_checks.append({
            "file": name,
            "rows": len(df_obj),
            "unique_location_ids": int(s.nunique()),
            "duplicate_location_ids": int(s.duplicated().sum()),
        })

    # Optional separate CSVs (mining_sites.csv / negative_sites.csv)
    cross_file_clashes = []
    loc_coord_map = {
        str(r.location_id): (round(float(r.latitude), 6), round(float(r.longitude), 6), int(r.label))
        for r in loc_df.itertuples()
    }
    for fname in ("mining_sites.csv", "negative_sites.csv"):
        fpath = os.path.join(DATA_DIR, fname)
        if os.path.exists(fpath):
            sub_df = pd.read_csv(fpath)
            s = sub_df["location_id"].astype(str)
            file_checks.append({
                "file": f"Data/{fname}",
                "rows": len(sub_df),
                "unique_location_ids": int(s.nunique()),
                "duplicate_location_ids": int(s.duplicated().sum()),
            })
            for r in sub_df.itertuples():
                lid = str(r.location_id)
                cur = (round(float(r.latitude), 6), round(float(r.longitude), 6), int(r.label))
                if lid in loc_coord_map and loc_coord_map[lid] != cur:
                    cross_file_clashes.append({
                        "file": f"Data/{fname}",
                        "location_id": lid,
                        "file_coord": str(cur),
                        "input_locations_coord": str(loc_coord_map[lid]),
                    })

    # timeseries_data.csv & NPZ checks
    file_checks.append({
        "file": "Data/timeseries_data.csv (location_id, year_month)",
        "rows": len(ts_df),
        "unique_location_ids": int(ts_df["location_id"].astype(str).nunique()),
        "duplicate_location_ids": int(ts_df.duplicated(["location_id", "year_month"]).sum()),
    })
    for npz_name, keys_id in [
        ("Data/cleaned_sequences.npz", ["location_ids"]),
        ("Data/features_sequences.npz", ["location_ids"]),
        ("Data/train_test_split.npz", ["ids_train", "ids_test"]),
    ]:
        z = np.load(os.path.join(REPO_ROOT, npz_name), allow_pickle=True)
        ids_all = np.concatenate([z[k].astype(str) for k in keys_id])
        file_checks.append({
            "file": npz_name,
            "rows": len(ids_all),
            "unique_location_ids": int(len(set(ids_all))),
            "duplicate_location_ids": int(len(ids_all) - len(set(ids_all))),
        })

    # Spatial BallTree haversine pairs within 2.0 km across all 1,000 sites in input_locations.csv
    coords_rad = np.radians(loc_df[["latitude", "longitude"]].to_numpy(dtype=float))
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = BUFFER_KM / EARTH_RADIUS_KM
    neigh_ind, neigh_dist = tree.query_radius(coords_rad, r=radius_rad, return_distance=True)

    lids = loc_df["location_id"].astype(str).values
    labels = loc_df["label"].astype(int).values
    countries = loc_df["country"].astype(str).values

    def _split_tag(lid: str) -> str:
        if lid in train_ids_set:
            return "train"
        if lid in test_ids_set:
            return "test"
        return "dropped"

    pair_rows = []
    n_loc = len(loc_df)
    for i in range(n_loc):
        for j_idx, d_rad in zip(neigh_ind[i], neigh_dist[i]):
            if j_idx <= i:
                continue
            dist_km = float(d_rad * EARTH_RADIUS_KM)
            la, lb = int(labels[i]), int(labels[j_idx])
            ida, idb = lids[i], lids[j_idx]
            sa, sb = _split_tag(ida), _split_tag(idb)
            kept_both = (ida in kept_ids_set) and (idb in kept_ids_set)
            cross_class = (la != lb)
            cross_split = {sa, sb} == {"train", "test"}
            pair_rows.append({
                "id_a": ida,
                "id_b": idb,
                "label_a": la,
                "label_b": lb,
                "country_a": countries[i],
                "country_b": countries[j_idx],
                "status_a": sa,
                "status_b": sb,
                "both_kept_856": kept_both,
                "cross_class_mine_vs_nonmine": cross_class,
                "cross_train_test_split": cross_split,
                "distance_km": dist_km,
            })

    pairs_df = pd.DataFrame(pair_rows)
    if len(pairs_df) > 0:
        pairs_df = pairs_df.sort_values("distance_km", ascending=True).reset_index(drop=True)
    if write_csv:
        pairs_df.to_csv(os.path.join(AUDIT_DIR, "spatial_pairs_within_2km.csv"), index=False)

    # Exact minimum distance from every negative site to nearest mining site (both all 1,000 and kept 856)
    def _min_neg_to_mine_km(sub_mask: np.ndarray) -> Tuple[float, int]:
        m_mask = sub_mask & (labels == 1)
        n_mask = sub_mask & (labels == 0)
        if not m_mask.any() or not n_mask.any():
            return np.nan, 0
        m_tree = BallTree(coords_rad[m_mask], metric="haversine")
        dists, _ = m_tree.query(coords_rad[n_mask], k=1)
        dists_km = dists.ravel() * EARTH_RADIUS_KM
        return float(np.min(dists_km)), int(np.sum(dists_km <= BUFFER_KM))

    all_kept_mask = np.array([lid in kept_ids_set for lid in lids], dtype=bool)
    min_all_km, n_viol_all = _min_neg_to_mine_km(np.ones(n_loc, dtype=bool))
    min_kept_km, n_viol_kept = _min_neg_to_mine_km(all_kept_mask)

    # Plausible country bounds check
    bounds_violations = []
    bounds_summary = []
    for c, grp in loc_df.groupby("country"):
        c_str = str(c)
        lat_min, lat_max = float(grp["latitude"].min()), float(grp["latitude"].max())
        lon_min, lon_max = float(grp["longitude"].min()), float(grp["longitude"].max())
        bbox = COUNTRY_BOUNDS.get(c_str)
        n_out = 0
        if bbox is not None:
            b_lat_min, b_lat_max, b_lon_min, b_lon_max = bbox
            out_m = (
                (grp["latitude"] < b_lat_min)
                | (grp["latitude"] > b_lat_max)
                | (grp["longitude"] < b_lon_min)
                | (grp["longitude"] > b_lon_max)
            )
            n_out = int(out_m.sum())
            for r in grp[out_m].itertuples():
                bounds_violations.append({
                    "location_id": str(r.location_id),
                    "country": c_str,
                    "label": int(r.label),
                    "latitude": float(r.latitude),
                    "longitude": float(r.longitude),
                    "expected_bounds": str(bbox),
                    "kept_in_856": str(r.location_id) in kept_ids_set,
                })
        bounds_summary.append({
            "country": c_str,
            "n_sites": len(grp),
            "obs_lat_min": lat_min,
            "obs_lat_max": lat_max,
            "obs_lon_min": lon_min,
            "obs_lon_max": lon_max,
            "expected_bbox": str(bbox) if bbox else "UNLISTED",
            "outside_bbox": n_out,
        })

    return {
        "file_checks": pd.DataFrame(file_checks),
        "cross_file_clashes": pd.DataFrame(cross_file_clashes),
        "pairs_2km": pairs_df,
        "min_neg_to_mine_all_km": min_all_km,
        "n_neg_within_2km_mine_all": n_viol_all,
        "min_neg_to_mine_kept_km": min_kept_km,
        "n_neg_within_2km_mine_kept": n_viol_kept,
        "bounds_summary": pd.DataFrame(bounds_summary),
        "bounds_violations": pd.DataFrame(bounds_violations),
    }


# -----------------------------------------------------------------------------
# STEP 5 & 6: Split Audit & Frozen Test ID Export
# -----------------------------------------------------------------------------
def audit_step5_and_6_split(
    kept_df: pd.DataFrame,
    feat_npz_path: str,
    split_npz_path: str,
    scaler_npz_path: str,
    pairs_2km_df: pd.DataFrame,
    write_frozen: bool = True,
) -> Dict[str, Any]:
    feat = np.load(feat_npz_path, allow_pickle=True)
    split = np.load(split_npz_path, allow_pickle=True)
    scaler_npz = np.load(scaler_npz_path, allow_pickle=True) if os.path.exists(scaler_npz_path) else None

    feat_ids = [str(x) for x in feat["location_ids"]]
    tr_ids = [str(x) for x in split["ids_train"]]
    te_ids = [str(x) for x in split["ids_test"]]

    overlap = sorted(set(tr_ids) & set(te_ids))
    union_matches_feat = (set(tr_ids) | set(te_ids)) == set(feat_ids)
    tr_y = split["y_train"].astype(int)
    te_y = split["y_test"].astype(int)

    # Country + label mix in train vs test
    kept_meta = kept_df.set_index("location_id")
    tr_set, te_set = set(tr_ids), set(te_ids)
    mix_rows = []
    for c in sorted(kept_meta["country"].unique()):
        c_df = kept_meta[kept_meta["country"] == c]
        c_tr = c_df.loc[c_df.index.isin(tr_set)]
        c_te = c_df.loc[c_df.index.isin(te_set)]
        mix_rows.append({
            "country": c,
            "train_total": len(c_tr),
            "train_mining": int((c_tr["label"] == 1).sum()),
            "train_nonmining": int((c_tr["label"] == 0).sum()),
            "test_total": len(c_te),
            "test_mining": int((c_te["label"] == 1).sum()),
            "test_nonmining": int((c_te["label"] == 0).sum()),
            "test_fraction": len(c_te) / max(1, len(c_df)),
        })
    mix_df = pd.DataFrame(mix_rows)

    # Spatial leakage across train/test within 2 km
    if len(pairs_2km_df) > 0:
        tt_leak = pairs_2km_df[pairs_2km_df["cross_train_test_split"]].copy()
    else:
        tt_leak = pd.DataFrame()

    # Forensics: test reproducing Data/08_train_test_split.py (`test_size=0.2, random_state=42, stratify=country_label`)
    y_feat = feat["y"].astype(int)
    c_feat = np.array([str(kept_meta.loc[lid, "country"]) for lid in feat_ids])
    strat_key = np.array([f"{c}_{l}" for c, l in zip(c_feat, y_feat)])
    idx_all = np.arange(len(feat_ids))
    rep_tr, rep_te = train_test_split(idx_all, test_size=0.2, random_state=42, stratify=strat_key)
    rep_tr_ids = [feat_ids[i] for i in rep_tr]
    rep_te_ids = [feat_ids[i] for i in rep_te]

    matches_08_exact_order = (rep_tr_ids == tr_ids) and (rep_te_ids == te_ids)
    matches_08_exact_set = (set(rep_tr_ids) == tr_set) and (set(rep_te_ids) == te_set)

    # Check if scaler_params.npz matches X_train (unscaled features_sequences.npz[rep_tr])
    scaler_matches_train = False
    if scaler_npz is not None:
        X_unscaled_tr = feat["X"][rep_tr].reshape(-1, feat["X"].shape[2])
        obs_mean = X_unscaled_tr.mean(axis=0)
        scaler_matches_train = bool(np.allclose(obs_mean, scaler_npz["mean"], atol=1e-4))

    # Inspect Data/08_train_test_split.py script lines to check provenance note
    p08 = os.path.join(DATA_DIR, "08_train_test_split.py")
    p08_uses_mining_sites_csv = False
    if os.path.exists(p08):
        with open(p08, "r", encoding="utf-8", errors="ignore") as f:
            t08 = f.read()
        p08_uses_mining_sites_csv = ("mining_sites.csv" in t08)

    # STEP 6: Write frozen_test_ids.txt and frozen_test_ids.sha256
    frozen_path = os.path.join(AUDIT_DIR, "frozen_test_ids.txt")
    if write_frozen or not os.path.exists(frozen_path):
        with open(frozen_path, "w", encoding="utf-8", newline="\n") as f:
            for lid in te_ids:
                f.write(f"{lid}\n")

        h = hashlib.sha256()
        with open(frozen_path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        digest = h.hexdigest()

        sha_path = os.path.join(AUDIT_DIR, "frozen_test_ids.sha256")
        with open(sha_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"{digest}  frozen_test_ids.txt\n")
    else:
        h = hashlib.sha256()
        with open(frozen_path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        digest = h.hexdigest()

    # Verify parsing rule matching Model/eval_protocol.py load_dataset()
    with open(frozen_path, "r", encoding="utf-8") as f:
        parsed_excl = {line.strip() for line in f if line.strip() and not line.startswith("#")}
    remaining_after_excl = [lid for lid in feat_ids if lid not in parsed_excl]
    excl_matches_train_exactly = (set(remaining_after_excl) == tr_set) and (len(parsed_excl) == len(te_ids))

    return {
        "n_train": len(tr_ids),
        "n_test": len(te_ids),
        "overlap": overlap,
        "union_matches_feat": union_matches_feat,
        "train_mining": int(tr_y.sum()),
        "train_nonmining": int((tr_y == 0).sum()),
        "test_mining": int(te_y.sum()),
        "test_nonmining": int((te_y == 0).sum()),
        "mix_df": mix_df,
        "train_test_2km_leakage": tt_leak,
        "matches_08_exact_order": matches_08_exact_order,
        "matches_08_exact_set": matches_08_exact_set,
        "scaler_matches_train": scaler_matches_train,
        "p08_uses_mining_sites_csv": p08_uses_mining_sites_csv,
        "frozen_path": frozen_path,
        "sha256": digest,
        "excl_matches_train_exactly": excl_matches_train_exactly,
    }


# -----------------------------------------------------------------------------
# STEP 7: Report Assembly
# -----------------------------------------------------------------------------
def build_issues_list(
    s1: Dict[str, Any],
    s2: Dict[str, Any],
    s3: Dict[str, Any],
    s4: Dict[str, Any],
    s5: Dict[str, Any],
) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []

    # 1. Dropped-rate differential
    if s2["p_val"] < 0.05:
        issues.append({
            "severity": "HIGH",
            "issue": (
                f"Differential site drop rate by class (chi2={s2['chi2']:.2f}, p={s2['p_val']:.4g}): "
                f"mining={s2['mining_drop_pct']:.1f}% vs non-mining={s2['nonmining_drop_pct']:.1f}%."
            ),
            "action": (
                "Report the drop-rate difference and regional concentration (Indonesia 50.0% mostly NDVI clouds, "
                "Australia 25.0% and Brazil 17.3% mostly VH gaps; India 0.0%) in the paper, and consider replacing "
                "dropped sites via 06_replace_zero_coverage_sites.py (after syncing mining/negative CSVs) if balance matters."
            ),
        })

    # 2. Mining vs Non-mining <= 2 km violations
    n_cc_kept = int(s4["n_neg_within_2km_mine_kept"])
    n_cc_all = int(s4["n_neg_within_2km_mine_all"])
    if n_cc_kept > 0 or n_cc_all > 0:
        issues.append({
            "severity": "HIGH",
            "issue": (
                f"{n_cc_all} raw negative site(s) ({n_cc_kept} in the kept set) lie <= 2.0 km from a "
                f"mining site (min distance kept={s4['min_neg_to_mine_kept_km']:.3f} km), violating the original 2 km exclusion buffer."
            ),
            "action": (
                "Drop or replace any negative site within 2.0 km of a mining site before final training/publication, "
                "and re-verify the 2 km buffer across batches when merging teammates' files."
            ),
        })

    # 3. Train/test spatial leakage within 2 km
    n_tt_leak = len(s5["train_test_2km_leakage"])
    if n_tt_leak > 0:
        issues.append({
            "severity": "HIGH",
            "issue": f"{n_tt_leak} site pair(s) within 2.0 km cross the existing 684/172 train/test split (spatial leakage).",
            "action": (
                "Either drop one site from each close duplicate pair or use spatial/cluster-grouped splitting so "
                "near-identical coordinates (< 2 km) never appear on opposite sides of train vs test (and CV folds)."
            ),
        })

    # 4. Same-class clusters within 2 km
    pairs_2km = s4["pairs_2km"]
    if len(pairs_2km) > 0:
        kept_pairs = pairs_2km[pairs_2km["both_kept_856"]]
        same_cls_kept = kept_pairs[~kept_pairs["cross_class_mine_vs_nonmine"]]
        if len(same_cls_kept) > 0:
            issues.append({
                "severity": "MEDIUM",
                "issue": f"{len(same_cls_kept)} kept same-class pair(s) lie within 2.0 km of each other ({len(pairs_2km)} pairs across all 1,000 raw sites).",
                "action": (
                    "Inspect exact/near-duplicate clusters (e.g., adjacent mining polygons or overlapping random samples) "
                    "and deduplicate or group-split them to avoid inflated CV scores."
                ),
            })

    # 5. Out-of-sync separate CSVs + ID renumbering across commits
    clashes_n = len(s4["cross_file_clashes"])
    reused_changes = int(s3["git_commits"]["existing_id_changed_coord"].sum()) if len(s3["git_commits"]) else 0
    m_rows = len(pd.read_csv(os.path.join(DATA_DIR, "mining_sites.csv"))) if os.path.exists(os.path.join(DATA_DIR, "mining_sites.csv")) else 0
    n_rows = len(pd.read_csv(os.path.join(DATA_DIR, "negative_sites.csv"))) if os.path.exists(os.path.join(DATA_DIR, "negative_sites.csv")) else 0
    stale_separate = (m_rows + n_rows) != len(pd.read_csv(os.path.join(DATA_DIR, "input_locations.csv")))
    if clashes_n > 0 or reused_changes > 0 or stale_separate:
        issues.append({
            "severity": "MEDIUM",
            "issue": (
                f"Data/mining_sites.csv ({m_rows} rows) and Data/negative_sites.csv ({n_rows} rows) are out of sync "
                f"with Data/input_locations.csv (1000 rows), missing 400 locations from commit 1058464 "
                f"(ID clashes={clashes_n}, commit coord reassignments={reused_changes})."
            ),
            "action": (
                "Do not run Data/03_combine_locations.py, Data/06_replace_zero_coverage_sites.py, or "
                "Data/08_train_test_split.py directly as-is (400 sites would get 'UNKNOWN' country in 08 or be lost in 03) "
                "until mining_sites.csv/negative_sites.csv are updated to match input_locations.csv."
            ),
        })

    # 6. Country bounding-box violations
    if len(s4["bounds_violations"]) > 0:
        issues.append({
            "severity": "MEDIUM",
            "issue": f"{len(s4['bounds_violations'])} site(s) fall outside expected national bounding boxes.",
            "action": "Inspect flagged coordinates and fix or remove mislabeled country entries.",
        })

    # 7. Kept dataset below 1000 provisional threshold
    if s3["n_kept"] < 1000:
        issues.append({
            "severity": "LOW",
            "issue": f"Kept dataset has {s3['n_kept']} sites (< 1,000 target due to 144 VH-gap drops), so Stage 5-7 outputs remain labeled provisional.",
            "action": "If desired, run Data/06_replace_zero_coverage_sites.py -> 04 -> 05 -> 07 (with synced mining/negative CSVs) to push kept sites above 1,000.",
        })

    # 8. Legacy Model/02-05 CSV overwrite hazard
    issues.append({
        "severity": "INFO",
        "issue": "Legacy scripts Model/02-05 overwrite fixed top-level Model/*.csv paths (already archived to Model/results_provisional_267/); Stages 1-7 use timestamped folders unless --run_name collides.",
        "action": "Keep Model/results_provisional_267/ untouched and pass --exclude_ids_file Data/audit/frozen_test_ids.txt in all Stages 1-7 dev runs if freezing the test set.",
    })

    return issues


def run_audit_checks(write_outputs: bool = True) -> Dict[str, Any]:
    os.makedirs(AUDIT_DIR, exist_ok=True)

    loc_df = pd.read_csv(os.path.join(DATA_DIR, "input_locations.csv"))
    clean_df = pd.read_csv(os.path.join(DATA_DIR, "cleaning_report.csv"))
    ts_df = pd.read_csv(os.path.join(DATA_DIR, "timeseries_data.csv"))
    feat_path = os.path.join(DATA_DIR, "features_sequences.npz")
    split_path = os.path.join(DATA_DIR, "train_test_split.npz")
    scaler_path = os.path.join(DATA_DIR, "scaler_params.npz")

    feat_npz = np.load(feat_path, allow_pickle=True)
    feat_lids_set = set(feat_npz["location_ids"].astype(str))

    s1 = audit_step1_archive()
    s2 = audit_step2_dropped(loc_df, clean_df, write_csv=write_outputs)
    kept_df = s2["joined"][s2["joined"]["location_id"].astype(str).isin(feat_lids_set)].copy()
    kept_ids_set = set(kept_df["location_id"].astype(str))

    split_npz = np.load(split_path, allow_pickle=True)
    tr_ids_set = set(split_npz["ids_train"].astype(str))
    te_ids_set = set(split_npz["ids_test"].astype(str))

    s3 = audit_step3_composition(kept_df, loc_df, write_csv=write_outputs)
    s4 = audit_step4_integrity(loc_df, ts_df, clean_df, kept_ids_set, tr_ids_set, te_ids_set, write_csv=write_outputs)
    s5 = audit_step5_and_6_split(kept_df, feat_path, split_path, scaler_path, s4["pairs_2km"], write_frozen=write_outputs)
    issues = build_issues_list(s1, s2, s3, s4, s5)
    return {
        "loc_df": loc_df,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "s4": s4,
        "s5": s5,
        "issues": issues,
    }


def main() -> None:
    res = run_audit_checks(write_outputs=True)
    loc_df = res["loc_df"]
    s1, s2, s3, s4, s5, issues = res["s1"], res["s2"], res["s3"], res["s4"], res["s5"], res["issues"]

    # Write comprehensive Markdown audit report
    lines: List[str] = []
    a = lines.append
    a("# Stage A Data Audit Report\n")
    a("- Generated by: `Data/audit/stage_a_audit.py` (strictly read-only on `Data/` source files)")
    a(f"- Total locations in `input_locations.csv`: **{len(loc_df)}** | Kept in `features_sequences.npz`: **{s3['n_kept']}** | Dropped: **{len(s2['dropped_details'])}**\n")

    a("## Step 1: Old Results Archive (`Model/results_provisional_267/`)\n")
    a(f"- Archive exists: `{s1['archive_exists']}` | Items at archive root: `{s1['top_items']}`")
    a(f"- Total archived files: **{s1['n_files']}** ({s1['total_bytes'] / (1024*1024):.2f} MB)")
    a("- Overwrite analysis:")
    a("  - Legacy scripts (`Model/02_multiseed_evaluation.py` through `Model/05_seed_ensemble.py`) overwrite fixed top-level `Model/*.csv` filenames (`multiseed_results.csv`, `handcrafted_results.csv`, etc.).")
    a("  - Stage 1–7 runners (`Model/06`–`Model/12`) write into new timestamped `Model/results/stageX/<run_id>/` subfolders by default, so old folders are not overwritten unless `--run_name` reuses an existing name or a follow-up subcommand defaults to the newest run folder.\n")

    a("## Step 2: Dropped-Site Analysis\n")
    a(f"- `cleaning_report.csv` vs `input_locations.csv` unmatched IDs: **{s2['unmatched_count']}**\n")
    a("### 2.1 Kept vs Dropped by Label\n")
    a(_df_to_md(s2["by_label"]) + "\n")
    a(
        f"- **Chi-square test (label vs dropped):** chi2 = `{s2['chi2']:.4f}`, dof = `{s2['dof']}`, "
        f"p = `{s2['p_val']:.6g}` | Mining drop rate = **{s2['mining_drop_pct']:.2f}%** vs Non-mining drop rate = **{s2['nonmining_drop_pct']:.2f}%** "
        f"({'statistically significant difference at alpha=0.05' if s2['p_val'] < 0.05 else 'not statistically significant at alpha=0.05'}).\n"
    )
    a("### 2.2 Kept vs Dropped by Country\n")
    a(_df_to_md(s2["by_country"]) + "\n")
    a("### 2.3 Kept vs Dropped by Land-Cover Class\n")
    a(_df_to_md(s2["by_lc"]) + "\n")
    a("### 2.4 Drop Reasons Summary\n")
    a(_df_to_md(s2["reason_summary"]) + "\n")
    a("### 2.5 Missing NDVI Months Before Interpolation (Kept Sites, Split by Label)\n")
    a(_df_to_md(s2["miss_stats"]) + "\n")
    a("Exact distribution of `missing_ndvi` counts (kept sites):\n")
    a(_df_to_md(s2["miss_dist"]) + "\n")
    a("### 2.6 Complete / Interpolated / Dropped Counts\n")
    a("By label:\n\n" + _df_to_md(s2["action_by_label"]) + "\n")
    a("By country:\n\n" + _df_to_md(s2["action_by_country"]) + "\n")
    a("### 2.7 All Dropped Sites & Reasons (144 rows, also saved in `dropped_sites_details.csv`)\n")
    a(_df_to_md(s2["dropped_details"]) + "\n")

    a("## Step 3: Dataset Composition (856 Kept Sites)\n")
    a(f"- Overall class balance: **{s3['n_mining']} mining ({100*s3['n_mining']/s3['n_kept']:.2f}%)** / **{s3['n_nonmining']} non-mining ({100*s3['n_nonmining']/s3['n_kept']:.2f}%)**.\n")
    a("### 3.1 Composition per Country\n")
    a(_df_to_md(s3["per_country"]) + "\n")
    a("### 3.2 Country x Land-Cover Class (Non-Mining, label = 0)\n")
    a(_df_to_md(s3["country_lc_neg"]) + "\n")
    a("### 3.3 Country x Land-Cover Class (Mining, label = 1)\n")
    a(_df_to_md(s3["country_lc_pos"]) + "\n")
    a("### 3.4 Batch / Teammate Attribution (`input_locations.csv`)\n")
    a(f"- Explicit `batch`/`source` column in `input_locations.csv`: **{s3['has_batch_col']}**")
    a("- Git commit history of `Data/input_locations.csv`:\n")
    a(_df_to_md(s3["git_commits"]) + "\n")
    if len(s3["coord_changes_sample"]) > 0:
        a("- **Important finding:** Later commits reassigned existing `location_id` names to new coordinates (`existing_id_changed_coord > 0`), so `location_id` alone does NOT reliably identify who originally added a site. Below shows both coordinate-first-seen attribution (reliable physical provenance) and ID-first-seen attribution:\n")
        a("Sample of `location_id` coordinate reassignments across commits:\n\n" + _df_to_md(s3["coord_changes_sample"]) + "\n")
    a("Kept 856-site breakdown by **physical coordinate first-appearance commit**:\n\n" + _df_to_md(s3["batch_totals_coord"]) + "\n")
    a("Kept 856-site breakdown by coordinate commit & country:\n\n" + _df_to_md(s3["batch_by_coord_country"]) + "\n")
    a("Kept 856-site breakdown by `location_id` first-appearance commit (for reference only):\n\n" + _df_to_md(s3["batch_totals_id"]) + "\n")

    a("## Step 4: Integrity, Duplicates & Spatial Checks\n")
    a("### 4.1 Duplicate IDs per File\n")
    a(_df_to_md(s4["file_checks"]) + "\n")
    a("### 4.2 Cross-File ID-to-Coordinate Mismatches (`mining_sites.csv` / `negative_sites.csv` vs `input_locations.csv`)\n")
    if len(s4["cross_file_clashes"]) > 0:
        a(f"- Total ID-to-coordinate clashes across separate files: **{len(s4['cross_file_clashes'])}** (showing first 20):\n")
        a(_df_to_md(s4["cross_file_clashes"], max_rows=20) + "\n")
    else:
        a("- Zero cross-file ID-to-coordinate clashes.\n")

    pairs_df = s4["pairs_2km"]
    n_pairs_all = len(pairs_df)
    n_pairs_kept = int(pairs_df["both_kept_856"].sum()) if n_pairs_all else 0
    n_cross_cls_all = int(pairs_df["cross_class_mine_vs_nonmine"].sum()) if n_pairs_all else 0
    n_cross_cls_kept = int((pairs_df["cross_class_mine_vs_nonmine"] & pairs_df["both_kept_856"]).sum()) if n_pairs_all else 0
    n_tt = int(pairs_df["cross_train_test_split"].sum()) if n_pairs_all else 0
    n_exact0 = int((pairs_df["distance_km"] < 0.001).sum()) if n_pairs_all else 0

    a("### 4.3 Spatial Near-Duplicates Within 2.0 km (BallTree Haversine)\n")
    a(f"- Total pairs within 2.0 km (across all 1,000 sites): **{n_pairs_all}** (`both kept in 856`: **{n_pairs_kept}**, exact `<1m` coordinate duplicates: **{n_exact0}**)")
    a(f"- **(a) Mining vs Non-Mining pairs <= 2.0 km:** **{n_cross_cls_all}** across all 1,000 sites (**{n_cross_cls_kept}** where both are in the 856 kept set)")
    a(f"- **(b) Pairs crossing train/test split (`684 / 172`):** **{n_tt}**")
    a(f"- Nearest non-mining site to any mining site: **{s4['min_neg_to_mine_all_km']:.4f} km** across all 1,000 sites (`{s4['n_neg_within_2km_mine_all']}` within 2 km); **{s4['min_neg_to_mine_kept_km']:.4f} km** across the 856 kept sites (`{s4['n_neg_within_2km_mine_kept']}` within 2 km).\n")
    if n_pairs_all > 0:
        a("All pairs within 2.0 km (saved in `spatial_pairs_within_2km.csv`):\n\n" + _df_to_md(pairs_df, max_rows=100) + "\n")
        if n_pairs_all > 100:
            a(f"*(Showing first 100 closest of {n_pairs_all} pairs; see `Data/audit/spatial_pairs_within_2km.csv` for complete list.)*\n")

    a("### 4.4 Plausible Country Bounding-Box Check\n")
    a(_df_to_md(s4["bounds_summary"]) + "\n")
    if len(s4["bounds_violations"]) > 0:
        a("Flagged out-of-bounds sites:\n\n" + _df_to_md(s4["bounds_violations"]) + "\n")
    else:
        a("- All 1,000 coordinates fall within expected national bounding boxes for their assigned country.\n")

    a("## Step 5: Existing Train/Test Split (`Data/train_test_split.npz`: 684 / 172)\n")
    a(f"- Disjoint IDs (overlap count): **{len(s5['overlap'])}** | Exact union equals 856 kept IDs: **{s5['union_matches_feat']}**")
    a(f"- Train class balance (`n={s5['n_train']}`): **{s5['train_mining']} mining ({100*s5['train_mining']/s5['n_train']:.2f}%)** / **{s5['train_nonmining']} non-mining ({100*s5['train_nonmining']/s5['n_train']:.2f}%)**")
    a(f"- Test class balance (`n={s5['n_test']}`): **{s5['test_mining']} mining ({100*s5['test_mining']/s5['n_test']:.2f}%)** / **{s5['test_nonmining']} non-mining ({100*s5['test_nonmining']/s5['n_test']:.2f}%)**")
    a("- Country & class mix (train vs test):\n\n" + _df_to_md(s5["mix_df"]) + "\n")
    a(f"- **Spatial leakage within 2.0 km across train/test:** **{len(s5['train_test_2km_leakage'])}** pair(s)")
    if len(s5["train_test_2km_leakage"]) > 0:
        a("\n" + _df_to_md(s5["train_test_2km_leakage"]) + "\n")
    a("- **Split provenance forensics:**")
    a(f"  - Reproducing `sklearn.model_selection.train_test_split(..., test_size=0.2, random_state=42, stratify=country_label)` on `features_sequences.npz`: exact set match = **{s5['matches_08_exact_set']}**, exact order match = **{s5['matches_08_exact_order']}**.")
    a(f"  - `scaler_params.npz` matches `X[train]` unscaled mean: **{s5['scaler_matches_train']}**.")
    a(f"  - Note: `Data/08_train_test_split.py` on disk currently reads countries from `mining_sites.csv`/`negative_sites.csv` (300/300 rows), so whoever generated this `684/172` split either read countries from `input_locations.csv` (matching `08`'s formula `test_size=0.2, random_state=42, stratify=country_label`) or used a modified local copy before pushing.\n")

    a("## Step 6: Frozen Test IDs\n")
    a(f"- Saved `Data/audit/frozen_test_ids.txt` (**{s5['n_test']}** IDs, one `location_id` per line, matching `eval_protocol.load_dataset()` `#`-comment/line format expected by all `--exclude_ids_file` runners).")
    a(f"- Saved SHA-256 in `Data/audit/frozen_test_ids.sha256`: `{s5['sha256']}`")
    a(f"- Exclusion round-trip check: excluding `frozen_test_ids.txt` leaves exact `{s5['n_train']}` training IDs matching `ids_train`: **{s5['excl_matches_train_exactly']}**.\n")

    a("## Step 7: Issues Found (Ranked by Severity)\n")
    for idx, iss in enumerate(issues, start=1):
        a(f"{idx}. **[{iss['severity']}]** {iss['issue']}\n   - *Recommended action:* {iss['action']}")

    report_path = os.path.join(AUDIT_DIR, "audit_report.md")
    with open(report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote audit_report.md, frozen_test_ids.txt ({s5['sha256'][:12]}...), and supporting CSVs in {AUDIT_DIR}")
    print("\n=== ISSUES FOUND ===")
    for idx, iss in enumerate(issues, start=1):
        print(f"{idx}. [{iss['severity']}] {iss['issue']}")


if __name__ == "__main__":
    main()

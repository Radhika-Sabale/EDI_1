"""
Data/audit/stage_a2_fix.py
--------------------------
Stage A2 Reproducible Fix & Verification Script.

Applies the Stage A audit fixes safely with full backup first:
  Step 1: Backup Data/*.npz & Data/*.csv -> Data/pre_audit_856/ + SHA256 manifest.
  Step 2: Read-only drop-reason analysis on the 144 dropped sites & LOCO feasibility counts.
  Step 3: Build removal list (neg_401 + kept negs <= 2km from any raw mine + same-class 2km connected components).
  Step 4 & 5: Sync Data/mining_sites.csv & Data/negative_sites.csv from input_locations.csv (502 / 498),
              filter Data/cleaned_sequences.npz & Data/features_sequences.npz in place,
              and rerun existing Data/08_train_test_split.py without modifying it.
  Step 6: Preserve old frozen_test_ids.txt as frozen_test_ids_OLD_unused.txt; write new frozen_test_ids.txt & .sha256.
  Step 7: Rerun stage_a_audit.py checks on the new data and write Data/audit/audit_report_A2.md.
"""

import glob
import hashlib
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import BallTree

AUDIT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(AUDIT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(DATA_DIR, ".."))
BACKUP_DIR = os.path.join(DATA_DIR, "pre_audit_856")
MODEL_DIR = os.path.join(REPO_ROOT, "Model")

if AUDIT_DIR not in sys.path:
    sys.path.insert(0, AUDIT_DIR)

import stage_a_audit  # noqa: E402

EARTH_RADIUS_KM = 6371.0088
BUFFER_KM = 2.0


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1 = np.radians([lat1, lon1])
    p2 = np.radians([lat2, lon2])
    dlat = p2[0] - p1[0]
    dlon = p2[1] - p1[1]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(p1[0]) * np.cos(p2[0]) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(min(1.0, a))))


# -----------------------------------------------------------------------------
# STEP 1: Backup Data/*.npz and Data/*.csv -> Data/pre_audit_856/
# -----------------------------------------------------------------------------
def step1_backup() -> Dict[str, Any]:
    os.makedirs(BACKUP_DIR, exist_ok=True)
    manifest_path = os.path.join(BACKUP_DIR, "manifest.txt")

    if os.path.exists(manifest_path):
        # Idempotent re-run: verify existing backup integrity rather than overwriting backup with filtered files
        verified = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    exp_hash, fname = parts[0], parts[1]
                    bpath = os.path.join(BACKUP_DIR, fname)
                    if not os.path.exists(bpath) or _sha256(bpath) != exp_hash:
                        raise RuntimeError(f"Backup integrity mismatch for {bpath}")
                    verified.append({"file": fname, "sha256": exp_hash, "bytes": os.path.getsize(bpath)})
        print(f"[Step 1] Verified existing backup manifest at {manifest_path} ({len(verified)} files).")
        return {"already_backed_up": True, "files": pd.DataFrame(verified), "manifest_path": manifest_path}

    src_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.npz")) + glob.glob(os.path.join(DATA_DIR, "*.csv")))
    records = []
    manifest_lines = []
    for src in src_files:
        fname = os.path.basename(src)
        dst = os.path.join(BACKUP_DIR, fname)
        shutil.copy2(src, dst)
        digest = _sha256(dst)
        size_b = os.path.getsize(dst)
        manifest_lines.append(f"{digest}  {fname}  {size_b}\n")
        records.append({"file": fname, "sha256": digest, "bytes": size_b})

    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(manifest_lines)

    print(f"[Step 1] Backed up {len(records)} files to {BACKUP_DIR} with manifest.")
    return {"already_backed_up": False, "files": pd.DataFrame(records), "manifest_path": manifest_path}


# -----------------------------------------------------------------------------
# STEP 2: Read-Only Drop-Reason Analysis & Pre-Filter Counts
# -----------------------------------------------------------------------------
def step2_drop_reason_analysis(loc_df: pd.DataFrame, clean_df: pd.DataFrame) -> Dict[str, Any]:
    loc = loc_df.copy()
    clean = clean_df.copy()
    loc["location_id"] = loc["location_id"].astype(str)
    clean["location_id"] = clean["location_id"].astype(str)
    j = clean.merge(loc, on="location_id", how="inner")

    dropped = j[j["action"] == "DROPPED"].copy()
    kept_pre = j[j["action"] != "DROPPED"].copy()

    # Dropped summary by (country, label)
    drop_by_country_label = (
        dropped.groupby(["country", "label"], as_index=False)
        .agg(
            n_dropped=("location_id", "count"),
            ndvi_miss_mean=("missing_ndvi", "mean"),
            ndvi_miss_min=("missing_ndvi", "min"),
            ndvi_miss_max=("missing_ndvi", "max"),
            vh_miss_mean=("missing_vh", "mean"),
            vh_miss_min=("missing_vh", "min"),
            vh_miss_max=("missing_vh", "max"),
            vh_complete_0=("missing_vh", lambda s: int((s == 0).sum())),
            vh_near_complete_le2=("missing_vh", lambda s: int((s <= 2).sum())),
        )
        .sort_values(["country", "label"])
        .reset_index(drop=True)
    )

    n_vh_zero = int((dropped["missing_vh"] == 0).sum())
    n_vh_1_2 = int(((dropped["missing_vh"] >= 1) & (dropped["missing_vh"] <= 2)).sum())
    n_vh_le2 = int((dropped["missing_vh"] <= 2).sum())
    n_vh_gt2 = int((dropped["missing_vh"] > 2).sum())

    kept_pre_cl = pd.crosstab(kept_pre["country"], kept_pre["label"], margins=True).reset_index()
    kept_pre_cl = kept_pre_cl.rename(columns={0: "non_mining_0", 1: "mining_1"})

    return {
        "n_dropped": len(dropped),
        "n_vh_zero": n_vh_zero,
        "n_vh_1_2": n_vh_1_2,
        "n_vh_le2": n_vh_le2,
        "n_vh_gt2": n_vh_gt2,
        "drop_by_country_label": drop_by_country_label,
        "kept_pre_country_label": kept_pre_cl,
    }


# -----------------------------------------------------------------------------
# STEP 3: Build Deterministic Removal List
# -----------------------------------------------------------------------------
def step3_build_removal_list(
    loc_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    pre_feat_npz_path: str,
) -> Dict[str, Any]:
    feat = np.load(pre_feat_npz_path, allow_pickle=True)
    kept_ids_pre = [str(x) for x in feat["location_ids"]]
    kept_set_pre = set(kept_ids_pre)

    loc = loc_df.copy()
    loc["location_id"] = loc["location_id"].astype(str)
    loc_map = loc.set_index("location_id").to_dict(orient="index")

    clean = clean_df.copy()
    clean["location_id"] = clean["location_id"].astype(str)
    clean_map = clean.set_index("location_id").to_dict(orient="index")

    removal_records: Dict[str, Dict[str, Any]] = {}

    # 3A. Cross-class check: neg_401 + every kept negative against ALL 1,000 raw mining sites (<= 2.0 km)
    raw_mines = loc[loc["label"] == 1].reset_index(drop=True)
    raw_mine_rad = np.radians(raw_mines[["latitude", "longitude"]].to_numpy(dtype=float))
    raw_mine_tree = BallTree(raw_mine_rad, metric="haversine")

    kept_negs = loc[(loc["location_id"].isin(kept_set_pre)) & (loc["label"] == 0)].reset_index(drop=True)
    kept_neg_rad = np.radians(kept_negs[["latitude", "longitude"]].to_numpy(dtype=float))
    dists_rad, nn_idx = raw_mine_tree.query(kept_neg_rad, k=1)
    dists_km = dists_rad.ravel() * EARTH_RADIUS_KM

    for i, d_km in enumerate(dists_km):
        neg_id = str(kept_negs.loc[i, "location_id"])
        mine_row = raw_mines.iloc[int(nn_idx[i, 0])]
        mine_id = str(mine_row["location_id"])
        if neg_id == "neg_401" or d_km <= BUFFER_KM:
            removal_records[neg_id] = {
                "location_id": neg_id,
                "reason": "cross_class_within_2km_of_raw_mine",
                "kept_partner": mine_id,
                "distance_km": float(d_km),
            }

    if "neg_401" not in removal_records and "neg_401" in kept_set_pre:
        raise RuntimeError("Expected neg_401 in removal list but it was not flagged.")

    # 3B. Same-class connected components within 2.0 km among remaining kept sites
    rem_ids = [lid for lid in kept_ids_pre if lid not in removal_records]
    for lbl in (1, 0):
        cls_ids = [lid for lid in rem_ids if int(loc_map[lid]["label"]) == lbl]
        if len(cls_ids) < 2:
            continue
        coords = np.radians([[float(loc_map[lid]["latitude"]), float(loc_map[lid]["longitude"])] for lid in cls_ids])
        tree = BallTree(coords, metric="haversine")
        radius_rad = BUFFER_KM / EARTH_RADIUS_KM
        adj_rows, adj_cols = [], []
        neigh = tree.query_radius(coords, r=radius_rad)
        for u, nbrs in enumerate(neigh):
            for v in nbrs:
                if u != v:
                    adj_rows.append(u)
                    adj_cols.append(v)

        if not adj_rows:
            continue

        mat = csr_matrix((np.ones(len(adj_rows)), (adj_rows, adj_cols)), shape=(len(cls_ids), len(cls_ids)))
        n_comp, labels_comp = connected_components(mat, directed=False)
        comp_groups: Dict[int, List[str]] = {}
        for idx, comp_id in enumerate(labels_comp):
            comp_groups.setdefault(int(comp_id), []).append(cls_ids[idx])

        for comp_id, members in comp_groups.items():
            if len(members) < 2:
                continue
            # Winner criterion: fewest missing/interpolated months (missing_ndvi + missing_vh), tie-break smallest location_id
            def _sort_key(lid: str) -> Tuple[int, str]:
                cr = clean_map[lid]
                tot_miss = int(cr["missing_ndvi"]) + int(cr["missing_vh"])
                return (tot_miss, lid)

            members_sorted = sorted(members, key=_sort_key)
            winner = members_sorted[0]
            w_lat, w_lon = float(loc_map[winner]["latitude"]), float(loc_map[winner]["longitude"])
            for loser in members_sorted[1:]:
                l_lat, l_lon = float(loc_map[loser]["latitude"]), float(loc_map[loser]["longitude"])
                removal_records[loser] = {
                    "location_id": loser,
                    "reason": "same_class_within_2km_cluster",
                    "kept_partner": winner,
                    "distance_km": _haversine_km(l_lat, l_lon, w_lat, w_lon),
                }

    removed_df = pd.DataFrame(
        sorted(removal_records.values(), key=lambda r: (r["reason"], r["kept_partner"], r["location_id"])),
        columns=["location_id", "reason", "kept_partner", "distance_km"],
    )
    removed_csv_path = os.path.join(AUDIT_DIR, "removed_sites.csv")
    removed_df.to_csv(removed_csv_path, index=False)

    # Confirm post-removal invariants strictly
    final_kept_ids = [lid for lid in kept_ids_pre if lid not in removal_records]
    final_coords = np.radians([[float(loc_map[lid]["latitude"]), float(loc_map[lid]["longitude"])] for lid in final_kept_ids])
    final_tree = BallTree(final_coords, metric="haversine")
    d2, _ = final_tree.query(final_coords, k=2)
    min_kept_pairwise_km = float(np.min(d2[:, 1]) * EARTH_RADIUS_KM)

    final_negs = [lid for lid in final_kept_ids if int(loc_map[lid]["label"]) == 0]
    fn_rad = np.radians([[float(loc_map[lid]["latitude"]), float(loc_map[lid]["longitude"])] for lid in final_negs])
    dn, _ = raw_mine_tree.query(fn_rad, k=1)
    min_kept_neg_to_raw_mine_km = float(np.min(dn) * EARTH_RADIUS_KM)

    if min_kept_pairwise_km <= BUFFER_KM:
        raise RuntimeError(f"Post-removal pairwise distance violation: {min_kept_pairwise_km:.4f} km")
    if min_kept_neg_to_raw_mine_km <= BUFFER_KM:
        raise RuntimeError(f"Post-removal neg-to-raw-mine distance violation: {min_kept_neg_to_raw_mine_km:.4f} km")

    print(
        f"[Step 3] Removal list: {len(removed_df)} sites removed -> {len(final_kept_ids)} kept. "
        f"Min pairwise distance={min_kept_pairwise_km:.3f} km; min kept neg to raw mine={min_kept_neg_to_raw_mine_km:.3f} km."
    )
    return {
        "removed_df": removed_df,
        "remove_set": set(removed_df["location_id"].astype(str)),
        "final_kept_ids": final_kept_ids,
        "min_kept_pairwise_km": min_kept_pairwise_km,
        "min_kept_neg_to_raw_mine_km": min_kept_neg_to_raw_mine_km,
    }


# -----------------------------------------------------------------------------
# STEP 4 & STEP 5: Sync CSVs, Write Filtered NPZs, Run Existing 08_train_test_split
# -----------------------------------------------------------------------------
def step4_and_5_apply_fixes(remove_set: Set[str], loc_df: pd.DataFrame) -> Dict[str, Any]:
    # Discover Model/ path references programmatically for audit record
    grep_hits = []
    for folder in (MODEL_DIR, DATA_DIR):
        for fn in sorted(os.listdir(folder)):
            if not fn.endswith(".py"):
                continue
            p = os.path.join(folder, fn)
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for ln, txt in enumerate(f, start=1):
                    if any(k in txt for k in ("features_sequences.npz", "cleaned_sequences.npz", "train_test_split.npz")):
                        grep_hits.append(f"{os.path.basename(folder)}/{fn}:{ln}: {txt.strip()}")

    # Step 5 first: regenerate Data/mining_sites.csv & Data/negative_sites.csv from input_locations.csv (all 1000 rows)
    # Must happen BEFORE 08_train_test_split.py executes because 08 reads countries from mining_sites/negative_sites!
    mine_cols = ["location_id", "latitude", "longitude", "label", "country", "maps_link"]
    neg_cols = ["location_id", "latitude", "longitude", "label", "land_cover_class", "country", "maps_link"]

    mine_all = loc_df[loc_df["label"] == 1][mine_cols].copy()
    neg_all = loc_df[loc_df["label"] == 0][neg_cols].copy()
    if len(mine_all) != 502 or len(neg_all) != 498:
        raise RuntimeError(f"Expected 502 mining and 498 non-mining rows, got {len(mine_all)} / {len(neg_all)}")

    mine_out_path = os.path.join(DATA_DIR, "mining_sites.csv")
    neg_out_path = os.path.join(DATA_DIR, "negative_sites.csv")
    mine_all.to_csv(mine_out_path, index=False)
    neg_all.to_csv(neg_out_path, index=False)

    # Verify country lookup matching Data/08_train_test_split.py exact logic on cleaned_sequences
    m_chk = pd.read_csv(mine_out_path)[["location_id", "country"]]
    n_chk = pd.read_csv(neg_out_path)[["location_id", "country"]]
    c_lookup = pd.concat([m_chk, n_chk]).set_index("location_id")["country"]

    # Step 4A: filter cleaned_sequences.npz and features_sequences.npz from pre_audit_856 backups
    for npz_name, arr_keys, meta_keys in [
        ("cleaned_sequences.npz", ["X", "y", "location_ids"], ["features"]),
        ("features_sequences.npz", ["X", "y", "location_ids"], ["feature_names"]),
    ]:
        src_z = np.load(os.path.join(BACKUP_DIR, npz_name), allow_pickle=True)
        lids = src_z["location_ids"].astype(str)
        keep_mask = np.array([lid not in remove_set for lid in lids], dtype=bool)

        payload: Dict[str, Any] = {}
        for k in arr_keys:
            payload[k] = src_z[k][keep_mask]
        for k in meta_keys:
            payload[k] = src_z[k]
        np.savez(os.path.join(DATA_DIR, npz_name), **payload)

    # Verify cleaned_sequences.npz alignment & zero UNKNOWN countries through mining_sites/negative_sites
    cl_new = np.load(os.path.join(DATA_DIR, "cleaned_sequences.npz"), allow_pickle=True)
    ft_new = np.load(os.path.join(DATA_DIR, "features_sequences.npz"), allow_pickle=True)
    assert list(cl_new["location_ids"].astype(str)) == list(ft_new["location_ids"].astype(str))
    resolved_countries = [c_lookup.get(str(lid), "UNKNOWN") for lid in cl_new["location_ids"].astype(str)]
    n_unknown = sum(1 for c in resolved_countries if c == "UNKNOWN")
    if n_unknown > 0:
        raise RuntimeError(f"Found {n_unknown} UNKNOWN country resolutions via regenerated CSVs!")

    # Step 4B: run existing Data/08_train_test_split.py untouched
    res_08 = subprocess.run(
        [sys.executable, "08_train_test_split.py"],
        cwd=DATA_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    print(f"[Step 4/5] 08_train_test_split.py output:\n{res_08.stdout.strip()}")

    return {
        "grep_hits": grep_hits,
        "n_mining_csv": len(pd.read_csv(mine_out_path)),
        "n_negative_csv": len(pd.read_csv(neg_out_path)),
        "n_unknown_countries": n_unknown,
        "n_filtered": len(ft_new["location_ids"]),
        "stdout_08": res_08.stdout.strip(),
    }


# -----------------------------------------------------------------------------
# STEP 6: Frozen Test IDs Rotation & SHA256
# -----------------------------------------------------------------------------
def step6_update_frozen_ids() -> Dict[str, Any]:
    old_txt = os.path.join(AUDIT_DIR, "frozen_test_ids.txt")
    archived_old = os.path.join(AUDIT_DIR, "frozen_test_ids_OLD_unused.txt")

    if os.path.exists(old_txt) and not os.path.exists(archived_old):
        shutil.move(old_txt, archived_old)

    split_new = np.load(os.path.join(DATA_DIR, "train_test_split.npz"), allow_pickle=True)
    new_te_ids = [str(x) for x in split_new["ids_test"]]
    new_tr_ids = [str(x) for x in split_new["ids_train"]]

    with open(old_txt, "w", encoding="utf-8", newline="\n") as f:
        for lid in new_te_ids:
            f.write(f"{lid}\n")

    digest = _sha256(old_txt)
    sha_path = os.path.join(AUDIT_DIR, "frozen_test_ids.sha256")
    with open(sha_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{digest}  frozen_test_ids.txt\n")

    # Verify parsing identically to Model/eval_protocol.py load_dataset()
    with open(old_txt, "r", encoding="utf-8") as f:
        parsed_excl = {line.strip() for line in f if line.strip() and not line.startswith("#")}
    feat_lids = set(np.load(os.path.join(DATA_DIR, "features_sequences.npz"), allow_pickle=True)["location_ids"].astype(str))
    excl_ok = (parsed_excl == set(new_te_ids)) and ((feat_lids - parsed_excl) == set(new_tr_ids))
    if not excl_ok:
        raise RuntimeError("Frozen test IDs round-trip verification failed.")

    return {
        "archived_old_exists": os.path.exists(archived_old),
        "n_frozen": len(new_te_ids),
        "sha256": digest,
        "excl_roundtrip_ok": excl_ok,
    }


# -----------------------------------------------------------------------------
# STEP 7: Re-Audit & Write audit_report_A2.md
# -----------------------------------------------------------------------------
def main() -> None:
    s1 = step1_backup()

    loc_df = pd.read_csv(os.path.join(BACKUP_DIR, "input_locations.csv"))
    clean_df = pd.read_csv(os.path.join(BACKUP_DIR, "cleaning_report.csv"))
    pre_feat_path = os.path.join(BACKUP_DIR, "features_sequences.npz")

    s2 = step2_drop_reason_analysis(loc_df, clean_df)
    s3 = step3_build_removal_list(loc_df, clean_df, pre_feat_path)
    s45 = step4_and_5_apply_fixes(s3["remove_set"], loc_df)
    s6 = step6_update_frozen_ids()

    # Step 7: Re-run stage_a_audit checks cleanly on the NEW Data/ files
    audit_after = stage_a_audit.run_audit_checks(write_outputs=False)
    a_s3, a_s4, a_s5, a_issues = audit_after["s3"], audit_after["s4"], audit_after["s5"], audit_after["issues"]

    # Check kept 2km pairs in updated data
    pairs_2km = a_s4["pairs_2km"]
    n_kept_pairs_2km = int(pairs_2km["both_kept_856"].sum()) if len(pairs_2km) else 0
    n_kept_cross_cls = int((pairs_2km["cross_class_mine_vs_nonmine"] & pairs_2km["both_kept_856"]).sum()) if len(pairs_2km) else 0
    n_tt_leak = len(a_s5["train_test_2km_leakage"])

    # Kept country x label table AFTER A2 filtering
    ft_after = np.load(os.path.join(DATA_DIR, "features_sequences.npz"), allow_pickle=True)
    ft_lids_after = set(ft_after["location_ids"].astype(str))
    loc_kept_after = loc_df[loc_df["location_id"].astype(str).isin(ft_lids_after)].copy()
    kept_after_cl = pd.crosstab(loc_kept_after["country"], loc_kept_after["label"], margins=True).reset_index()
    kept_after_cl = kept_after_cl.rename(columns={0: "non_mining_0", 1: "mining_1"})

    # Write Data/audit/audit_report_A2.md
    lines: List[str] = []
    a = lines.append
    a("# Stage A2 Data Fix & Re-Audit Report\n")
    a("- Reproducible script: `Data/audit/stage_a2_fix.py`\n")

    a("## Step 1: Pre-Audit Backup (`Data/pre_audit_856/`)\n")
    a(f"- Manifest path: `Data/pre_audit_856/manifest.txt` (`{len(s1['files'])}` files backed up & SHA256-verified):\n")
    a(stage_a_audit._df_to_md(s1["files"]) + "\n")

    a("## Step 2: Drop-Reason Analysis (Read-Only on `cleaning_report.csv`)\n")
    a(
        "- **Dropping rule in `Data/05_clean_and_reshape.py`:** A site is `DROPPED` if out of the 12 months in 2024 it is missing "
        "**more than 4 months of NDVI (`missing_ndvi > 4`) OR more than 2 months of VH backscatter (`missing_vh > 2`)**. "
        "Sites within both limits (`missing_ndvi <= 4` and `missing_vh <= 2`) are kept (`COMPLETE` if `0` missing in both; `INTERPOLATED` linearly across time with `limit_direction='both'` otherwise)."
    )
    a(
        f"- **VH completeness among the {s2['n_dropped']} dropped sites:**\n"
        f"  - Complete VH (`missing_vh == 0`): **{s2['n_vh_zero']}** sites (all dropped solely due to `missing_ndvi > 4` — predominantly Indonesia & Brazil cloud cover)\n"
        f"  - Near-complete VH (`1 <= missing_vh <= 2`): **{s2['n_vh_1_2']}** sites (also dropped solely due to `missing_ndvi > 4`)\n"
        f"  - Total dropped with acceptable VH (`missing_vh <= 2`): **{s2['n_vh_le2']}** / {s2['n_dropped']}\n"
        f"  - Dropped for missing VH (`missing_vh > 2`): **{s2['n_vh_gt2']}** / {s2['n_dropped']}\n"
    )
    a("### 2.1 Dropped Sites Missingness by Country & Label\n")
    a(stage_a_audit._df_to_md(s2["drop_by_country_label"]) + "\n")
    a("### 2.2 Kept Counts per Country x Label (Pre-Filter 856 vs Post-Filter Final — LOCO Feasibility)\n")
    a("Pre-Step-3 (856 sites):\n\n" + stage_a_audit._df_to_md(s2["kept_pre_country_label"]) + "\n")
    a(f"Post-Step-3 ({len(ft_lids_after)} sites):\n\n" + stage_a_audit._df_to_md(kept_after_cl) + "\n")

    a("## Step 3: Removal List (`Data/audit/removed_sites.csv`)\n")
    a(f"- Total sites removed from the 856 kept set: **{len(s3['removed_df'])}** -> Remaining kept sites: **{len(s3['final_kept_ids'])}**")
    a(f"- Post-removal minimum pairwise distance across kept sites: **{s3['min_kept_pairwise_km']:.4f} km** (`0` pairs <= 2.0 km)")
    a(f"- Post-removal minimum distance from any kept negative to ALL 502 raw mining sites: **{s3['min_kept_neg_to_raw_mine_km']:.4f} km** (`0` violations <= 2.0 km)\n")
    a(stage_a_audit._df_to_md(s3["removed_df"]) + "\n")

    a("## Step 4 & 5: Filtered Data, Synced CSVs & Split Regeneration\n")
    a("- Path-usage check: `Model/` runners (`01`–`12` + `eval_*.py`) hardcode `Data/features_sequences.npz` and `Data/train_test_split.npz`, so filtered `cleaned_sequences.npz` and `features_sequences.npz` were written in place with originals preserved in `Data/pre_audit_856/`.")
    a(f"- `Data/mining_sites.csv`: **{s45['n_mining_csv']}** rows | `Data/negative_sites.csv`: **{s45['n_negative_csv']}** rows (synced from `input_locations.csv`, exact column names/order preserved).")
    a(f"- Country lookup check on `cleaned_sequences.npz` via synced CSVs: **{s45['n_unknown_countries']}** `UNKNOWN` rows.")
    a("- Regenerated `Data/train_test_split.npz` and `Data/scaler_params.npz` by running untouched `Data/08_train_test_split.py` (`test_size=0.2, random_state=42, stratify=country_label`, single global `StandardScaler` fit on train partition only):")
    a(f"  - Train: **{a_s5['n_train']}** (`{a_s5['train_mining']}` mining / `{a_s5['train_nonmining']}` non-mining) | Test: **{a_s5['n_test']}** (`{a_s5['test_mining']}` mining / `{a_s5['test_nonmining']}` non-mining)")
    a(f"  - Train/test disjoint & union == filtered `{a_s3['n_kept']}` kept IDs: **{len(a_s5['overlap']) == 0 and a_s5['union_matches_feat']}**\n")
    a(stage_a_audit._df_to_md(a_s5["mix_df"]) + "\n")

    a("## Step 6: Frozen Test IDs\n")
    a(f"- Archived old frozen test IDs to `Data/audit/frozen_test_ids_OLD_unused.txt`: **{s6['archived_old_exists']}**")
    a(f"- New `Data/audit/frozen_test_ids.txt`: **{s6['n_frozen']}** IDs | SHA-256: `{s6['sha256']}` | `--exclude_ids_file` round-trip match: **{s6['excl_roundtrip_ok']}**\n")

    a("## Step 7: Post-Fix Re-Audit Summary (`stage_a_audit.run_audit_checks`)\n")
    a(f"- Final kept sites: **{a_s3['n_kept']}** (**{a_s3['n_mining']} mining** / **{a_s3['n_nonmining']} non-mining**)")
    a(stage_a_audit._df_to_md(a_s3["per_country"]) + "\n")
    a(f"- Kept site pairs within 2.0 km: **{n_kept_pairs_2km}**")
    a(f"- Kept cross-class (mining vs non-mining) pairs within 2.0 km: **{n_kept_cross_cls}** (min neg-to-mine distance across kept set: **{a_s4['min_neg_to_mine_kept_km']:.4f} km**)")
    a(f"- Cross-split (train/test) pairs within 2.0 km: **{n_tt_leak}**")
    a("- Remaining audit items flagged by `stage_a_audit`:")
    for idx, iss in enumerate(a_issues, start=1):
        a(f"  {idx}. **[{iss['severity']}]** {iss['issue']}")

    out_md = os.path.join(AUDIT_DIR, "audit_report_A2.md")
    with open(out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[Step 7] Wrote {out_md}")
    print(f"Final kept: {a_s3['n_kept']} ({a_s3['n_mining']} mining / {a_s3['n_nonmining']} non-mining)")
    print(f"Kept 2km pairs: {n_kept_pairs_2km}, Cross-class 2km: {n_kept_cross_cls}, Train/Test 2km leak: {n_tt_leak}")


if __name__ == "__main__":
    main()

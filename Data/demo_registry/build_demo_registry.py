"""
Build a SIMULATED legal-lease registry for the Layer 2 demo.

Splits the mining sites (label == 1) in input_locations.csv, country by country, into:
  - legal_registry_simulated.csv : ~85% of mines, treated as "licensed" for the demo
  - illegal_demo_sites.csv       : ~15% of mines, treated as "unlicensed" for the demo

Rule: a mine can be picked as "illegal" only if it is at least MIN_SEP_KM away from
every other mine in the file, so no illegal site falls inside a legal lease buffer.

Usage:
    python build_demo_registry.py input_locations.csv
"""
import sys
import numpy as np
import pandas as pd

ILLEGAL_SHARE = 0.15     # 15% illegal, 85% legal, per country
MIN_SEP_KM = 5.0         # illegal site must be >= 5 km from every other mine
LEASE_RADIUS_KM = 1.0    # buffer around each legal point used as a proxy lease boundary
SEED = 42


def haversine_matrix(a, b):
    """Pairwise great-circle distance in km between (lat, lon) arrays a and b."""
    la1, lo1 = np.radians(a[:, 0])[:, None], np.radians(a[:, 1])[:, None]
    la2, lo2 = np.radians(b[:, 0])[None, :], np.radians(b[:, 1])[None, :]
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def build(path):
    df = pd.read_csv(path)
    mines = df[df["label"] == 1].copy()
    # Rebuild Maps links from the coordinate columns (some original links point elsewhere)
    mines["maps_link"] = (
        "https://www.google.com/maps?q="
        + mines["latitude"].astype(str) + "," + mines["longitude"].astype(str)
    )
    rng = np.random.default_rng(SEED)
    legal_parts, illegal_parts = [], []

    for country, g in mines.groupby("country", sort=True):
        xy = g[["latitude", "longitude"]].to_numpy()
        d = haversine_matrix(xy, xy)
        np.fill_diagonal(d, np.inf)
        g = g.assign(nearest_other_mine_km=d.min(axis=1).round(2))

        n_illegal = int(round(len(g) * ILLEGAL_SHARE))
        candidates = g[g["nearest_other_mine_km"] >= MIN_SEP_KM]
        if len(candidates) < n_illegal:
            raise ValueError(f"{country}: only {len(candidates)} isolated mines, need {n_illegal}")
        pick = rng.choice(candidates.index.to_numpy(), size=n_illegal, replace=False)

        illegal_parts.append(g.loc[pick])
        legal_parts.append(g.drop(index=pick))

    legal = pd.concat(legal_parts)
    illegal = pd.concat(illegal_parts)

    # Verify: every illegal site is outside every legal buffer in its country
    dist_to_legal = []
    for _, row in illegal.iterrows():
        lg = legal[legal["country"] == row["country"]][["latitude", "longitude"]].to_numpy()
        dist_to_legal.append(haversine_matrix(np.array([[row.latitude, row.longitude]]), lg).min())
    illegal["nearest_legal_km"] = np.round(dist_to_legal, 2)
    assert (illegal["nearest_legal_km"] >= MIN_SEP_KM).all()

    legal = legal.assign(registry_status="licensed (simulated)", lease_radius_km=LEASE_RADIUS_KM)
    illegal = illegal.assign(registry_status="not in registry (simulated)")

    keep = ["location_id", "country", "latitude", "longitude", "maps_link"]
    legal[keep + ["lease_radius_km", "registry_status"]].sort_values(["country", "location_id"]) \
        .to_csv("legal_registry_simulated.csv", index=False)
    illegal[keep + ["nearest_legal_km", "registry_status"]].sort_values(["country", "location_id"]) \
        .to_csv("illegal_demo_sites.csv", index=False)

    summary = (pd.DataFrame({"total_mines": mines.groupby("country").size(),
                             "legal": legal.groupby("country").size(),
                             "illegal": illegal.groupby("country").size()}))
    summary["legal_pct"] = (100 * summary["legal"] / summary["total_mines"]).round(1)
    summary.loc["TOTAL"] = summary.sum(numeric_only=True)
    summary.loc["TOTAL", "legal_pct"] = round(100 * len(legal) / len(mines), 1)
    print(summary.astype({"total_mines": int, "legal": int, "illegal": int}))
    print("\nMin distance from any illegal site to nearest legal site:",
          illegal["nearest_legal_km"].min(), "km")
    return legal, illegal


def check_site(lat, lon, legal_csv="legal_registry_simulated.csv"):
    """Layer 2 lookup: run ONLY after the model says 'mining'."""
    legal = pd.read_csv(legal_csv)
    d = haversine_matrix(np.array([[lat, lon]]), legal[["latitude", "longitude"]].to_numpy())[0]
    i = int(d.argmin())
    if d[i] <= legal.loc[i, "lease_radius_km"]:
        return f"LICENSED: inside lease of {legal.loc[i, 'location_id']} ({d[i]:.2f} km)"
    return f"SUSPECTED UNAUTHORIZED: nearest lease {legal.loc[i, 'location_id']} is {d[i]:.2f} km away. Refer for verification."


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "input_locations.csv")

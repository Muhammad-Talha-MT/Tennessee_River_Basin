"""B1 rain input (ii): observed AORC rain averaged to the GEFSv12 0.25 degree cells, then mapped to reaches exactly as GEFSv12 is.

Each AORC cell belongs to its nearest 0.25 degree point (downloads/gefs.py Mapping: same rounding); the cell value is the mean of all AORC cells of the archive
that belong to it; reaches take cells through the same matrix (AORC area weights x nearest point). Six-hour totals of hours +1..+6, as the native AORC input
(data/aggregate.py). One file per issue month in the format of the GEFSv12 files, so both models read it through the same code.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tva_flood.downloads.gefs import Mapping

ROOT = Path("/data/tva_data")
OUT = ROOT / "models/attr/revision2/aorc_quarter_degree"
GEFS = ROOT / "processed/rain_forecasts/gefs_operational_240"
GRID = (90.0, 0.0, -0.25, 0.25, 721, 1440)  # 0.25 degree global grid of the GEFSv12 pgrb2s files
FIRST, LAST = pd.Timestamp("2020-09-01"), pd.Timestamp("2026-01-01")


def cells():
    m = np.load(ROOT / "processed/aorc_mapping/grid_and_node_order.npz")
    lat, lon = m["latitude"], m["longitude"]
    r = np.round((lat - GRID[0]) / GRID[2]).astype(int)
    c = np.round(((lon % 360) - GRID[1]) / GRID[3]).astype(int)
    return lat, lon, r, c


def month(start):
    """Six-hour totals of the 0.25 degree cells [step, row, col] of one month (NaN if an hour is missing)."""
    end = start + pd.offsets.MonthBegin(1)
    path = lambda a: ROOT / f"raw/aorc/{a.year}/tennessee_aorc_APCP_surface_{a:%Y%m%d}T00_{a + pd.offsets.MonthBegin(1):%Y%m%d}T00.nc"  # noqa: E731
    lat, lon, r, c = cells()
    rows, cols = np.unique(r), np.unique(c)
    hours = pd.date_range(start + pd.Timedelta(hours=1), end, freq="h")
    out = np.full((len(hours), len(rows), len(cols)), np.nan)
    for p in (path(start), path(end)):
        if not p.exists():
            continue
        with xr.open_dataset(p) as d:
            assert np.array_equal(d.latitude, lat) and np.array_equal(d.longitude, lon)
            pos = hours.get_indexer(pd.DatetimeIndex(d.time.values))
            use = np.flatnonzero(pos >= 0)
            if len(use) == 0:
                continue
            x = d.APCP_surface.transpose("time", "latitude", "longitude").isel(time=slice(use[0], use[-1] + 1)).values
        ok = np.isfinite(x) & (x >= 0)
        rs, cs = np.searchsorted(rows, r), np.searchsorted(cols, c)
        first_r, first_c = np.flatnonzero(np.r_[True, np.diff(rs) != 0]), np.flatnonzero(np.r_[True, np.diff(cs) != 0])
        order_r = rs[first_r]
        add = lambda v: np.add.reduceat(np.add.reduceat(v, first_r, axis=1), first_c, axis=2)  # noqa: E731
        s, n = add(np.where(ok, x, 0.0)), add(ok.astype(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[np.ix_(pos[use], order_r, cs[first_c])] = np.where(n > 0, s / n, np.nan)
    return start, out.reshape(-1, 6, len(rows), len(cols)).sum(1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    months = pd.date_range(FIRST, LAST, freq="MS", inclusive="left")
    with ProcessPoolExecutor(16) as pool:
        parts = list(pool.map(month, months))
    field = np.concatenate([x for _, x in parts])
    _, _, r, c = cells()
    rows, cols = np.unique(r), np.unique(c)
    ids = np.load(ROOT / "processed/pretraining_full/graph.npz")["feature_id"]
    mp = Mapping(ROOT, ids, GRID)
    at = field[:, np.searchsorted(rows, mp.window[0]), np.searchsorted(cols, mp.window[1])]  # [step, GEFSv12 cell]
    print("cells used", at.shape[1], "missing share by step", np.isnan(at).any(1).mean())
    empty = np.asarray(mp.matrix.sum(1)).ravel() == 0
    for f in sorted(GEFS.glob("????-??.npz")):
        with np.load(f) as g:
            days = pd.DatetimeIndex(g["issue"].astype(str))
            assert np.array_equal(g["reach"], ids)
        rain = np.full((len(days), 40, len(ids)), np.nan, np.float16)
        for k, day in enumerate(days):
            i = int((day - FIRST) / pd.Timedelta(hours=6))
            x = at[i : i + 40]
            good = np.isfinite(x).all(1)
            y = mp.reach_mean(x).T
            y[~good] = np.nan
            y[:, empty] = 0  # as the GEFSv12 files
            rain[k, : len(y)] = np.where(good[:, None], y, np.nan)
        np.savez(OUT / f.name, issue=days.strftime("%Y-%m-%d").to_numpy().astype(str), rain=rain, reach=ids, source=np.array("AORC averaged to 0.25 degree cells"))
    print("COMPLETE")


if __name__ == "__main__":
    main()

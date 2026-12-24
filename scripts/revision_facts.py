"""Read-only calculations for reports/revision_facts.md. Run from any directory."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

import v3_common as v
from tva_flood.data.gauges import hourly_to_six_hour


PROTOCOL = {"gauged": "Gauged", "heldout": "Random hold-out", "blocked": "Blocked basins"}
MODEL = {"M0": "GNN", "M1": "GNN-noIns", "M2": "GNN-noMP", "M4": "GNN-Instat", "LSTM": "LSTM", "NWM": "NWM"}
ROOT = v.A.parents[1]
WATER_YEAR = 2024


def check_issues():
    reference = v.A / v.HYDRO_FILES["gauged"]["M0"] / "forecasts_gauged.npz"
    with np.load(reference, allow_pickle=True) as saved:
        issues = pd.DatetimeIndex(saved["time"])
    assert issues.is_unique and issues.is_monotonic_increasing and (issues.hour == 0).all()
    for protocol in v.PROTOCOLS:
        filename = "forecasts_gauged.npz" if protocol == "gauged" else "forecasts_ungauged.npz"
        hydro = [v.A / directory / filename for directory in v.HYDRO_FILES[protocol].values()]
        lstm = [v.A / directory / "forecasts.npz" for directory in v.LSTM_FILES[protocol]]
        for path in hydro + lstm:
            with np.load(path, allow_pickle=True) as saved:
                assert pd.DatetimeIndex(saved["time"]).equals(issues), path
    return dict(n=len(issues), first=str(issues[0]), last=str(issues[-1]))


def gauge_metadata():
    catalog = pd.read_csv(ROOT / "processed/gauges_public/gauges.csv", dtype={"gauge": str, "usgs_id": str})
    catalog = catalog.set_index("gauge").loc[v.STATIONS, ["usgs_id", "comid"]]
    geography = ROOT / "raw/geography/nhdplus_v21/extracted"
    flowlines, = geography.rglob("NHDFlowline.shp")
    reaches = gpd.read_file(flowlines, columns=["COMID", "REACHCODE"], ignore_geometry=True)
    reaches = reaches.set_index("COMID")
    code = reaches.REACHCODE.reindex(catalog.comid).to_numpy()
    catalog["reachcode"] = pd.Series(code, index=catalog.index, dtype="string")
    catalog["huc8"] = catalog.reachcode.str.slice(0, 8)
    nodes = pd.read_parquet(ROOT / "processed/graph_candidate/nodes.parquet", columns=["comid", "totdasqkm"])
    catalog["area_km2"] = catalog.comid.map(nodes.set_index("comid").totdasqkm)
    return catalog


def pbias(truth, forecast, scores, gauges):
    # Reproduce the NSE finite-pair mask, then sum the differences directly in float64.
    ok = np.isfinite(truth) & np.isfinite(forecast)
    obs = np.where(ok, truth, 0).astype(np.float64)
    sim = np.where(ok, forecast, 0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = 100 * (obs - sim).sum(axis=0) / obs.sum(axis=0)
    scored = np.isfinite(scores["nse"])[:, gauges]
    direct = np.where(scored, direct[:, gauges], np.nan)
    from_beta = 100 * (1 - scores["beta"][:, gauges])
    np.testing.assert_allclose(direct, from_beta, rtol=0, atol=1e-10, equal_nan=True)
    return dict(
        days15=float(np.nanmedian(v.days15(direct))), h6=float(np.nanmedian(direct[0])),
        h240=float(np.nanmedian(direct[39])), checked=int(scored.sum()),
        max_error=float(np.nanmax(np.abs(direct - from_beta))),
    )


def huc_bootstrap(diff, huc):
    # Resample the sorted units and count all gauges in each occurrence of a unit.
    _, index = np.unique(huc, return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=diff)
    draws = np.random.default_rng(0).integers(len(counts), size=(10_000, len(counts)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.percentile(means, [5, 95]).tolist()


def status(interval, row):
    # The paper checks equivalence first. Display the tighter margin when it also passes.
    if row.equivalent_0p01:
        return "Equivalent ±0.01"
    if row.equivalent_0p02:
        return "Equivalent ±0.02"
    lo, hi = interval
    return "Different" if row.wilcoxon_p_holm < 0.05 and (lo > 0 or hi < 0) else "Inconclusive"


def contrasts(scores, base, catalog, old):
    results = []
    for row in old.itertuples(index=False):
        a, b = row.contrast.split(" - ")
        assert (a in scores and b in scores) == (row.n > 0)
        if row.n == 0:
            continue
        sa, sb = scores[a], scores[b]
        paired = base & np.isfinite(sa["nse"][3]) & np.isfinite(sb["nse"][3])
        assert all(np.isfinite(s[metric][v.DAYS15][:, paired]).all() for s in (sa, sb) for metric in ("nse", "kge"))
        nse = (v.days15(sa["nse"]) - v.days15(sb["nse"]))[paired]
        kge = (v.days15(sa["kge"]) - v.days15(sb["kge"]))[paired]
        assert len(nse) == row.n and np.isfinite(nse).all() and np.isfinite(kge).all()
        gauge_ci = [row.ci5, row.ci95]
        np.testing.assert_allclose(v.boot_mean(nse), [row.mean_diff, *gauge_ci], rtol=0, atol=1e-12)
        huc_ci = huc_bootstrap(nse, catalog.huc8.to_numpy()[paired])
        mean, lo, hi = v.boot_mean(kge)
        results.append(dict(
            contrast=f"{MODEL[a]} − {MODEL[b]}", n=row.n, mean_kge=mean, kge_ci=[lo, hi],
            kge_p=v.wilcoxon_p(kge), gauge_ci=gauge_ci, huc_ci=huc_ci, nse_holm=row.wilcoxon_p_holm,
            gauge_status=status(gauge_ci, row), huc_status=status(huc_ci, row),
        ))
    for row, adjusted in zip(results, v.holm([row["kge_p"] for row in results]), strict=True):
        row["kge_holm"] = float(adjusted)
    return results


def annual_peaks(catalog):
    start, stop = pd.Timestamp(WATER_YEAR - 1, 10, 1), pd.Timestamp(WATER_YEAR, 10, 1)
    times = pd.date_range(start, stop, freq="6h", inclusive="left")
    rows = []
    for gauge in catalog.itertuples():
        path = ROOT / f"raw/camelsh/flow/{gauge.usgs_id}_hourly.nc"
        with xr.open_dataset(path) as source:
            hourly = source.streamflow.sel(time=slice(start, stop - pd.Timedelta(hours=1))).to_series()
        hourly = hourly.where(np.isfinite(hourly) & (hourly >= 0))
        hourly = hourly[~hourly.index.duplicated()]
        six_hour = hourly_to_six_hour(hourly, times)
        hourly_peak, six_hour_peak = float(hourly.max()), float(np.nanmax(six_hour))
        assert np.isfinite(six_hour_peak) and 0 <= six_hour_peak <= hourly_peak and hourly_peak > 0
        complete_bins = times[np.isfinite(six_hour)]
        matched_peak = float(hourly[hourly.index.floor("6h").isin(complete_bins)].max())
        rows.append(dict(
            usgs_id=gauge.usgs_id, area=gauge.area_km2, reduction=(hourly_peak - six_hour_peak) / hourly_peak,
            matched_reduction=(matched_peak - six_hour_peak) / matched_peak,
            coverage=float(np.isfinite(six_hour).mean()),
            peak_block_complete=hourly.idxmax().floor("6h") in complete_bins,
        ))
    results = pd.DataFrame(rows)
    assert np.isfinite(results.area).all() and not results.area.eq(200).any()
    groups = {}
    for name, group in results.groupby(np.where(results.area < 200, "below 200", "above 200")):
        largest = group.loc[group.reduction.idxmax()]
        groups[name] = dict(
            n=len(group), p95=float(group.reduction.quantile(0.95)), maximum=float(largest.reduction),
            max_usgs_id=largest.usgs_id, max_gauge_coverage=float(largest.coverage),
            max_gauge_peak_block_complete=bool(largest.peak_block_complete),
            min_coverage=float(group.coverage.min()), below_70pct=int(group.coverage.lt(0.70).sum()),
            peak_in_incomplete_block=int((~group.peak_block_complete).sum()),
            matched_p95=float(group.matched_reduction.quantile(0.95)), matched_max=float(group.matched_reduction.max()),
        )
    return dict(water_year=WATER_YEAR, groups=groups)


def leak_maxima():
    result = {}
    for precision, filename in (("FP32", "leak_check.csv"), ("BF16", "leak_check_bf16.csv")):
        saved = pd.read_csv(v.OUT / filename, float_precision="round_trip")
        columns = {
            "rerun": "rerun_max_abs_diff",
            "future": "A_future_obs_changed_max_abs_diff",
            "withheld": "B_withheld_true_flow_changed_max_abs_diff",
            "control": "control_upstream_hidden_target_max_abs_diff",
        }
        result[precision] = {name: dict(value=float(saved[col].max()), csv_line=int(saved[col].idxmax() + 2))
                             for name, col in columns.items()}
        result[precision]["cases"] = len(saved)
    return result


def main():
    result = dict(issues=check_issues(), protocols={})
    catalog = gauge_metadata()
    old = pd.read_csv(v.REPO / "reports/section5/s5_3_contrasts.csv", float_precision="round_trip")
    nwm = v.load_nwm()
    for p in v.PROTOCOLS:
        forecasts = v.load_protocol(p) | {"NWM": nwm}
        scores = {m: v.scores(*series) for m, series in forecasts.items()}
        base = np.isfinite(scores["M0"]["nse"][3])
        assert int(base.sum()) == v.N_GAUGES[p]
        assert all(np.isfinite(s["nse"][3, base]).all() for s in scores.values())
        assert catalog.reachcode[base].str.fullmatch(r"\d{14}").fillna(False).all()
        name = PROTOCOL[p]
        result["protocols"][name] = dict(
            n=int(base.sum()), huc_counts={key: int(n) for key, n in catalog.huc8[base].value_counts().sort_index().items()},
            pbias={MODEL[m]: pbias(*forecasts[m], scores[m], base) for m in ("M0", "LSTM", "NWM")},
            contrasts=contrasts(scores, base, catalog, old[old.protocol == name]),
        )
        if p == "gauged":
            result["six_hour"] = annual_peaks(catalog[base])
    result["leakage"] = leak_maxima()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

r"""Fit the wear-rate uncertainty from walk-forward errors (METHODOLOGY §34).

Reads analysis/figures/wear_errors_<year>.csv (from wear_errors.py), adds the
measurement noise of each race's own wear rate, and prints the fitted shared /
per-compound SDs that go in models/wear_uncertainty.py:WEAR_SD.

    .venv\Scripts\python.exe analysis/wear_uncertainty.py 2024 2025
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.eda import fit_stint_slopes  # noqa: E402
from f1se.models.wear_uncertainty import fit_wear_sd, measurement_var  # noqa: E402

FIG = PROJECT_ROOT / "analysis" / "figures"


def main(years: list[int]) -> dict:
    dry = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "dry_laps.parquet")
    err = pd.concat([pd.read_csv(FIG / f"wear_errors_{y}.csv") for y in years])
    mv = []
    for (y, r), race in dry[dry.year.isin(years)].groupby(["year", "round"]):
        sl = fit_stint_slopes(race.dropna(subset=["tyre_life", "lap_time_fuel_corr_s"]).assign(race="x"))
        if sl.empty:
            continue
        sl["compound"] = sl["compound"].astype(str)
        for c, g in sl.groupby("compound"):
            mv.append({"year": y, "round": r, "compound": c, "meas_var": measurement_var(g["slope_s_per_lap"])})
    err = err.merge(pd.DataFrame(mv), on=["year", "round", "compound"], how="left")
    fit = fit_wear_sd(err)
    print(f"{len(err)} race-compound errors from {years}: {fit}")
    return fit


if __name__ == "__main__":
    main([int(y) for y in sys.argv[1:]])

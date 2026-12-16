r"""Did following the engine's "pit now?" call gain places? (METHODOLOGY §37)

For every decision in analysis/figures/sc_pit_decisions_<year>.csv: the car's
position on the lap before the SC/VSC came out (FastF1 lap positions, from the
local cache) against where it finished. Cars that later retired are dropped.
Within each neutralisation, cars that did what the engine said are compared
with cars that didn't, so both faced the same race; the per-neutralisation
gaps are averaged, with a bootstrap interval over neutralisations. "Pitted vs
stayed out" in the same neutralisations is shown as the reference.

    .venv\Scripts\python.exe analysis/sc_pit_outcomes.py 2024 2025 2026
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import fastf1  # noqa: E402

from f1se.config import PROJECT_ROOT, enable_cache  # noqa: E402

FIG = PROJECT_ROOT / "analysis" / "figures"
FINISHED = {"Finished", "Lapped"}


def lap_positions(year: int, rnd: int) -> pd.DataFrame:
    s = fastf1.get_session(year, rnd, "R")
    s.load(laps=True, telemetry=False, weather=False, messages=False)
    return s.laps[["Driver", "LapNumber", "Position"]].rename(
        columns={"Driver": "driver", "LapNumber": "lap", "Position": "pos"})


def within(t: pd.DataFrame, flag: str, rng) -> tuple[float, float, float, int]:
    """Mean over neutralisations of (gain | flag) - (gain | not flag), with a 90% interval."""
    gaps = []
    for _, g in t.groupby(["year", "round", "lap"]):
        a, b = g[g[flag]], g[~g[flag]]
        if len(a) and len(b):
            gaps.append(a.gain.mean() - b.gain.mean())
    gaps = np.array(gaps)
    if not len(gaps):
        return np.nan, np.nan, np.nan, 0
    boot = [rng.choice(gaps, len(gaps)).mean() for _ in range(4000)]
    return gaps.mean(), *np.percentile(boot, [5, 95]), len(gaps)


def main(years: list[int]) -> None:
    enable_cache()
    res = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "results.parquet")
    dec = pd.concat([pd.read_csv(FIG / f"sc_pit_decisions_{y}.csv") for y in years], ignore_index=True)
    rows = []
    for (y, r), g in dec.groupby(["year", "round"]):
        pos = lap_positions(int(y), int(r))
        fin = res[(res.year == y) & (res["round"] == r)].set_index("driver")
        for _, d in g.iterrows():
            before = pos[(pos.driver == d.driver) & (pos.lap == d.lap - 1)]["pos"]
            if before.empty or pd.isna(before.iloc[0]) or d.driver not in fin.index:
                continue
            f = fin.loc[d.driver]
            if f["status"] not in FINISHED or pd.isna(f["position"]):
                continue
            rows.append({**d.to_dict(), "pos_before": int(before.iloc[0]), "finish": int(f["position"])})
        print(y, r, len(rows), flush=True)
    t = pd.DataFrame(rows)
    t["gain"] = t.pos_before - t.finish
    t["engine_says_pit"] = t.p_quicker > 0.5
    t["followed"] = t.engine_says_pit == t.pitted
    t.to_csv(FIG / "sc_pit_outcomes.csv", index=False)
    summarise(t)


def summarise(t: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    print(f"\n{len(t)} decisions by cars that finished; places gained, same neutralisation, 90% interval")
    for label, part in (("all", t), ("full safety car", t[t.kind == "SC"]), ("VSC", t[t.kind == "VSC"])):
        for period, years in (("2024-25", [2024, 2025]), ("2026", [2026])):
            p = part[part.year.isin(years)]
            f = within(p, "followed", rng)
            q = within(p, "pitted", rng)
            print(f"  {label:<16}{period:<8} followed the engine {f[0]:+.2f} ({f[1]:+.2f} to {f[2]:+.2f}), "
                  f"pitted {q[0]:+.2f} ({q[1]:+.2f} to {q[2]:+.2f})   [{f[3]} neutralisations, {len(p)} cars]")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summarise(pd.read_csv(FIG / "sc_pit_outcomes.csv"))
    else:
        main([int(y) for y in sys.argv[1:]])

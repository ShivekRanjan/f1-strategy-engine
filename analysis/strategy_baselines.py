r"""Baselines the strategy engine has to beat, from what the field already did (§27).

"Always one stop" ties the engine on 2026 (16/23). An external review proposed
a sharper bar: what the field did at this circuit before. Each baseline uses
only races before the one it predicts.

    .venv\Scripts\python.exe analysis/strategy_baselines.py
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from f1se.config import PROJECT_ROOT

PROC = PROJECT_ROOT / "data" / "processed"


def field_stops() -> pd.DataFrame:
    """The stop count most of the field ran, per race (same rule as the backtest)."""
    d = pd.read_parquet(PROC / "dry_laps.parquet")
    rows = []
    for (y, r), race in d.groupby(["year", "round"]):
        stops = race.groupby("driver", observed=True)["stint"].nunique() - 1
        rows.append({"year": int(y), "round": int(r), "race": str(race["event_name"].iloc[0]),
                     "field": int(Counter(stops).most_common(1)[0][0])})
    return pd.DataFrame(rows).sort_values(["year", "round"]).reset_index(drop=True)


def baselines(f: pd.DataFrame) -> pd.DataFrame:
    out = f.copy()
    last_here, history_here, previous = [], [], []
    for i, row in f.iterrows():
        past = f.iloc[:i]
        here = past[past["race"] == row["race"]]
        last_here.append(int(here["field"].iloc[-1]) if len(here) else 1)
        history_here.append(int(Counter(here["field"]).most_common(1)[0][0]) if len(here) else 1)
        previous.append(int(past["field"].iloc[-1]) if len(past) else 1)
    out["always_one"] = 1
    out["last_here"] = last_here
    out["history_here"] = history_here
    out["previous_race"] = previous
    return out


def score(t: pd.DataFrame, cols: list[str]) -> dict[str, str]:
    return {c: f"{int((t[c] == t['field']).sum())}/{len(t)}" for c in cols}


def main() -> None:
    t = baselines(field_stops())
    cols = ["always_one", "last_here", "history_here", "previous_race"]
    eng_fp = PROJECT_ROOT / "analysis" / "figures" / "backtest_2026_full.csv"
    s26 = t[t.year == 2026].copy()
    if eng_fp.exists():
        e = pd.read_csv(eng_fp)
        s26 = s26.merge(e[["round", "engine_stops"]], on="round", how="left")
        s26["engine"] = s26["engine_stops"]
        cols = ["engine", *cols]
    print("2026 (23 races), matches with the field's stop count:")
    for c, v in score(s26, cols).items():
        print(f"  {c:<14} {v}")
    print("\n2024-25 (each with earlier seasons to learn from):")
    for c, v in score(t[t.year.isin([2024, 2025])], cols[-4:]).items():
        print(f"  {c:<14} {v}")
    t.to_csv(PROJECT_ROOT / "analysis" / "figures" / "strategy_baselines.csv", index=False)
    if "engine" in s26:
        both = s26[["race", "field", "engine", "last_here", "history_here"]]
        print("\n2026 races where the engine and 'last time here' disagree:")
        print(both[both.engine != both.last_here].to_string(index=False))
    np.seterr(all="ignore")


if __name__ == "__main__":
    main()

"""When the field usually makes its first stop at a circuit (METHODOLOGY §31-32).

The single-car engine stops about seven laps later than the field (§31): it
can't see rivals, so it can't value the undercut or the cost of rejoining in
traffic. The field's own history at a circuit is the baseline it lost to, and
the multi-car pit-lap choice uses it for when rivals stop.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def first_stop_table(race_laps: pd.DataFrame, dry_laps: pd.DataFrame) -> pd.DataFrame:
    """One row per race: total laps, the field's median first pit lap (all
    stops, and green-flag stops only), whether it ran dry, and the first stop as
    a share of race distance. Laps 1-2 are excluded as damage stops."""
    pits = race_laps[race_laps["is_pit_in_lap"].fillna(False) & (race_laps["lap_number"] > 2)]
    first = pits.sort_values("lap_number").groupby(["year", "round", "driver"]).head(1)
    # no safety car (4, 5) or VSC (6, 7) on the pit lap; local yellows still count as racing
    green = first[~first["track_status"].astype(str).str.contains("[4567]")]
    out = race_laps.groupby(["year", "round"]).agg(event_name=("event_name", "first"),
                                                   total=("lap_number", "max")).reset_index()
    out = out.merge(first.groupby(["year", "round"])["lap_number"].median().rename("first_all"),
                    on=["year", "round"], how="left")
    out = out.merge(green.groupby(["year", "round"])["lap_number"].median().rename("first_green"),
                    on=["year", "round"], how="left")
    # a race where most of the field shows no dry stops was wet (or red-flagged
    # into free tyre changes): its pit laps say nothing about dry timing
    stops = (dry_laps.groupby(["year", "round", "driver"], observed=True)["stint"].nunique() - 1)
    mode = stops.groupby(level=[0, 1]).agg(lambda s: s.value_counts().idxmax())
    out["dry"] = [mode.get((y, r), 0) > 0 for y, r in zip(out["year"], out["round"])]
    out["share"] = out["first_all"] / out["total"]
    return out


def history_first_stop(table: pd.DataFrame, season: int, rnd: int, track: str, total: int) -> float:
    """The field's usual first-stop lap here: the median share of race distance
    over earlier dry editions at this circuit, or over all earlier dry races at
    a circuit with no dry history."""
    past = table[((table.year < season) | ((table.year == season) & (table["round"] < rnd)))
                 & table.dry & table.share.notna()]
    here = past[past.event_name == track]
    share = here["share"].median() if len(here) else past["share"].median()
    return float(np.round(share * total, 1))

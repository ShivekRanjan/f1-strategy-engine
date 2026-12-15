"""What the starting tyre is worth at the start, and when safety cars come (METHODOLOGY §33).

The single-car engine prices a race as a sum of stints, and that sum doesn't
depend on their order: "hard to lap 38, then soft" costs the same as "soft to
lap 20, then hard" to within a tenth over a whole race. So which tyre goes
first, and with it whether the stop is early or late, was decided by noise.
The engine started on hards in 39% of its 2026 plans; the field, 8%.

Two measured effects break the tie the way the field does:

* **start effect**: lap 1 from a standing start is where a softer tyre's grip
  shows. Measured against medium starters in the same race from the same grid
  area, beyond the compound's ordinary pace gap on laps 2-3. The engine's lap
  data begins at lap 2, so it never saw this.
* **safety-car timing**: neutralisations cluster early (a lap-1 incident is the
  commonest single cause). The hazard model was constant per lap. A race-phase
  profile keeps each track's expected count and moves the timing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
PHASES = 4                  # race quarters for the safety-car profile
MIN_STARTERS = 30           # per compound, else no effect is claimed


def _lap_deltas(race_laps: pd.DataFrame, dry: pd.DataFrame, results: pd.DataFrame,
                lap: int) -> dict[str, float]:
    """Seconds vs medium starters on ``lap``, same race and grid (green laps only)."""
    start = (dry[dry["stint"] == 1].groupby(["year", "round", "driver"], observed=True)["compound"]
             .first().astype(str).rename("start").reset_index())
    own = (dry.groupby(["year", "round", "driver"], observed=True)["lap_time_s"].median()
           .rename("own").reset_index())
    d = race_laps[(race_laps["lap_number"] == lap)
                  & race_laps["track_status"].astype(str).str.fullmatch("1")
                  & race_laps["lap_time_s"].notna()]
    d = (d.merge(start, on=["year", "round", "driver"]).merge(own, on=["year", "round", "driver"])
         .merge(results[["year", "round", "driver", "grid"]], on=["year", "round", "driver"]))
    d = d[d["start"].isin(COMPOUNDS) & d["grid"].notna() & d["own"].notna()]
    if d.empty:
        return {}
    race = d["year"].astype(str) + "-" + d["round"].astype(str)
    y = (d["lap_time_s"] - d["own"]) - (d["lap_time_s"] - d["own"]).groupby(race).transform("mean")
    g = d["grid"].clip(1, 22).astype(float)
    cols = [g - g.groupby(race).transform("mean")]
    names = []
    for c in ("SOFT", "HARD"):
        x = (d["start"] == c).astype(float)
        cols.append(x - x.groupby(race).transform("mean"))
        names.append(c)
    b = np.linalg.lstsq(np.column_stack(cols), y.to_numpy(), rcond=None)[0]
    n = d["start"].value_counts()
    return {c: float(b[i + 1]) for i, c in enumerate(names) if n.get(c, 0) >= MIN_STARTERS}


def fit_start_effect(race_laps: pd.DataFrame, dry: pd.DataFrame, results: pd.DataFrame) -> dict[str, float]:
    """Extra seconds on lap 1 by starting compound, relative to mediums (0), beyond
    that compound's ordinary gap on laps 2-3 (which the pace model already has)."""
    l1 = _lap_deltas(race_laps, dry, results, 1)
    later = [_lap_deltas(race_laps, dry, results, k) for k in (2, 3)]
    out = {"MEDIUM": 0.0}
    for c, v in l1.items():
        usual = [x[c] for x in later if c in x]
        out[c] = round(float(np.clip(v - (np.mean(usual) if usual else 0.0), -3.0, 3.0)), 3)
    return out


def fit_sc_phase_profile(race_laps: pd.DataFrame) -> tuple[float, ...] | None:
    """Relative safety-car/VSC hazard per race quarter (mean 1), from deployments:
    the first lap of each neutralised spell, where most of the field ran under it."""
    st = (race_laps.groupby(["year", "round", "lap_number"])["track_status"]
          .agg(lambda s: s.astype(str).str.contains("4|5|6|7").mean() > 0.5).rename("neut").reset_index())
    st = st.sort_values(["year", "round", "lap_number"])
    prev = st.groupby(["year", "round"])["neut"].shift(1, fill_value=False)
    starts = st[st["neut"] & ~prev]
    if len(starts) < 20:
        return None
    total = st.groupby(["year", "round"])["lap_number"].transform("max")[starts.index]
    phase = np.minimum((starts["lap_number"] - 1) / total * PHASES, PHASES - 1).astype(int)
    share = np.bincount(phase, minlength=PHASES) / len(phase)
    return tuple(round(float(x), 3) for x in share * PHASES)

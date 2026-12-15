"""One name per team, whichever source a pull came from.

F1's own timing feed (FastF1 with live timing) and the public Ergast/Jolpica
API name some teams differently: "Red Bull Racing" vs "Red Bull", "Racing
Bulls" vs "RB F1 Team". GitHub's runners can't reach the timing feed, so the
weekly refresh falls back to Ergast names. In December 2026 that re-pulled the
whole 2026 season under the other names, and every team-continuity feature
(podium team form, the forecaster's team pace) saw Alpine, Red Bull and
Racing Bulls as new teams. Everything is mapped to the timing-feed names, which
the lap data already uses.
"""
from __future__ import annotations

import pandas as pd

TEAM_ALIASES = {
    "Red Bull": "Red Bull Racing",
    "Alpine F1 Team": "Alpine",
    "Cadillac F1 Team": "Cadillac",
    "Sauber": "Kick Sauber",
    "Haas": "Haas F1 Team",
}


def _racing_bulls(year: int | None) -> str:
    # the timing feed called the team "RB" in 2024 and "Racing Bulls" from 2025
    return "RB" if year == 2024 else "Racing Bulls"


def canonical_team(name, year: int | None = None):
    """The timing-feed name for ``name`` in season ``year``."""
    if name is None or name is pd.NA or (isinstance(name, float) and pd.isna(name)):
        return name
    name = str(name)
    if name in ("RB F1 Team", "Visa Cash App RB", "RB", "Racing Bulls"):
        return _racing_bulls(year) if year is not None else name
    return TEAM_ALIASES.get(name, name)


def canonical_teams(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` with its ``team`` column (if any) mapped to the canonical names."""
    if "team" not in df.columns:
        return df
    out = df.copy()
    years = out["year"] if "year" in out.columns else pd.Series([None] * len(out), index=out.index)
    out["team"] = pd.Series([canonical_team(t, None if pd.isna(y) else int(y))
                             for t, y in zip(out["team"], years)], index=out.index, dtype="string")
    return out

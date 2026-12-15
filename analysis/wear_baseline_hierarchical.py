r"""Does the engine's wear model beat a plain hierarchical regression? (METHODOLOGY §30)

The review asked for a hierarchical linear model as the tyre-degradation
baseline. Each stint's wear rate (s/lap, from fuel-corrected laps) is modelled
as

    slope = compound-and-era mean + track effect + track-by-compound effect + noise

with both effects shrunk toward zero by how much data backs them (empirical
Bayes; variances estimated from the training stints by the method of
moments). No practice data, no recency weighting, no floor at zero: the plain
version of what the engine does.

Scored exactly like the engine in backtest_2026_season.py: for every 2026
race, fitted on stints from earlier races only, the error between predicted
and measured median wear per compound, averaged per race.

    .venv\Scripts\python.exe analysis/wear_baseline_hierarchical.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.eda import fit_stint_slopes  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"
COMPS = ["SOFT", "MEDIUM", "HARD"]
SLOPE_CLIP = 0.5    # s/lap: stint fits beyond this are artefacts (traffic, a fault), not wear


def stints(dry: pd.DataFrame) -> pd.DataFrame:
    s = fit_stint_slopes(dry.dropna(subset=["tyre_life", "lap_time_fuel_corr_s"])
                         .assign(race=dry["event_name"]))
    s = s[s["slope_s_per_lap"].abs() <= SLOPE_CLIP].copy()
    s["compound"] = s["compound"].astype(str)
    s["era"] = (s["year"] >= 2026).astype(int)
    return s


def _shrunk_means(resid: pd.Series, groups: pd.Series, sigma2: float) -> tuple[dict, float]:
    """Group means of ``resid`` shrunk by tau^2 / (tau^2 + sigma^2 / n), tau^2 by moments."""
    g = resid.groupby(groups)
    mean, n = g.mean(), g.size()
    tau2 = max(float(mean.var(ddof=1)) - float(np.mean(sigma2 / n)), 1e-8) if len(mean) > 1 else 1e-8
    return (mean * tau2 / (tau2 + sigma2 / n)).to_dict(), tau2


class HierarchicalWear:
    def __init__(self, train: pd.DataFrame, era: int):
        self.era = era
        same = train[train["era"] == era]
        # compound mean for this era; an era with no stints of a compound yet
        # (2026 round 1) falls back to the other era's
        self.mu = train.groupby("compound")["slope_s_per_lap"].mean().to_dict()
        self.mu.update(same.groupby("compound")["slope_s_per_lap"].mean().to_dict())
        r = train["slope_s_per_lap"] - train["compound"].map(self.mu)
        cell = train["race"] + "|" + train["compound"]
        sigma2 = float(r.groupby(cell).var(ddof=1).dropna().mean())     # stint-to-stint noise
        self.u, _ = _shrunk_means(r, train["race"], sigma2)
        r2 = r - train["race"].map(self.u)
        self.v, _ = _shrunk_means(r2, cell, sigma2)

    def slope(self, compound: str, track: str) -> float:
        return (self.mu.get(compound, np.nan) + self.u.get(track, 0.0)
                + self.v.get(f"{track}|{compound}", 0.0))


def main() -> None:
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    all_st = stints(dry)
    engine = pd.read_csv(FIG / "backtest_2026_full.csv").set_index("round")
    rows = []
    for rnd in engine.index:
        race = dry[(dry.year == 2026) & (dry["round"] == rnd)]
        track = str(race["event_name"].iloc[0])
        # target: identical to backtest_2026_season.py (median of this race's stint slopes)
        med = fit_stint_slopes(race.assign(race=track)).groupby("compound")["slope_s_per_lap"].median()
        med.index = med.index.astype(str)
        train = all_st[(all_st.year < 2026) | ((all_st.year == 2026) & (all_st["round"] < rnd))]
        hier = HierarchicalWear(train, era=1)
        pooled = train[train.era == 1] if (train.era == 1).any() else train
        pooled_mu = pooled.groupby("compound")["slope_s_per_lap"].mean()
        comps = [c for c in COMPS if c in med.index]
        rows.append({
            "round": rnd, "race": track,
            "engine": engine.loc[rnd, "deg_mae"],
            "hierarchical": float(np.mean([abs(med[c] - hier.slope(c, track)) for c in comps])),
            "compound_mean": float(np.mean([abs(med[c] - pooled_mu.get(c, np.nan)) for c in comps])),
        })
    t = pd.DataFrame(rows)
    t.to_csv(FIG / "wear_baseline_hierarchical_2026.csv", index=False)
    print(t.round(4).to_string(index=False))
    print(f"\n2026 wear error, s/lap, mean over {len(t)} races (walk-forward):")
    for c in ("engine", "hierarchical", "compound_mean"):
        print(f"  {c:<14} {t[c].mean():.4f}")
    print(f"  engine better than hierarchical in {int((t.engine < t.hierarchical).sum())}/{len(t)} races")
    d = (t.hierarchical - t.engine).to_numpy()
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
    print(f"  hierarchical minus engine: {d.mean():+.4f} (95% bootstrap {np.percentile(boot, 2.5):+.4f}"
          f" to {np.percentile(boot, 97.5):+.4f})")


if __name__ == "__main__":
    main()

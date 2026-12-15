"""How wrong the wear rates are before a race (METHODOLOGY §34).

The engine's per-compound wear rate is an estimate. Against what each race
then showed (walk-forward, ``analysis/wear_errors.py``), it is off by a typical
0.04-0.08 s/lap. Part of that is noise in the race's own measurement (a
median of a handful of stints); the rest is the engine's real error, split
into a part every compound shares (the track surprised everyone) and a part
per compound. ``WEAR_SD`` holds those two parts, pooled across compounds,
fitted on 2024-25 only by ``analysis/wear_uncertainty.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPOUNDS = ("SOFT", "MEDIUM", "HARD")

# Fitted on 2024-25 walk-forward errors (45 races); s/lap per lap of tyre age.
WEAR_SD = {"shared": 0.056, "own": 0.026}


def measurement_var(stint_slopes: pd.Series, n_boot: int = 2000, seed: int = 0) -> float:
    """Bootstrap variance of a race's median stint slope (the "actual" wear rate)."""
    v = stint_slopes.dropna().to_numpy()
    if len(v) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    return float(np.median(rng.choice(v, (n_boot, len(v))), axis=1).var())


def fit_wear_sd(errors: pd.DataFrame) -> dict:
    """Shared and per-compound error SDs from walk-forward errors.

    ``errors`` has one row per race x compound: ``year, round, compound, error,
    meas_var``. The shared part is the average covariance between two
    compounds' errors in the same race; per-compound is what is left of each
    compound's error variance after measurement noise and the shared part,
    pooled across compounds.
    """
    w = errors.pivot_table(index=["year", "round"], columns="compound", values="error")
    covs, ns = [], []
    for i, a in enumerate(w.columns):
        for b in w.columns[i + 1:]:
            pair = w[[a, b]].dropna()
            if len(pair) >= 5:
                covs.append(pair.cov().iloc[0, 1])
                ns.append(len(pair))
    shared = max(float(np.average(covs, weights=ns)), 0.0) if covs else 0.0
    true_var = errors.groupby("compound").apply(
        lambda g: g["error"].var() - g["meas_var"].mean(), include_groups=False)
    own = max(float(true_var.mean()) - shared, 0.0)
    return {"shared": round(shared ** 0.5, 3), "own": round(own ** 0.5, 3)}


def as_sd(params: dict | None) -> dict | None:
    """``{"shared", "own"}`` to the optimiser's ``{"shared", SOFT, MEDIUM, HARD}``."""
    if not params:
        return None
    return {"shared": params["shared"], **{c: params["own"] for c in COMPOUNDS}}

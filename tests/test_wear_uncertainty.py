"""Wear-rate uncertainty in the simulator (METHODOLOGY §34)."""
import numpy as np
import pandas as pd

from f1se.models.wear_uncertainty import as_sd, fit_wear_sd
from f1se.sim.optimize import age_exposure, recommend_strategy, wear_draws
from f1se.sim.simulate import Strategy


def pace(c, age, lap):
    return {"SOFT": 0.0, "MEDIUM": 0.3, "HARD": 0.6}[c] + 0.05 * age


def test_age_exposure_sums_tyre_age_per_compound():
    e = age_exposure(Strategy(("MEDIUM", "HARD"), (20,)), 50)
    assert e[0] == 0 and e[1] > 0 and e[2] > 0
    assert e[2] > e[1]                       # longer stint -> more lap-ages


def test_wear_draws_have_the_shared_and_own_spread():
    d = wear_draws(as_sd({"shared": 0.05, "own": 0.02}), 200_000, 0)
    cov = np.cov(d.T)
    assert np.allclose(np.diag(cov), 0.05**2 + 0.02**2, rtol=0.03)
    assert np.isclose(cov[0, 1], 0.05**2, rtol=0.05)          # compounds move together


def test_exact_rates_are_unchanged_and_uncertainty_softens_a_close_call():
    plans = [Strategy(("MEDIUM", "HARD"), (25,)), Strategy(("SOFT", "MEDIUM", "HARD"), (15, 32))]
    kw = dict(candidates=plans, n_runs=4000, screen_runs=0, top_k=2, pit_loss_s=21.0)
    exact = recommend_strategy(55, pace, **kw)
    same = recommend_strategy(55, pace, wear_sd=None, **kw)
    assert exact.shortlist == same.shortlist
    unsure = recommend_strategy(55, pace, wear_sd=as_sd({"shared": 0.06, "own": 0.03}), **kw)
    p_exact = exact.shortlist[1]["win_prob_vs_best"]
    p_unsure = unsure.shortlist[1]["win_prob_vs_best"]
    assert p_unsure > p_exact                # less certain the best plan wins


def test_fit_recovers_shared_and_own_parts():
    rng = np.random.default_rng(1)
    rows = []
    for r in range(400):
        shared = rng.normal(0, 0.05)
        for c in ("SOFT", "MEDIUM", "HARD"):
            rows.append({"year": 2024, "round": r, "compound": c,
                         "error": shared + rng.normal(0, 0.03) + rng.normal(0, 0.02), "meas_var": 0.02**2})
    fit = fit_wear_sd(pd.DataFrame(rows))
    assert abs(fit["shared"] - 0.05) < 0.006 and abs(fit["own"] - 0.03) < 0.006

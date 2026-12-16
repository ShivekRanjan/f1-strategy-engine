"""In-race re-optimisation — "given where we are NOW, what should we do?"

The Phase 4 optimiser plans from lights-out. This re-plans from the *current*
race state (lap now, current tyre and its age, compounds already used, optional
safety car), recommending the best strategy for the laps that remain. It's the
brain behind the live/replay predictor: feed it the current state each lap and it
re-decides. Reuses the same vectorised simulator core and common-random-numbers
comparison as the full-race optimiser.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from f1se.sim.optimize import DRY_COMPOUNDS, OBJECTIVES
from f1se.sim.safety_car import SafetyCarModel
from f1se.sim.simulate import PaceFn, draw_scenarios, race_totals


@dataclass(frozen=True)
class RaceState:
    """Where the car is right now."""

    total_laps: int
    current_lap: int                       # laps completed
    current_compound: str
    tyre_age: int                          # age of the tyres currently fitted
    compounds_used: tuple[str, ...] = ()   # distinct compounds used so far (incl. current)
    # One entry per stint actually run, in order, including the current one —
    # so ("MEDIUM", "HARD", "MEDIUM") means two MEDIUM *sets* are gone.
    # ``compounds_used`` is deliberately the distinct set (it answers the
    # two-compound rule); counting tyre sets needs the repeats, which that
    # throws away. Empty means "unknown", and set limits are then not enforced
    # rather than silently enforced against a wrong count.
    stints_used: tuple[str, ...] = ()

    @property
    def laps_remaining(self) -> int:
        return self.total_laps - self.current_lap


@dataclass(frozen=True)
class RemainingPlan:
    """A plan for the rest of the race: future pit laps + the compound at each."""

    future_pits: tuple[int, ...]
    future_compounds: tuple[str, ...]      # one per future pit (the tyre fitted)

    def __post_init__(self):
        if len(self.future_pits) != len(self.future_compounds):
            raise ValueError("future_pits and future_compounds must align")


def remaining_arrays(state: RaceState, plan: RemainingPlan, pace_fn: PaceFn):
    """Per-remaining-lap green lap time + pit mask for laps current_lap+1..total."""
    bounds = [state.current_lap, *plan.future_pits, state.total_laps]
    comps = [state.current_compound, *plan.future_compounds]
    pit_set = set(plan.future_pits)
    green, pit = [], []
    for k, comp in enumerate(comps):
        for lap in range(bounds[k] + 1, bounds[k + 1] + 1):
            # The ongoing stint (k==0) continues ageing; later stints start fresh.
            age = state.tyre_age + (lap - state.current_lap) if k == 0 else lap - bounds[k]
            green.append(pace_fn(comp, age, lap))
            pit.append(lap in pit_set)
    return np.array(green, dtype=float), np.array(pit, dtype=bool)


def enumerate_remaining(
    state: RaceState,
    *,
    compounds: tuple[str, ...] = DRY_COMPOUNDS,
    max_future_stops: int = 2,
    pit_grid_step: int = 2,
    min_stint: int = 6,
    max_stint: dict[str, int] | None = None,
    max_sets: dict[str, int] | None = None,
) -> list[RemainingPlan]:
    """Generate legal remaining plans from the current state.

    Enforces: future stints within [min_stint, max_stint[compound]]; the ongoing
    stint's total length capped too; the dry-race rule that >=2 distinct
    compounds are used across the *whole* race (counting what's already been
    run); and, when ``state.stints_used`` is known, that the plan doesn't call
    for more sets of a compound than remain — sets already burned earlier in
    *this* race count against the allowance, which is what makes the mid-race
    version stricter than the pre-race one.
    """
    used = set(state.compounds_used) | {state.current_compound}
    # Sets already consumed. Without a stint history we can't count them, so the
    # limit is left unenforced rather than applied to a number we know is wrong.
    spent: dict[str, int] = {}
    if max_sets is not None and state.stints_used:
        for c in state.stints_used:
            spent[c] = spent.get(c, 0) + 1

    def sets_ok(seq) -> bool:
        if max_sets is None or not state.stints_used:
            return True
        need = dict(spent)
        for c in seq:
            need[c] = need.get(c, 0) + 1
        return all(n <= max_sets.get(c, 10**9) for c, n in need.items())
    cur, total = state.current_lap, state.total_laps
    # First pit can be as early as next lap once the *ongoing* stint has already
    # reached min_stint (it's been running tyre_age laps). min_stint only gates
    # the length of fresh future stints (handled in stints_ok) — it must not
    # force a worn current tyre to stay out, which can leave NO legal plan when
    # the current compound is near its max stint.
    grid_start = cur + max(1, min_stint - state.tyre_age)
    grid = list(range(grid_start, total - min_stint + 1, pit_grid_step))
    plans: list[RemainingPlan] = []

    def ongoing_ok(first_pit: int) -> bool:
        length = state.tyre_age + (first_pit - cur)
        return max_stint is None or length <= max_stint.get(state.current_compound, 10**9)

    def stints_ok(pits, seq) -> bool:
        bounds = [cur, *pits, total]
        for i in range(1, len(bounds) - 1):           # future stints (after a pit)
            length = bounds[i + 1] - bounds[i]
            if length < min_stint:
                return False
            if max_stint and length > max_stint.get(seq[i - 1], 10**9):
                return False
        return True

    # Option: no more stops (only legal if the 2-compound rule is already met).
    if len(used) >= 2:
        plans.append(RemainingPlan((), ()))

    for n_stops in range(1, max_future_stops + 1):
        seqs = list(product(compounds, repeat=n_stops))
        for pits in combinations(grid, n_stops):
            if not ongoing_ok(pits[0]):
                continue
            for seq in seqs:
                if len(used | set(seq)) < 2:           # whole-race 2-compound rule
                    continue
                if not sets_ok(seq):                   # enough fresh sets left?
                    continue
                if stints_ok(pits, seq):
                    plans.append(RemainingPlan(tuple(pits), tuple(seq)))
    return plans


@dataclass(frozen=True)
class InRaceRecommendation:
    best: RemainingPlan
    best_samples: np.ndarray
    shortlist: list[dict]
    n_evaluated: int


def recommend_remaining(
    state: RaceState,
    pace_fn: PaceFn,
    *,
    sc_model: SafetyCarModel | None = None,
    objective: str = "mean",
    n_runs: int = 2000,
    seed: int = 0,
    top_k: int = 5,
    pit_loss_s: float = 21.0,
    pit_loss_sc_s: float = 11.0,
    sc_lap_factor: float = 1.4,
    pace_noise_s: float = 0.3,
    **enum_kwargs,
) -> InRaceRecommendation:
    """Recommend the best plan for the remaining laps, with uncertainty."""
    score_fn = OBJECTIVES[objective]
    plans = enumerate_remaining(state, **enum_kwargs)
    if not plans:
        raise ValueError("no legal remaining plans from this state")

    rem = state.laps_remaining
    sc_mask, noise = draw_scenarios(rem, n_runs, sc_model=sc_model,
                                    pace_noise_s=pace_noise_s, seed=seed)

    totals = np.empty((len(plans), n_runs))
    for i, plan in enumerate(plans):
        green, pit = remaining_arrays(state, plan, pace_fn)
        totals[i] = race_totals(green, pit, sc_mask, noise, pit_loss_s=pit_loss_s,
                                pit_loss_sc_s=pit_loss_sc_s, sc_lap_factor=sc_lap_factor)

    scores = np.array([score_fn(totals[i]) for i in range(len(plans))])
    order = np.argsort(scores)
    best_i = int(order[0])

    def _label(p: RemainingPlan) -> str:
        if not p.future_pits:
            return "stay out (no more stops)"
        return " then ".join(f"lap {lp}->{c}" for lp, c in zip(p.future_pits, p.future_compounds))

    shortlist = [{
        "rank": r + 1,
        "plan": _label(plans[i]),
        "future_pits": list(plans[i].future_pits),
        "future_compounds": list(plans[i].future_compounds),
        "mean_remaining_s": float(np.mean(totals[i])),
        "win_prob_vs_best": float(np.mean(totals[i] < totals[best_i])),
    } for r, i in enumerate(order[:top_k])]

    return InRaceRecommendation(
        best=plans[best_i], best_samples=totals[best_i],
        shortlist=shortlist, n_evaluated=len(plans),
    )


def pit_now_margin(
    state: RaceState,
    pace_fn: PaceFn,
    *,
    neutral: int,
    sc_model: SafetyCarModel | None = None,
    n_runs: int = 400,
    seed: int = 0,
    pit_loss_s: float = 21.0,
    pit_loss_sc_s: float = 11.0,
    sc_lap_factor: float = 1.4,
    max_future_stops: int = 2,
    **enum_kwargs,
) -> dict | None:
    """A safety car (``neutral=2``) or VSC (``1``) is out on the coming lap: pit now or stay out?

    The best plan that pits this lap against the best that doesn't, over the
    same sampled races with the neutralisation held for its typical length.
    ``margin_s`` > 0 means pitting now is quicker on the car's own clock.
    ``discount_s`` is what the neutralisation takes off this stop's price; if
    rivals pit too, only part of it is a gain over them, so a decision rule can
    use ``margin_s - rho * discount_s`` without re-simulating (METHODOLOGY §36).
    """
    from functools import lru_cache

    from f1se.sim.safety_car import VSC_PIT_LOSS_FRACTION

    pace_fn = lru_cache(maxsize=None)(pace_fn)     # thousands of plans share the same laps
    rem = state.laps_remaining
    if rem < 2:
        return None
    sc_mask, noise = draw_scenarios(rem, n_runs, sc_model=sc_model, seed=seed)
    hold = sc_model.mean_duration if (sc_model and neutral == 2) else (
        sc_model.vsc_mean_duration if sc_model else 3)
    sc_mask[:, :max(1, min(hold, rem))] = neutral
    now = state.current_lap + 1

    def totals(plans: list[RemainingPlan]) -> np.ndarray:
        out = np.empty((len(plans), n_runs))
        for i, p in enumerate(plans):
            g, m = remaining_arrays(state, p, pace_fn)
            out[i] = race_totals(g, m, sc_mask, noise, pit_loss_s=pit_loss_s,
                                 pit_loss_sc_s=pit_loss_sc_s, sc_lap_factor=sc_lap_factor)
        return out

    later = [p for p in enumerate_remaining(state, max_future_stops=max_future_stops, **enum_kwargs)
             if not p.future_pits or p.future_pits[0] > now]
    pit_now = []
    for c in DRY_COMPOUNDS:
        after = RaceState(state.total_laps, now, c, 0,
                          tuple(set(state.compounds_used) | {state.current_compound, c}),
                          stints_used=(*state.stints_used, c) if state.stints_used else ())
        for p in enumerate_remaining(after, max_future_stops=max_future_stops - 1, **enum_kwargs):
            pit_now.append(RemainingPlan((now, *p.future_pits), (c, *p.future_compounds)))
    if not later or not pit_now:
        return None
    t_later, t_now = totals(later), totals(pit_now)
    i_l, i_n = int(t_later.mean(axis=1).argmin()), int(t_now.mean(axis=1).argmin())
    price = pit_loss_sc_s if neutral == 2 else pit_loss_s * VSC_PIT_LOSS_FRACTION
    return {
        "margin_s": float(t_later[i_l].mean() - t_now[i_n].mean()),
        "discount_s": float(pit_loss_s - price),
        "p_pit_now_quicker": float(np.mean(t_now[i_n] < t_later[i_l])),
        "pit_now": {"compound": pit_now[i_n].future_compounds[0], "plan": list(pit_now[i_n].future_pits)},
        "stay_out": {"plan": list(later[i_l].future_pits), "compounds": list(later[i_l].future_compounds)},
    }

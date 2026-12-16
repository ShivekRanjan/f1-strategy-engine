"""StrategyEngine — the orchestration layer the API and UI both call.

This is where the pieces are assembled: the fitted degradation model, the
per-track safety-car and pit-loss calibrations, the stint-length guards, and the
optimiser. It exposes a small, JSON-friendly surface (:meth:`recommend`,
:meth:`simulate`, :meth:`race_info`, :meth:`tracks`).

Keeping this in the package — not in ``api.py`` or the React frontend — is the
architecture rule: those are thin presentation layers; all engine logic lives
here so it's tested once and reused by both. Build via :meth:`from_processed`
(loads the parquet datasets) or construct directly from components in tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from f1se.config import PROJECT_ROOT
from f1se.eda import compound_set_limits, compound_stint_limits, estimate_pit_loss
from f1se.models.censoring import AvoidancePrior
from f1se.models.cliff import CliffPrior
from f1se.models.degradation import DegradationModel, fit_linear_baseline
from f1se.models.overtaking import OvertakingPrior
from f1se.models.thermal import ThermalPrior
from f1se.models.wear_uncertainty import WEAR_SD, as_sd
from f1se.sim.optimize import recommend_strategy
from f1se.sim.safety_car import SafetyCarModel, calibrate_per_track, vsc_era_ratio
from f1se.sim.simulate import Strategy, pace_fn_from_model, simulate_race

DEFAULT_PIT_LOSS_S = 21.0


@dataclass
class StrategyEngine:
    """Assembled strategy engine over a fitted model + per-track calibrations."""

    deg_model: DegradationModel
    total_laps_by_track: dict[str, int]
    deg_model_2026: DegradationModel | None = None
    sc_models: dict[str, SafetyCarModel] = field(default_factory=dict)
    pit_loss_by_track: dict[str, float] = field(default_factory=dict)
    stint_limits: dict[str, int] = field(default_factory=dict)
    # Max stints per compound a team could actually field (finite tyre sets).
    set_limits: dict[str, int] = field(default_factory=dict)
    global_sc: SafetyCarModel = field(default_factory=SafetyCarModel)
    global_pit_loss: float = DEFAULT_PIT_LOSS_S
    well_sampled_tracks: set = field(default_factory=set)
    # Lap data + next-lap forecaster, kept so the API can serve the race-replay
    # views and the LSTM nowcast (None for component-built engines in tests).
    laps: pd.DataFrame | None = None
    forecaster: object | None = None
    # Track-position prior — the per-stop cost the free-air sim omits.
    overtaking: OvertakingPrior = field(default_factory=OvertakingPrior)
    # Thermal prior — track temperature shifts tyre degradation.
    thermal: ThermalPrior = field(default_factory=ThermalPrior)
    # Censoring guardrail — per-(track, compound) stint caps where the current
    # era's field only ever ran a compound in short stints (avoidance is data;
    # the fitted slope there is unsupported, so don't let the optimiser plan
    # stint lengths no real car has attempted). Applied to current-era sims only.
    stint_caps: dict = field(default_factory=dict)
    # Tyre-cliff prior per era. ``None`` means the fixed defaults in CliffPrior.
    cliff: CliffPrior | None = None
    cliff_2026: CliffPrior | None = None
    # Laps a set already has when a later stint starts, per (compound, repeat)
    # and era; None plans every stint on a new set (the original behaviour).
    start_age: dict | None = None
    start_age_2026: dict | None = None
    # Current-era VSC hazard relative to the pooled one (measured, §25).
    vsc_scale_2026: float = 1.0
    stint_caps_min_year: int = 2026
    # Starting compound's lap-1 time vs mediums, and the race-phase shape of the
    # safety-car hazard (METHODOLOGY §33); fitted from earlier races, used when
    # the matching switch is on.
    start_effect: dict | None = None
    sc_phase_profile: tuple | None = None
    use_start_effect: bool = True
    use_sc_phase: bool = True
    # How wrong the wear rates typically are before a race ({"shared", "own"},
    # s/lap), fitted from walk-forward errors (METHODOLOGY §34); sampled in
    # every simulated race when switched on.
    wear_sd: dict | None = field(default_factory=lambda: dict(WEAR_SD))
    use_wear_uncertainty: bool = True
    # Pit under a safety car when it saves time, instead of racing fixed laps
    # (METHODOLOGY §35).
    use_adaptive_stops: bool = False

    # ---- construction --------------------------------------------------------
    @staticmethod
    def _resolve_data_dir(data_dir=None) -> Path:
        """Find the processed-data dir robustly across run contexts.

        Order: explicit arg, ``F1SE_DATA_DIR`` env, CWD/data/processed (how the
        app/API and cloud hosts run), then the repo root. CWD-relative matters
        because a non-editable install (e.g. a container / site-packages) puts the
        package outside the repo, where the repo-root path would not find the data.
        """
        if data_dir is not None:
            return Path(data_dir)
        candidates = []
        if os.environ.get("F1SE_DATA_DIR"):
            candidates.append(Path(os.environ["F1SE_DATA_DIR"]))
        candidates += [Path.cwd() / "data" / "processed", PROJECT_ROOT / "data" / "processed"]
        for c in candidates:
            if (c / "dry_laps.parquet").exists():
                return c
        return candidates[-1]  # let the subsequent read raise a clear error

    @classmethod
    def from_processed(cls, data_dir=None, *, as_of: tuple[int, int] | None = None) -> StrategyEngine:
        """Build from the processed parquet datasets (degradation + calibrations).

        ``as_of=(year, round)`` builds the engine a strategist would have had
        before that race: every dataset is cut to earlier races, except that
        weekend's own practice, which runs before it. Every calibration (wear,
        pit loss, safety car and VSC, stint and set limits, overtaking) is then
        fitted only on the past. Without it, a backtest refitted wear alone
        and let the rest see the target race and every later one (found by an
        external review, December 2026).
        """
        data_dir = cls._resolve_data_dir(data_dir)

        def past(df: pd.DataFrame, *, include_target: bool = False) -> pd.DataFrame:
            if as_of is None:
                return df
            y, r = as_of
            before = (df["year"] < y) | ((df["year"] == y) & (df["round"] < r))
            if include_target:
                before |= (df["year"] == y) & (df["round"] == r)
            return df[before]

        dry = past(pd.read_parquet(data_dir / "dry_laps.parquet"))
        # Era-aware: 2026 is a regulation reset. Fit the historical model on the
        # old cars, and (if 2026 data exists) a shrunk model that blends 2026 with
        # the old-era prior. Components below (SC, pit loss) transfer and use all.
        has_2026 = bool((dry["year"] >= 2026).any())
        deg_model = fit_linear_baseline(dry[dry["year"] < 2026] if has_2026 else dry)
        deg_model_2026 = None
        if has_2026:
            from f1se.models.era import fit_era_shrunk_degradation
            # Recency-weight the 2026 estimate (halflife ~4 races) so the slopes
            # track mid-season car upgrades instead of averaging the season flat.
            deg_model_2026 = fit_era_shrunk_degradation(
                dry, target_min_year=2026, recency_halflife=4.0)
        total_laps = dry.groupby("event_name", observed=True)["lap_number"].max().astype(int).to_dict()
        limits = compound_stint_limits(dry)
        set_limits = compound_set_limits(dry)

        sc_models: dict[str, SafetyCarModel] = {}
        global_sc = SafetyCarModel()
        vsc_scale_2026 = 1.0
        status_fp = data_dir / "track_status.parquet"
        if status_fp.exists():
            status = past(pd.read_parquet(status_fp))
            sc_models = calibrate_per_track(status)
            global_sc = SafetyCarModel.from_track_status(status)
            vsc_scale_2026 = vsc_era_ratio(status, 2026)

        pit_by_track: dict[str, float] = {}
        global_pit = DEFAULT_PIT_LOSS_S
        racelaps_fp = data_dir / "race_laps.parquet"
        start_effect, sc_phase_profile = None, None
        if racelaps_fp.exists():
            race_laps = past(pd.read_parquet(racelaps_fp))
            pit_by_track = estimate_pit_loss(race_laps)
            global_pit = pit_by_track.pop("_global", DEFAULT_PIT_LOSS_S)
            from f1se.models.start_effect import fit_sc_phase_profile, fit_start_effect
            sc_phase_profile = fit_sc_phase_profile(race_laps)
            res_fp = data_dir / "results.parquet"
            if res_fp.exists():
                start_effect = fit_start_effect(race_laps, dry, past(pd.read_parquet(res_fp)))

        # A track is "well sampled" only if all three dry compounds have a fitted
        # per-track pace. Tracks missing one (usually softs, which run few laps)
        # lean on the rougher base-pace fallback there and are flagged so the UI
        # can warn — predictions stay realistic (the fallback prevents the old
        # zero-base collapse) but are less precise on the missing compound.
        fitted_counts: dict[str, int] = {}
        for ev, _comp in deg_model.intercepts:
            fitted_counts[str(ev)] = fitted_counts.get(str(ev), 0) + 1
        well_sampled = {ev for ev, n in fitted_counts.items() if n >= 3}

        # Next-lap forecaster (Phase 2.5 LSTM, exported torch-free) — optional.
        forecaster = None
        npz = data_dir / "lstm_nextlap.npz"
        if npz.exists():
            from f1se.models.lap_time import NumpyLapForecaster
            forecaster = NumpyLapForecaster.load(npz)

        # Track-position prior: per-stop cost + data-informed per-track difficulty
        # (from grid->finish retention in the results dataset, if present).
        overtaking = OvertakingPrior()
        results_fp = data_dir / "results.parquet"
        if results_fp.exists():
            overtaking = OvertakingPrior.from_results(past(pd.read_parquet(results_fp)))

        # Censoring guardrail: where the current era's field ran a compound only
        # in short stints, cap plannable stint length AND un-shrink that group's
        # degradation slope (avoidance corroborates the raw estimate over the
        # old-regs prior). See models/censoring.py for the full argument.
        stint_caps: dict = {}
        if has_2026 and deg_model_2026 is not None:
            from f1se.models.censoring import apply_avoidance_adjustments
            era_laps = dry[dry["year"] >= 2026]
            stint_caps = AvoidancePrior().track_caps(era_laps)
            deg_model_2026 = apply_avoidance_adjustments(
                deg_model_2026, era_laps, prior_model=deg_model)

        # A track not raced yet this season borrows its wear rate; if that
        # weekend's practice long runs have been pulled, blend them in (§22).
        practice_fp = data_dir / "practice_longruns.parquet"
        if deg_model_2026 is not None and practice_fp.exists():
            from f1se.models.practice import apply_for_unraced
            season = as_of[0] if as_of else int(dry["year"].max())
            deg_model_2026 = apply_for_unraced(deg_model_2026,
                                               past(pd.read_parquet(practice_fp), include_target=True),
                                               dry[dry["year"] >= 2026], season)

        return cls(
            deg_model=deg_model,
            deg_model_2026=deg_model_2026,
            total_laps_by_track={str(k): int(v) for k, v in total_laps.items()},
            sc_models=sc_models,
            vsc_scale_2026=vsc_scale_2026,
            start_effect=start_effect,
            sc_phase_profile=sc_phase_profile,
            pit_loss_by_track=pit_by_track,
            stint_limits=limits,
            set_limits=set_limits,
            global_sc=global_sc,
            global_pit_loss=float(global_pit),
            well_sampled_tracks=well_sampled,
            laps=dry,
            forecaster=forecaster,
            overtaking=overtaking,
            stint_caps=stint_caps,
        )

    # ---- per-track parameters ------------------------------------------------
    def tracks(self, *, reliable_only: bool = False) -> list[str]:
        ts = sorted(self.total_laps_by_track)
        if reliable_only and self.well_sampled_tracks:
            ts = [t for t in ts if t in self.well_sampled_tracks]
        return ts

    def is_well_sampled(self, track: str) -> bool:
        return track in self.well_sampled_tracks

    def _total_laps(self, track: str) -> int:
        if track not in self.total_laps_by_track:
            raise KeyError(f"unknown track: {track!r}")
        return self.total_laps_by_track[track]

    def _sc_model(self, track: str, scale: float = 1.0, season: int | None = None) -> SafetyCarModel:
        """The track's calibrated neutralisation hazards, for this era and scale.

        ``scale`` multiplies every neutralisation (0 = assume none, 2 = double)
        for 'what would change this call' sensitivity. It used to rebuild the
        model from the SC rate alone, silently dropping the VSC and red flag.
        For a current-era race the VSC hazard is scaled by ``vsc_scale_2026``:
        over the full 2026 season VSCs ran far above the pooled rate, with
        disjoint intervals, while the full-SC rate did not move (METHODOLOGY §25).
        """
        from dataclasses import replace as _replace
        sc = self.sc_models.get(track, self.global_sc)
        if self.use_sc_phase and self.sc_phase_profile:
            sc = _replace(sc, phase_profile=tuple(self.sc_phase_profile))
        vsc = sc.vsc_prob_per_lap * (self.vsc_scale_2026 if season is not None and season >= 2026 else 1.0)
        if scale == 1.0 and vsc == sc.vsc_prob_per_lap:
            return sc
        return _replace(sc, prob_per_lap=sc.prob_per_lap * scale, vsc_prob_per_lap=vsc * scale,
                        red_prob_per_lap=sc.red_prob_per_lap * scale)

    def _wear_sd_for(self, season: int | None) -> dict | None:
        return as_sd(self.wear_sd)

    def _pit_loss(self, track: str) -> float:
        return self.pit_loss_by_track.get(track, self.global_pit_loss)

    def _stint_limits_for(self, track: str, season: int | None,
                          max_stint_laps: int | None = None) -> dict[str, int]:
        """Per-compound stint limits for a sim: global limits, tightened by the
        censoring caps where the current era's field avoided a compound at this
        track. Caps derive from current-era running, so they apply only to
        current-era sims (a 2025 replay must not inherit 2026's avoidance)."""
        limits = dict(self.stint_limits)
        if season is not None and season >= self.stint_caps_min_year:
            for (t, comp), cap in self.stint_caps.items():
                if t == track:
                    limits[comp] = min(limits.get(comp, cap), cap)
        if max_stint_laps is not None:
            # A mandated cap (Pirelli set 18 laps at Qatar 2023, 25 at Qatar 2025):
            # a regulation, not an estimate, so it overrides everything above.
            limits = {c: min(v, max_stint_laps) for c, v in limits.items()}
            for c in ("SOFT", "MEDIUM", "HARD"):
                limits.setdefault(c, max_stint_laps)
        return limits

    def race_info(self, track: str) -> dict:
        sc = self._sc_model(track)
        return {
            "track": track,
            "total_laps": self._total_laps(track),
            "sc_prob_per_lap": round(sc.prob_per_lap, 4),
            "sc_mean_duration": sc.mean_duration,
            # The simulator models three neutralisation states; exposing only the
            # full-SC hazard understated the chance of a cheap-stop window by
            # roughly half, which is precisely the number a strategist acts on.
            "vsc_prob_per_lap": round(sc.vsc_prob_per_lap, 4),
            "vsc_mean_duration": sc.vsc_mean_duration,
            "red_prob_per_lap": round(sc.red_prob_per_lap, 4),
            "pit_loss_s": round(self._pit_loss(track), 1),
            "stint_limits": self.stint_limits,
            "well_sampled": self.is_well_sampled(track),
        }

    # ---- core operations -----------------------------------------------------
    def _model_for(self, season: int | None):
        """Pick the era-appropriate degradation model (2026 -> shrunk, else prior)."""
        if season is not None and season >= 2026 and self.deg_model_2026 is not None:
            return self.deg_model_2026
        return self.deg_model

    def _cliff_for(self, season: int | None) -> CliffPrior:
        if season is not None and season >= 2026 and self.cliff_2026 is not None:
            return self.cliff_2026
        return self.cliff if self.cliff is not None else CliffPrior()

    def _start_age_for(self, season: int | None) -> dict | None:
        if season is not None and season >= 2026 and self.start_age_2026 is not None:
            return self.start_age_2026
        return self.start_age

    def _pace_fn(self, track: str, total_laps: int, use_cliff: bool, season: int | None = None,
                 deg_slope_delta: float = 0.0):
        cliff = self._cliff_for(season) if use_cliff else None
        return pace_fn_from_model(self._model_for(season), track, total_laps, cliff=cliff,
                                  deg_slope_delta=deg_slope_delta)

    def recommend(
        self,
        track: str,
        *,
        objective: str = "mean",
        use_cliff: bool = True,
        max_stops: int = 2,
        n_runs: int = 2000,
        top_k: int = 5,
        seed: int = 0,
        season: int | None = None,
        sc_scale: float = 1.0,
        use_overtaking: bool = True,
        track_temp: float | None = None,
        max_stint_laps: int | None = None,
    ) -> dict:
        """Recommend a strategy for ``track`` with a ranked, uncertainty-aware shortlist.

        ``sc_scale`` scales the calibrated safety-car hazard (0 = assume no SC,
        2 = double the risk) for sensitivity analysis of the recommendation.
        ``use_overtaking`` charges each pit stop the track-position prior's cost so
        the free-air optimiser doesn't over-stop (on by default).
        ``max_stint_laps`` enforces a mandated per-set stint cap for this race.
        ``track_temp`` (°C) applies the thermal prior — a cool track degrades less
        (fewer stops), a hot track more; ``None`` leaves degradation unadjusted.
        """
        total_laps = self._total_laps(track)
        delta = self.thermal.slope_delta(track_temp)
        pace_fn = self._pace_fn(track, total_laps, use_cliff, season, deg_slope_delta=delta)
        pit_loss = self._pit_loss(track)
        res = recommend_strategy(
            total_laps, pace_fn,
            sc_model=self._sc_model(track, sc_scale, season), objective=objective,
            n_runs=n_runs, top_k=top_k, seed=seed,
            max_stops=max_stops, max_stint=self._stint_limits_for(track, season, max_stint_laps),
            max_sets=self.set_limits or None,
            pit_loss_s=pit_loss, pit_loss_sc_s=round(pit_loss * 0.5, 1),
            stop_penalty_s=self.overtaking.penalty_per_stop(track) if use_overtaking else 0.0,
            start_age=self._start_age_for(season),
            start_effect=self.start_effect if self.use_start_effect else None,
            wear_sd=self._wear_sd_for(season) if self.use_wear_uncertainty else None,
            adaptive=self.use_adaptive_stops,
        )
        return {
            **self.race_info(track),
            "objective": objective,
            "use_cliff": use_cliff,
            "n_evaluated": res.n_evaluated,
            "best": res.best_summary,
            "shortlist": res.shortlist,
        }

    def one_stop_probability(self, track: str, *, season: int | None = None,
                             max_stint_laps: int | None = None, n_runs: int = 3000,
                             seed: int = 0) -> dict | None:
        """How likely the best one-stop beats the best two-stop here (METHODOLOGY §34).

        Both plans raced over the same sampled races, each charged the engine's
        per-stop track-position cost, as the ranking is. With wear uncertainty on,
        "sampled races" includes how wrong the wear rates are; without it, only
        safety cars and lap noise, which made close calls look certain.
        """
        from f1se.sim.simulate import Strategy

        plans = {}
        for k in (1, 2):
            try:
                rec = self.recommend(track, season=season, n_runs=1500, max_stops=k, top_k=64,
                                     max_stint_laps=max_stint_laps, seed=seed)
            except ValueError:
                return None
            c = [p for p in rec["shortlist"] if p["n_stops"] == k]
            if not c:
                return None
            plans[k] = Strategy(compounds=tuple(c[0]["compounds"]), pit_laps=tuple(c[0]["pit_laps"]))
        from f1se.sim.optimize import age_exposure, wear_draws
        from f1se.sim.simulate import draw_scenarios, green_and_pit, race_totals

        total_laps = self._total_laps(track)
        pit_loss = self._pit_loss(track)
        pace_fn = self._pace_fn(track, total_laps, True, season)   # as recommend() (use_cliff)
        sc_mask, noise = draw_scenarios(total_laps, n_runs, sc_model=self._sc_model(track, 1.0, season),
                                        seed=seed + 1)
        wear_sd = self._wear_sd_for(season) if self.use_wear_uncertainty else None
        wear = wear_draws(wear_sd, n_runs, seed + 1) if wear_sd else None
        pen = self.overtaking.penalty_per_stop(track)
        totals = {}
        for k, plan in plans.items():
            green, pits = green_and_pit(plan, total_laps, pace_fn, self._start_age_for(season),
                                        self.start_effect if self.use_start_effect else None)
            t = race_totals(green, pits, sc_mask, noise, pit_loss_s=pit_loss,
                            pit_loss_sc_s=round(pit_loss * 0.5, 1))
            if wear is not None:
                t = t + wear @ age_exposure(plan, total_laps, self._start_age_for(season))
            totals[k] = t + k * pen
        return {"p_one_stop": float(np.mean(totals[1] < totals[2])),
                "one_stop": {"compounds": list(plans[1].compounds), "pit_laps": list(plans[1].pit_laps)},
                "two_stop": {"compounds": list(plans[2].compounds), "pit_laps": list(plans[2].pit_laps)},
                "mean_gap_s": float(np.mean(totals[2] - totals[1]))}

    def recommend_live(
        self,
        track: str,
        current_lap: int,
        current_compound: str,
        tyre_age: int,
        *,
        compounds_used: tuple[str, ...] = (),
        stints_used: tuple[str, ...] = (),
        objective: str = "mean",
        use_cliff: bool = True,
        n_runs: int = 2000,
        top_k: int = 5,
        seed: int = 0,
        season: int | None = None,
    ) -> dict:
        """In-race: recommend the best strategy for the REMAINING laps from now."""
        from f1se.sim.inrace import RaceState, recommend_remaining

        total_laps = self._total_laps(track)
        pace_fn = self._pace_fn(track, total_laps, use_cliff, season)
        pit_loss = self._pit_loss(track)
        used = tuple(compounds_used) or (current_compound,)
        # compounds_used is the distinct set (two-compound rule). Without a real
        # stint history we can't count sets, so stints_used stays empty and the
        # set allowance is left unenforced rather than applied to a wrong count.
        state = RaceState(total_laps, current_lap, current_compound, tyre_age, used,
                          stints_used=tuple(stints_used or ()))
        rec = recommend_remaining(
            state, pace_fn, sc_model=self._sc_model(track, season=season), objective=objective,
            n_runs=n_runs, top_k=top_k, seed=seed,
            max_stint=self._stint_limits_for(track, season),
            max_sets=self.set_limits or None,
            pit_loss_s=pit_loss, pit_loss_sc_s=round(pit_loss * 0.5, 1),
        )
        return {
            "track": track,
            "total_laps": total_laps,
            "current_lap": current_lap,
            "laps_remaining": state.laps_remaining,
            "current_compound": current_compound,
            "tyre_age": tyre_age,
            "best_plan": rec.shortlist[0]["plan"],
            "best_future_pits": list(rec.best.future_pits),
            "best_future_compounds": list(rec.best.future_compounds),
            "n_evaluated": rec.n_evaluated,
            "shortlist": rec.shortlist,
        }

    def undercut(
        self,
        track: str,
        *,
        current_lap: int,
        gap_s: float,
        your_compound: str,
        your_age: int,
        your_new_compound: str,
        rival_compound: str,
        rival_age: int,
        rival_new_compound: str,
        rival_pit_lap: int,
        season: int | None = None,
        use_cliff: bool = True,
        n_runs: int = 2000,
    ) -> dict:
        """Should you pit now to undercut a rival? (two-car crossover analysis)."""
        from f1se.sim.duel import undercut_decision

        total_laps = self._total_laps(track)
        pace_fn = self._pace_fn(track, total_laps, use_cliff, season)
        return undercut_decision(
            current_lap=current_lap, total_laps=total_laps, pace_fn=pace_fn, gap_s=gap_s,
            your_compound=your_compound, your_age=your_age, your_new_compound=your_new_compound,
            rival_compound=rival_compound, rival_age=rival_age,
            rival_new_compound=rival_new_compound, rival_pit_lap=rival_pit_lap,
            pit_loss_s=self._pit_loss(track), n_runs=n_runs,
            # Flags where the duel asks the pace model to run a tyre older than
            # the field ever ran it — the optimiser is constrained to this range
            # everywhere else, but a duel takes explicit plans, so it reports
            # rather than clamps.
            max_stint=self._stint_limits_for(track, season),
            # A neutralisation during the duel window can hand the rival a cheap
            # stop and wipe out an undercut that was working. The duel used to
            # model none, so it answered a strictly green-flag question.
            sc_model=self._sc_model(track, season=season),
        )

    def simulate(
        self,
        track: str,
        compounds: tuple[str, ...],
        pit_laps: tuple[int, ...],
        *,
        use_cliff: bool = True,
        n_runs: int = 4000,
        seed: int = 0,
        hist_bins: int = 40,
        season: int | None = None,
    ) -> dict:
        """Simulate one explicit strategy; return summary + a histogram for plotting."""
        total_laps = self._total_laps(track)
        pace_fn = self._pace_fn(track, total_laps, use_cliff, season)
        pit_loss = self._pit_loss(track)
        strat = Strategy(compounds=tuple(compounds), pit_laps=tuple(pit_laps))
        result = simulate_race(
            strat, total_laps, pace_fn, sc_model=self._sc_model(track, season=season),
            n_runs=n_runs, seed=seed,
            pit_loss_s=pit_loss, pit_loss_sc_s=round(pit_loss * 0.5, 1),
        )
        counts, edges = np.histogram(result.samples, bins=hist_bins)
        return {
            "track": track,
            "total_laps": total_laps,
            "compounds": list(compounds),
            "pit_laps": list(pit_laps),
            **result.summary(),
            "hist_counts": counts.tolist(),
            "hist_edges": edges.tolist(),
        }

    # ---- race-replay data serving (for the live view) ------------------------
    def _require_laps(self) -> pd.DataFrame:
        if self.laps is None:
            raise RuntimeError("engine has no lap data — build it via from_processed()")
        return self.laps

    def seasons(self, track: str) -> list[int]:
        """Seasons with data for ``track`` (ascending)."""
        laps = self._require_laps()
        yrs = laps.loc[laps["event_name"] == track, "year"].dropna().unique()
        return sorted(int(y) for y in yrs)

    def all_seasons(self) -> list[int]:
        """Every season present in the data (ascending) — for season-first nav."""
        laps = self._require_laps()
        return sorted(int(y) for y in laps["year"].dropna().unique())

    def circuits_for_season(self, season: int) -> list[str]:
        """Circuits raced in ``season`` (sorted) — the season-specific shortlist."""
        laps = self._require_laps()
        evs = laps.loc[laps["year"] == season, "event_name"].dropna().unique()
        return sorted(str(e) for e in evs)

    def tracks_info(self) -> list[dict]:
        """All circuits with their race distance + data-quality flag (for the rail)."""
        return [
            {"track": t, "total_laps": self._total_laps(t), "well_sampled": self.is_well_sampled(t)}
            for t in self.tracks()
        ]

    def degradation_curves(self, track: str, *, season: int | None = None,
                           use_cliff: bool = True) -> dict:
        """Per-compound pace-loss-vs-fresh curves: linear baseline and +cliff prior.

        The data the degradation chart draws — the era-appropriate model's slope
        gives the linear baseline; the (domain-knowledge) cliff prior adds the
        accelerating end-of-stint term. Curves run to each compound's max stint.
        """
        if track not in self.total_laps_by_track:
            raise KeyError(f"unknown track: {track!r}")
        model = self._model_for(season)
        cliff = self._cliff_for(season) if use_cliff else CliffPrior.disabled()
        comps: dict[str, dict] = {}
        for comp in ("SOFT", "MEDIUM", "HARD"):
            max_age = int(self.stint_limits.get(comp, 40))
            slope = float(model.slope(comp, track))
            ages = list(range(0, max_age + 1))
            comps[comp] = {
                "max_age": max_age,
                "onset": cliff.cliff_age.get(comp),
                "slope": round(slope, 4),
                "ages": ages,
                "linear": [round(slope * a, 4) for a in ages],
                "cliff": [round(slope * a + cliff.extra_loss(comp, a), 4) for a in ages],
            }
        return {"track": track, "season": season, "use_cliff": use_cliff, "compounds": comps}

    def replay_drivers(self, track: str, season: int) -> list[str]:
        """Drivers who have laps in ``track`` for ``season``."""
        laps = self._require_laps()
        race = laps[(laps["event_name"] == track) & (laps["year"] == season)]
        if race.empty:
            raise KeyError(f"no laps for {track!r} {season}")
        return sorted(d for d in race["driver"].dropna().astype(str).unique())

    def _driver_laps(self, track: str, season: int, driver: str) -> pd.DataFrame:
        laps = self._require_laps()
        dl = laps[(laps["event_name"] == track) & (laps["year"] == season)
                  & (laps["driver"] == driver)].sort_values("lap_number")
        if dl.empty:
            raise KeyError(f"no laps for {driver!r} in {track!r} {season}")
        return dl

    def lap_history(self, track: str, season: int, driver: str) -> dict:
        """One driver's clean racing laps — for the replay chart and slider."""
        dl = self._driver_laps(track, season, driver)
        total_laps = self.total_laps_by_track.get(track, int(dl["lap_number"].max()))

        def _f(x):  # NaN -> None, numpy -> python float
            return None if pd.isna(x) else float(x)

        laps_out = [
            {
                "lap": int(r.lap_number),
                "stint": None if pd.isna(r.stint) else int(r.stint),
                "compound": str(r.compound),
                "tyre_age": _f(r.tyre_life),
                "lap_time_s": _f(r.lap_time_s),
                "lap_time_fuel_corr_s": _f(r.lap_time_fuel_corr_s),
                "position": None if pd.isna(r.position) else int(r.position),
            }
            for r in dl.itertuples(index=False)
        ]
        return {
            "track": track, "season": int(season), "driver": driver,
            "total_laps": int(total_laps),
            "lap_min": int(dl["lap_number"].min()), "lap_max": int(dl["lap_number"].max()),
            "laps": laps_out,
        }

    def _nowcast(self, hist: pd.DataFrame) -> dict | None:
        """LSTM next-lap nowcast from the current stint's laps (None if unavailable)."""
        if self.forecaster is None or hist.empty:
            return None
        stint = hist[hist["stint"] == int(hist.iloc[-1]["stint"])]
        return self.forecaster.forecast_next_lap(stint)

    def live_replay(
        self,
        track: str,
        season: int,
        driver: str,
        current_lap: int,
        *,
        n_runs: int = 2000,
        use_cliff: bool = True,
        objective: str = "mean",
    ) -> dict:
        """Replay state at ``current_lap``: derived state + remaining-strategy call
        + the next-lap nowcast. The one call the live view makes per lap."""
        from f1se.live import state_from_laps

        dl = self._driver_laps(track, season, driver)
        total_laps = self.total_laps_by_track.get(track, int(dl["lap_number"].max()))
        hist = dl[dl["lap_number"] <= current_lap]
        if hist.empty:
            raise ValueError(f"no laps up to lap {current_lap}")
        state = state_from_laps(hist, total_laps)

        out: dict = {
            "track": track, "season": int(season), "driver": driver,
            "state": {
                "current_lap": state.current_lap, "total_laps": total_laps,
                "current_compound": state.current_compound, "tyre_age": state.tyre_age,
                "laps_remaining": state.laps_remaining,
                "compounds_used": list(state.compounds_used),
            },
            "recommendation": None,
            "rec_note": None,
            "nowcast": self._nowcast(hist),
        }
        if state.laps_remaining < 3:
            out["rec_note"] = "Race effectively over — nothing left to optimise."
        else:
            try:
                out["recommendation"] = self.recommend_live(
                    track, state.current_lap, state.current_compound, state.tyre_age,
                    compounds_used=state.compounds_used, n_runs=n_runs, season=int(season),
                    use_cliff=use_cliff, objective=objective,
                )
            except ValueError as e:
                # e.g. a worn tyre near its stint limit with no legal plan left.
                out["rec_note"] = f"No strategy to recommend: {e}."
        return out

"""Pre-register the engine's call for the next race, before it runs.

The Race Hub's "predicted vs actual" is already an honest forward test — the
podium model trains only on seasons before the one being predicted, so it never
sees the race it's scored on. But those predictions are *computed on demand*,
after the fact. A reader has to take our word that nothing was adjusted until
the predictions looked good.

This writes the call to disk *before* lights out, so the commit timestamp is the
evidence. Same idea as pre-registering a study before collecting the data: it
converts "trust us" into "check the git history".

Safe to run any time: it only locks once the real qualifying grid is published,
never after lights out, and never rewrites a locked file. Run it by hand or let
`.github/workflows/preregister.yml` run it on race weekends:

    python analysis/preregister.py

Writes ``predictions/<season>_r<round>_<slug>.json`` and prints the call.
Scoring happens later, from the committed result — this file is never rewritten.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from f1se.config import PROJECT_ROOT
from f1se.standalone.outcome import _upcoming_context, predict_upcoming
from f1se.standalone.schedule import cached_calendar

#: Race weekend + the Monday refresh, with a day of slack.
STALE_AFTER = timedelta(days=3)

#: The engine frozen before the 2027 season. Every locked call records whether
#: the model code still matches it, so a change mid-season shows in the file.
FREEZE_TAG = "engine-2027"
FROZEN_PATHS = ("src/f1se/models", "src/f1se/sim", "src/f1se/engine.py", "src/f1se/eda.py",
                "src/f1se/standalone/podium.py", "src/f1se/standalone/outcome.py",
                "analysis/preregister.py", "analysis/figures/multicar_params.json")


def _frozen() -> bool | None:
    """True if the model code is unchanged since FREEZE_TAG, None if the tag isn't here.

    Frozen: the code that makes the calls (models, simulators, engine, podium
    model, this bot) and fitted settings. Not frozen: data (laps, results, the
    pace history), the pipeline that pulls it (a fix there, like the December
    2026 team-name mapping, corrects inputs rather than changing the model),
    and official stint caps (rules, recorded with their source in each call).
    """
    import subprocess

    rc = subprocess.run(["git", "diff", "--quiet", FREEZE_TAG, "HEAD", "--", *FROZEN_PATHS],
                        capture_output=True, cwd=PROJECT_ROOT).returncode
    return {0: True, 1: False}.get(rc)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _race_rules() -> dict:
    """Race-specific regulations the engine can't infer, from data/race_rules.json.

    Entered by hand from an official announcement (with its source), never
    guessed: a stint cap is a rule, and a wrong one would decide the call.
    """
    fp = Path(PROJECT_ROOT) / "data" / "race_rules.json"
    return json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}


def _last_here(past, track: str) -> dict:
    """The baseline to beat (METHODOLOGY §30): the stop count most of the field
    ran at this circuit's previous edition. A wet previous edition has no dry
    stints to count (0), and no edition means no information: both fall back
    to one stop."""
    from f1se.sim.multicar_forecast import field_stops

    prev = past[past["event_name"] == track]
    if prev.empty:
        return {"stops": 1, "from": None}
    last = prev[prev["year"] == prev["year"].max()]
    last = last[last["round"] == last["round"].max()]
    return {"stops": field_stops(last)[0] or 1,
            "from": f"{int(last['year'].iloc[0])} round {int(last['round'].iloc[0])}"}


def _strategy_call(season: int, rnd: int, event: str, field: list[dict]) -> dict | None:
    """The strategy call for this race, made from committed data only.

    The stop count comes from the multi-car forecaster (METHODOLOGY §29): the
    whole field raced lap by lap with traffic, from the qualifying grid, pace
    predicted from earlier races, sampled safety cars, and rivals splitting
    one/two stops as the field did here last time. It is the same function the
    walk-forward backtest scored (18/23 on 2026), so the call locked here is the
    one that was tested. The single-car engine's call is recorded beside it, so
    the two can be compared race by race in 2027.

    Scored later against the stop count most of the field ran, and the winner's,
    once the race's lap data is in (score_predictions.py). The commit pins which
    engine made the call.
    """
    import subprocess

    import pandas as pd

    from f1se.data.circuits import circuit_key
    from f1se.engine import StrategyEngine
    from f1se.models.pit_timing import first_stop_table, history_first_stop
    from f1se.sim.multicar import TrafficParams
    from f1se.sim.multicar_forecast import anchored_plan, forecast_race, race_context

    root = Path(PROJECT_ROOT)
    try:
        eng = StrategyEngine.from_processed()
        track = circuit_key(season, event)
        if track not in eng.total_laps_by_track:
            return None
        rule = _race_rules().get(str(season), {}).get(event, {})
        cap = rule.get("max_stint_laps")
        free_air = eng.recommend(track, season=season, n_runs=3000, max_stint_laps=cap,
                                 max_stops=3 if cap else 2)["best"]
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=PROJECT_ROOT).stdout.strip() or None
    except Exception as e:  # never let the strategy call block the podium lock
        print(f"  (no strategy call: {e})")
        return None
    call = {"engine_commit": commit, "freeze_tag": FREEZE_TAG, "frozen": _frozen(),
            "max_stint_laps": cap, "rule_source": rule.get("source"),
            "method": "free_air", "stops": len(free_air["pit_laps"]),
            "compounds": list(free_air["compounds"]), "pit_laps": list(free_air["pit_laps"])}
    call["free_air"] = {k: call[k] for k in ("stops", "compounds", "pit_laps")}

    try:
        def before(df):
            return df[(df["year"] < season) | ((df["year"] == season) & (df["round"] < rnd))]

        past = before(pd.read_parquet(root / "data" / "processed" / "dry_laps.parquet"))
        call["last_here"] = _last_here(past, track)
        hist = before(pd.read_csv(root / "analysis" / "figures" / "race_pace_offsets.csv"))
        params = TrafficParams(**json.loads(
            (root / "analysis" / "figures" / "multicar_params.json").read_text()))
        ctx = race_context(eng, season, track, pd.DataFrame(field), past, hist, cap=cap)
        fc = forecast_race(eng, season, track, pd.DataFrame(field), past, hist, params,
                           cap=cap, seed=rnd, ctx=ctx)
    except Exception as e:  # fall back to the single-car call rather than lock nothing
        print(f"  (no multi-car forecast, keeping the single-car call: {e})")
        return call
    if not fc["pit_laps"]:
        return call
    last = hist.sort_values(["year", "round"]).iloc[-1]
    call.update(method="multicar_forecast", stops=fc["call"], compounds=fc["compounds"],
                pit_laps=fc["pit_laps"], gain_one_stop=fc["gain_one_stop"],
                rival_share_2stop=fc["rival_share_2stop"],
                pace_data_through=f"{int(last['year'])} round {int(last['round'])}")
    # Pit timing (METHODOLOGY §32): the engine alone stops ~7 laps after the
    # field, so the locked plan is the engine's plan whose first stop is nearest
    # the field's usual first stop here. The engine's own plan is kept beside it.
    try:
        table = first_stop_table(pd.read_parquet(root / "data" / "processed" / "race_laps.parquet"), past)
        usual = history_first_stop(table, season, rnd, track, ctx["total"])
        anchored = anchored_plan(ctx, fc["call"], usual)
    except Exception as e:  # keep the engine's timing rather than lock nothing
        print(f"  (no pit-timing history, keeping the engine's pit laps: {e})")
        return call
    if anchored:
        call["engine_plan"] = {"compounds": call["compounds"], "pit_laps": call["pit_laps"]}
        call.update(compounds=anchored[0], pit_laps=anchored[1], usual_first_stop=usual,
                    pit_timing="anchored to the field's usual first stop here (§32)")
    return call


def main() -> int:
    payload = predict_upcoming()
    if payload is None:
        print("no results dataset — nothing to predict")
        return 1

    season, rnd = payload["season"], payload["next_round"]
    ctx = _upcoming_context()

    # Event name + race start come from the schedule, not the results dataset —
    # the round hasn't run, so it isn't in results yet.
    event, race_start = f"Round {rnd}", None
    cal = cached_calendar(season)
    if cal:
        for r in cal["rounds"]:
            if r["round"] == rnd:
                event = r["event_name"]
                if r["sessions"]:
                    race_start = r["sessions"][-1]["date"]
                break

    record = {
        "season": season,
        "round": rnd,
        "event_name": event,
        "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "race_start": race_start,
        "grid_source": payload["grid_source"],
        # Provenance: the model that made this call trained strictly before the
        # season it is predicting, which is what makes it a forward test.
        "model": {
            "trained_on_years": f"< {season}",
            "features": list(ctx["feature_cols"]) if ctx else [],
        },
        "called_podium": [p["driver"] for p in payload["predictions"][:3]],
        "predictions": [
            {"driver": p["driver"], "team": p["team"], "grid": p["grid"],
             "podium_prob": round(p["podium_prob"], 4)}
            for p in payload["predictions"]
        ],
        "strategy": None,   # filled in below, only once the call is going to be locked
        "scored": False,
    }

    out_dir = Path(PROJECT_ROOT) / "predictions"
    out_dir.mkdir(exist_ok=True)
    fp = out_dir / f"{season}_r{rnd}_{_slug(event)}.json"
    # Staleness first, before "already locked" can short-circuit it. The round
    # to predict is one after the last result on file, so if the refresh job
    # stops pulling, this keeps finding last weekend's call already locked and
    # reporting success. That is exactly what happened from October to November
    # 2026: 30 green runs while three races went un-registered. A race more
    # than three days old means the Monday refresh has had its chance and missed.
    if race_start and datetime.now(UTC) - datetime.fromisoformat(race_start) > STALE_AFTER:
        print(f"STALE: round {rnd} ({event}) ran at {race_start} and its result is "
              "still not on file — the data refresh is not running. Nothing locked.")
        return 1
    if fp.exists():
        print(f"{fp.name} already locked — leaving it alone")
        return 0
    # A call made after lights out is not a pre-registration, and an unattended
    # run with stale results data would otherwise lock exactly that: next_round
    # comes from the last result on file. Loud on purpose — it means a refresh
    # was missed, not that there is nothing to do.
    if race_start and datetime.fromisoformat(race_start) <= datetime.now(UTC):
        print(f"round {rnd} ({event}) already started at {race_start} — results data "
              "is stale; refusing to lock a call after the fact")
        return 1
    # Only lock off the real grid. Before qualifying is published the call falls
    # back to projected form, and since a locked file is never rewritten, locking
    # early would make the weaker call permanent.
    if payload["grid_source"] != "qualifying":
        print(f"round {rnd}: qualifying grid not published yet "
              f"(grid from {payload['grid_source']}) — not locking")
        return 0
    record["strategy"] = _strategy_call(
        season, rnd, event,
        [{"driver": p["driver"], "team": p["team"], "grid": p["grid"]} for p in payload["predictions"]])
    fp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {fp.relative_to(PROJECT_ROOT)}")
    print(f"  {event} (round {rnd}) · grid from {record['grid_source']}")
    print(f"  race starts {race_start}")
    for p in record["predictions"][:5]:
        print(f"    P{p['grid']:<2} {p['driver']:<4} {p['podium_prob']:.3f}")
    if record["strategy"]:
        st = record["strategy"]
        print(f"  strategy ({st.get('method')}): {st['stops']} stop(s), "
              f"{'-'.join(st.get('compounds', []))}, pit laps {st.get('pit_laps')} "
              f"(engine {st.get('engine_commit')}); "
              f"single-car engine said {st.get('free_air', {}).get('stops')}, "
              f"field here last time {st.get('last_here', {}).get('stops')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

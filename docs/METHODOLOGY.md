# Methodology — how every number was earned

This project's claim is not "the model is accurate"; it's that **every number is
either calibrated from data or explicitly labelled as an assumption** — and the
models that failed to earn their place are documented rather than deleted. This
page is the evidence. Each section is reproducible from a script in
[`analysis/`](../analysis/).

---

## 1. Validation that can't cheat

Laps within a race are near-duplicates (same car, track, weather, fuel run). A
shuffled train/test split puts lap 30 of a race in training and lap 31 in test,
and every score inflates. All evaluation here uses two splits instead
([`f1se/validation.py`](../src/f1se/validation.py), tested):

- **GroupKFold by race** — no race ever spans train and test;
- **forward-in-time holdout** — train on past seasons, test on a future one.

This discipline caught a real bug immediately: the first degradation model
predicted *absolute* lap time and scored 0.69s MAE in-sample — but **7.5s on
held-out races**, because base pace is track-specific and an unseen track has no
intercept. The fix (predict *within-stint pace loss*, leaving base pace to the
simulator) is what generalises: 0.40s on races the model never saw.

## 2. XGBoost lost to a straight line — and why that's the right answer

Identical leakage-safe folds, identical within-stint target, identical metric:

| Model | Pace-loss MAE, held-out races |
|---|---|
| Naive (no degradation) | 0.526 s |
| **Linear per (track, compound)** | **0.404 s** |
| XGBoost | 0.422 s |

The learnt-curve plot shows why: the boosted model tracks the line where data is
dense (tyre age ≤ ~30 laps), then chases noise in sparse, confounded late-stint
laps. Degradation is ~linear in the observed range, so added flexibility buys
variance, not signal. A synthetic test with genuinely curved degradation confirms
the comparison *can* detect curvature when it exists — there just isn't any here.

![Linear vs boosted degradation curves](../analysis/figures/phase2_boosted_curves.png)

*Reproduce: `analysis/phase2_boosted.py`*

## 3. The tyre "cliff" is censored out of every public dataset

Teams pit before tyres fall off the cliff, so race data — anyone's race data —
contains almost no cliff laps. Fitting a quadratic anyway makes the model
**worse** on the forward holdout (0.497 vs 0.484 MAE) and produces physically
backwards curvature (hards come out *concave*). Practice sessions don't rescue
it: their long runs are no longer than race stints, and fuel loads are unknown.

So the cliff ships as an explicit, tunable **physical prior**
([`models/cliff.py`](../src/f1se/models/cliff.py)) — extra pace loss beyond a
per-compound onset age — with the same epistemic status as the fuel coefficient:
an assumption, labelled, adjustable, never presented as a measurement. Paired
with data-driven per-compound stint-length caps, it shifted the Spanish GP
recommendation from a 42-soft-lap plan to an 18-soft-lap plan whose soft stint
ends exactly at the cliff onset — the realistic behaviour.

*Reproduce: `analysis/phase2_forward.py` (quadratic test), `analysis/phase4_optimize.py` (effect on strategy)*

## 4. The fuel assumption survived its audit

Fuel burn makes every lap faster as the race runs, masking tyre degradation. The
correction assumes **0.03 s of lap time per kg of fuel** — a rule of thumb worth
auditing, since the measured degradation slope roughly *doubles* across the
plausible β range. Two checks:

1. **Sensitivity is analytic**: within a stint, the corrected slope shifts by
   exactly Δβ · (fuel burned per lap) ≈ Δβ · 1.69 — verified empirically, so the
   assumption's influence is known, not vague.
2. **Calibration**: backing an *effective* coefficient out of the net race-lap
   pace trend (identified from pit-stop pace jumps, where tyre age resets but
   fuel keeps falling) across 43 races gives **median β = 0.031** — right on the
   physics value. The per-race spread is wide (evolution and lift-and-coast
   confound any single race), so only the pooled median is trusted.

![Implied fuel coefficient per race](../analysis/figures/phase2_fuel_calibration.png)

*Reproduce: `analysis/phase1_eda.py` (sensitivity), `analysis/phase2_calibrate.py` (calibration)*

## 5. A decomposition that didn't work — kept as a diagnostic

An attempt to separate *track evolution* (grip improving as the circuit rubbers
in) from degradation failed honestly: a linear-in-lap evolution term is
**collinear with the fuel correction** (fuel mass is also linear in lap), so the
fitted "evolution" absorbed fuel miscalibration and late-race management instead
— coming out *positive* (pace fading), the opposite of rubber-in. The module
survives as a documented diagnostic of the net lap-trend, not as a correction.
The lesson generalised: for this data, the within-stint bundled estimate is the
*right* predictive object for a strategy simulator anyway.

*Reproduce: `analysis/phase2_evolution.py`*

## 6. Safety cars and pit loss are measured, not assumed

Safety cars dominate outcome uncertainty — the race-time distribution is
multi-modal, with clusters ~2 minutes apart corresponding to 0/1/2 SC periods:

![Strategy outcome distributions](../analysis/figures/phase3_strategy_distributions.png)

The hazard model is therefore calibrated from per-lap track-status data for
every race in `track_status.parquet`, refitted at engine start rather than baked
in, so it tracks the dataset as races land. At round 16 of 2026 that was 86
races: **0.0108 SC triggers per lap, mean duration 5.0 laps** (the literature default of 0.013/4 was close). The
real gain is **per-circuit** rates with
partial pooling — Australia/Canada/Qatar average ~1.5 SC periods per race while
Spain had zero in 2023–24, and shrinkage keeps the zero-observation tracks at a
sensible non-zero hazard. The same treatment gives per-circuit pit loss from
in/out-lap deltas (Spa 19.0s … Spain 23.4s … Singapore 29.4s — matching the
known pit-lane geometry).

*Reproduce: `analysis/phase3_sc_calibrate.py`*

## 7. 2026: modelling across a regulation reset

2026 rewrote the cars, so pre-2026 models are biased and 2026 data is scarce —
a textbook bias–variance trade resolved component-wise:

- **Transferable components** (pit-lane loss, SC hazard, fuel physics) pool all
  seasons.
- **Regime-sensitive components** (base pace, degradation) use a **shrinkage
  estimator**: each per-group slope is a precision-weighted blend of the 2026
  estimate and the pre-2026 prior, converging to 2026 truth as races accumulate.

Measured on real 2026 laps (11 races), the regime shift is large and the fix
works — but by much less than this table originally claimed:

| Degradation model | Pace-loss MAE on 2026 laps | vs naive |
|---|---|---|
| Naive (no degradation) | 0.573 s | — |
| Pre-2026 (old cars) | 0.495 s | **+13.6%** |
| Shrunk — *scored on races it was fitted on* | 0.432 s | +24.6% ✗ |
| **Shrunk — leave-one-race-out** | **0.490 s** | **+14.4%** |

**The correction.** The first version of this section reported the third row as
the result. It is in-sample: `fit_era_shrunk_degradation` was fitted on the full
lap set — 2026 races included — and then scored on those same 2026 laps, while
the prior it was compared against saw none of them. An in-sample model against
an out-of-sample baseline is not a fair fight, and §1 of this document exists to
prevent exactly that. Caught at round 11 while re-running the numbers on more
data; the sweep in §13 is what exposed it.

Re-scored leave-one-race-out — fit on every 2026 race except the one being
measured — the in-sample figure is **13.5% optimistic**, and shrinkage's real
margin over simply using the old-car prior is **+1.0%** on the mean. That mean
is dragged by one bad race (round 2, where the prior is much better); shrinkage
is the better model in **8 of 11** races. So the honest summary is *consistently
but modestly better*, not the step-change originally advertised.

*Re-measured at 16 races, even that margin is gone: −0.2%, better in 10 of 16 (§16); at 21, −0.9%, better in 13 (§18).*

The regime shift itself is unaffected and remains the real finding: 2026 slopes
differ sharply from pre-2026 (HARD roughly doubles, +0.034 → +0.059 s/lap), so a
2026-aware model is still the right call — the argument for it is that it tracks
a genuinely different regime, not that it posts a big MAE win.

The championship projection applies the same humility: with only a handful of
2026 rounds, each simulation **bootstraps driver strength** from the races seen
so far, so a dominant leader shows ~99% — not a dishonest 100% — and close form
yields genuinely open odds.

*Reproduce: `analysis/phase_2026_shrinkage_honest.py` (the fair comparison);
`analysis/phase_2026_validation.py` prints the in-sample figure and now labels it
as such.*

## 8. The one time complexity won — a sequence model for next-lap pace

Everywhere else the simpler model won. So the head-to-head framework owed the
deep-learning option the same fair shot — and here it took it. The task is
**one-step-ahead forecasting**: standing at lap *t* of a stint, predict lap
*t+1*'s fuel-corrected time. An LSTM reads the recent run of laps; to stop it
memorising track base pace (the same leakage trap §1 caught), it predicts the
lap-to-lap **delta** Δ = pace[t+1] − pace[t], so the per-stint level cancels and
it can only win by predicting *change*.

Forward-in-time, train ≤2024, test on 2025 (2026 excluded — regime reset):

| Next-lap predictor | MAE on held-out 2025 laps |
|---|---|
| Rolling-slope (extrapolate local trend) | 0.396 s |
| Persistence (next lap = last lap) | 0.335 s |
| **LSTM (sequence → delta)** | **0.306 s** (±0.001 over 3 seeds) |

The LSTM beats the dumb baseline by **~8.5%** — small but real and reproducible.

**Restated on eleven unseen races.** The model never sees 2026 at all, so every
2026 race is a genuine unseen test. Round 11 made it eleven of them, which is
enough to replace a single number with a distribution:

| Improvement vs persistence, 2026 | |
|---|---|
| Mean / median | **+13.4% / +13.3%** |
| Spread (sd 3.7) | +8.0% … +18.6% |
| **Races beaten** | **11 / 11** |
| vs rolling-slope baseline | +25.0%, also **11 / 11** |
| Pooled over 7,352 windows | +13.6% |

This corrects the advertised figure in both directions at once. The **+18%**
this document previously quoted from the Austrian GP (§9) turns out to be the
**best of the eleven**, not a typical one — a single race was always going to be
whatever it was, and it happened to flatter. The honest headline is **+13.4%**.

### Retraining on 2025 was tested too, and bought nothing

The shipped forecaster trains on <= 2024. Folding in 2025 -- a whole season
currently used only for scoring -- looks like free accuracy. Training on 2026 was
never on the table: those are the races the claim is measured on.

Same held-out 2026 either way, both models fitted identically, differing only in
training data (30,063 -> 45,425 windows, **+51%**):

| | Mean vs persistence | Mean MAE | Beats persistence |
|---|---|---|---|
| A, train <= 2024 | +12.9% | 0.3673 | 11 / 11 |
| B, train <= 2025 | +12.9% | **0.3673** | 11 / 11 |

**+0.00%.** B is better in 5 of 11 races -- a coin flip. Half again as much data
moves the fourth decimal place, which says the model is capacity-limited, not
data-limited; more sequences of the same kind teach it nothing new.

**Rejected.** Training stays at <= 2024, which keeps 2025 as an independent
holdout *and* 2026 as the unseen test. Giving up a holdout season for nothing
would be a poor trade.

(Both models here are fresh fits without the race-grouped validation split the
shipped artifact uses, so A scores +12.9% where the exported model scores +13.4%.
The A-vs-B comparison is unaffected -- they differ only in training years.)

But the claim gets *stronger* where it counts: winning 11 of 11 unseen races
with a 3.7-point spread is a far better argument than one impressive race,
because it can't be luck. This is the difference between "the model beat a
baseline once" and "the model beats the baseline."

*Re-measured at 16 races: +13.1%, winning 16 of 16 (§16); at 21: +12.5%, 21 of 21 (§18).*
Two honest readings come with it. First, the *rolling-slope* baseline is **worse
than persistence**: at a one-lap horizon, fuel-corrected pace is close to a random
walk, so naively projecting a 5-lap slope just amplifies per-lap noise — a useful
reminder that "more model" can hurt even among baselines. Second, the LSTM's edge
is exactly that it **damps the noise persistence copies** and anticipates tyre
warm-up and settling: in the figure it predicts *below* the lap-51 spike instead
of chasing it.

![Sequence model vs baselines](../analysis/figures/phase2_5_sequence.png)

The same leakage discipline applied to the model's own inputs. An early draft fed
a "stint fraction" feature = tyre age ÷ *the stint's final age* — which silently
leaks how long the stint will end up being (i.e. when the team pits, a future
decision). It was removed; the result barely moved (0.305 → 0.306), confirming
the edge came from the genuine lap-to-lap sequence, not from peeking ahead.

Scope, stated plainly: this is a *nowcasting* gain on raw next-lap pace, **not** a
replacement for the degradation model in the strategy simulator — the simulator
needs a full-stint pace curve as a function of tyre age, which the within-stint
fixed-effects model supplies directly, not a one-step autoregressor seeded by
recent laps. It's surfaced where it belongs: the **Live Race tab's next-lap
nowcast**. To keep that deployable on a torch-free host, the trained network is
exported to a 28 KB numpy weights file and its LSTM forward pass re-implemented in
numpy (a parity test pins the two to within 1e-6), so the live app ships the model
without the heavy dependency.

*Reproduce: `analysis/phase2_5_sequence.py`*

## 9. The real test: a race the models had never seen (Austrian GP 2026)

Held-out *seasons* are one thing; a brand-new race is the honest one. The Austrian
GP 2026 is in **none** of the committed data, so it's a clean out-of-sample check
of the whole build at once — pulled from FastF1 and compared to what actually
happened (winner **RUS**, from a medium → hard → hard 2-stop).

| Check | Result |
|---|---|
| **Strategy — race shape** | **hit** — engine got 71 laps and a **2-stop** (15 of 19 finishers 2-stopped) |
| **Strategy — compound pick** | **miss** — engine's compounds differed from the winner's |
| **LSTM nowcast** | **hit** — **+18.2%** vs persistence (0.31 vs 0.38 s). Re-measured across all 11 unseen 2026 races (§8), this is the **best** of the eleven, not a typical one; the mean is +13.4% |
| **Podium model** | **hit** — **2/3** correct (RUS, ANT) vs the grid baseline's **1/3** |
| **Degradation** | ~ right ballpark, but slopes ran gentle (model MEDIUM 0.081 vs actual 0.097 s/lap) |

The strategy compound miss traced straight to the degradation under-estimate:
the model thought the mediums were more durable than they were, so it over-valued
running them. That exposed a real gap — a track raced in 2023–25 but not yet in
2026 kept its **stale pre-reset slope**, ignoring the regulation change entirely.

**The fix (regime- and recency-aware degradation).** Two changes, both principled:
recency-weight the target-era estimate (recent races weigh more, so mid-season
**car upgrades** propagate in 1–2 races instead of being averaged flat), and
propagate the compound-level 2026 era shift onto tracks not yet run in 2026. After
this, Austria's slopes moved measurably closer to the truth on all three compounds.

**The twist that validated it.** The updated model then recommended a **soft**
middle stint — which looked wrong (the field avoided softs) until the data was
actually checked: soft degradation at Austria was the **lowest** of the three
(0.060 vs medium 0.097, hard 0.088 s/lap), over 130 laps and 7 drivers. The
model's soft lean was a *real* signal, not noise — and it matched a driver's
post-race comment that the softs were quick and the teams didn't commit to them.
Honest caveat: the winner still won on hards, so softs were a genuine *underused
option*, not proven optimal — exactly the kind of edge a strategy tool should
surface for humans to weigh.

*Reproduce: `analysis/backtest_austria_2026.py` (network — pulls the race from FastF1)*

**Extended to the whole 2026 season (leave-one-race-out).** Across all 8 completed
2026 rounds, each race is predicted by a model **refit without that race**, so every
check is out-of-sample. Degradation is close (**0.07 s/lap MAE**), and the engine
matched the field-dominant stop-count on **4/8** races. The misses are *systematic
and explainable*, not random: at durable-tyre circuits where the field one-stops to
hold track position (Japan: **21 of 22 drivers one-stopped**), the engine's free-air
*time*-optimal plan recommends an extra stop — because it models pace and degradation
but **not overtaking cost / track position**. It matches where the field genuinely
two-stopped (Monaco, Austria). A clean, honest boundary of a free-air strategy model.

That boundary prompted a fix — and the fix is itself a lesson in validating a
hypothesis. The intuition was "add a track-position penalty so the optimiser
stops over-stopping at processional circuits." But the **data refused the
hypothesis**: the over-stopping is mostly at *easy*-to-overtake circuits
(Australia/China/Canada shuffle their grid the most), while the engine already
agrees where overtaking is genuinely hard. So a difficulty-scaled penalty targets
the wrong tracks. What shipped is an [`OvertakingPrior`](../src/f1se/models/overtaking.py)
— a labelled, tunable per-stop cost (mostly uniform: the out-lap, traffic, and
execution cost the free-air sim omits; plus a *small* term that grows with
data-derived overtaking difficulty). It cleanly fixes the one textbook case
(Suzuka), but honestly it's a **nudge, not a cure**: the bulk of the over-stopping
is a pace/degradation-calibration matter, not track position, and pushing the
prior harder just under-stops genuine high-degradation two-stop tracks. Kept on by
default, documented for exactly what it does and doesn't do.

**Then the real cause: weather.** Digging past the track-position red herring, the
model's per-race degradation error lined up cleanly with **track temperature** — it
*over*-predicts wear on a cool day (China 23 °C, Canada 18 °C) and *under*-predicts
on a hot one (Barcelona 50 °C), because the pooled fit assumes an average
temperature. That mis-estimate is what made the optimiser over-stop at cool races
and under-rate the genuine multi-stop at hot ones. The fix is a
[`ThermalPrior`](../src/f1se/models/thermal.py) that shifts the degradation slope
with track temperature (direction is physics, magnitude data-informed — a labelled
prior, like the cliff). Feeding each race its real temperature lifted the
field-dominant stop-count match from **4/8 to 7/8** (and 3/8 → 6/8 vs the winner) —
and, satisfyingly, *undid* the Barcelona regression the overtaking prior had caused.
It's a live control in the app: an **expected-track-temp slider** on the Strategy
tab — cooler ⇒ fewer stops, hotter ⇒ more. Canada (coldest, but genuinely
tyre-punishing) is the one honest miss that remains.

*Superseded: tested on 54 independent 2023-25 races the prior has no effect, and it
was switched off (§17). The 4/8 → 7/8 above was measured on the races it was tuned on.*

*Reproduce: `analysis/backtest_2026_season.py` (uses each race's FastF1 track temp)*

## 10. From engine to F1 OS — the same validated pieces, resurfaced

The app later grew from four strategy views into a nine-section **F1 OS**
(standings, race hub, driver/team profiles, calendar, news). Methodologically,
almost nothing new was modelled — the point was to *reuse* the validated pieces
where people actually look:

- **Standings** attach a title-win probability per driver from the same
  bootstrap championship simulator (§7's honesty device: a few-race leader
  shows ~90%, not a dishonest 100%).
- **The Race Hub** turns §9's discipline into a product feature: for any race,
  the podium model's **pre-race** prediction (trained only on earlier seasons)
  is shown next to the actual result and scored **hit@3** — every race card is
  a small forward test on display, misses included.
- **The Calendar** surfaces the next-race podium prediction where people check
  the schedule, and says plainly that the grid defaults to qualifying form
  until the real grid exists.
- **News** is headlines + link-out only (RSS); **live timing** was deliberately
  *not* faked: real-time data only streams during a session, so between
  sessions the calendar counts down and the Live Race view replays — the UI
  says so instead of pretending.

Two data-honesty items surfaced during the build and were fixed rather than
papered over: an all-NaN 2021 results ingest (dropped — the window is
2023–2026 and now says so), and profile "career" totals that were really
window totals (relabelled **"2023–26 totals · not all-time career"**).

## 11. Compound censoring: when the absence of data is the data (British GP 2026)

A user-caught failure, and the best kind: at Silverstone the engine recommended
**soft-heavy plans (M→S→S / S→S→M) under every objective and temperature — and
the field's near-universal strategy wasn't even in the top-10 shortlist**.

**Diagnosis.** The fitted model claimed all three compounds degrade almost
identically at Silverstone (~0.053–0.059 s/lap). But only **13 soft laps exist
there in all of 2026** (longest stint 13, most just 1–3 laps): the field avoids
the compound, so the "fit" is really the era-shrinkage falling back to the
2023–25 prior — old cars that *didn't* chew softs there. The one measurable 2026
soft stint says **0.16 s/lap, ~3× the fitted value**. Worse, the few laps that
do exist are end-of-race dashes on an evolved track, so the fitted soft *base
pace* showed +1.35 s/lap advantage over mediums — where the old era, with real
soft running, measured softs 0.38 s **slower**. Every fitted quantity for the
avoided compound was fiction, each wrong in the direction that flatters it.
This is §3's censoring problem one level up: there, teams pit before the cliff
so it can't be fitted; here, teams avoid a whole compound so *nothing* about it
can be fitted — and the avoidance itself is the missing evidence. (It also
can't be patched globally: pooled 2026 soft degradation looks *gentler* than
hard's for the same reason — softs only ever appear in short fresh dashes.)

**The fix — an [`AvoidancePrior`](../src/f1se/models/censoring.py), three
labelled parts:**

1. **Stint caps**: where the era's field ran a compound only in short stints
   (≥2 stints, all under 15 laps), the optimiser may not plan that compound
   longer than the longest demonstrated stint (+2). No number is invented —
   plans are constrained to the support of the data.
2. **Slope un-shrinkage**: for those avoided groups the era blend toward the
   old-regs prior is affirmatively wrong (the avoidance corroborates the noisy
   direct estimate), so the raw era slope is used when it's *worse*. Never
   lowers a slope.
3. **Base re-anchoring**: the avoided compound's base pace is rebuilt as the
   era's best-supported compound at that track plus the **old era's measured
   gap** between the two — compound offsets are far more stable across a reg
   change than absolute levels.

Deliberately surgical: across all of 2026 it triggers at exactly **two**
(track, compound) pairs — Silverstone softs and China softs. Austria's softs,
whose low degradation was *supported* by 130 real laps (§9), are untouched.

**Result.** Silverstone recommendations flip from fantasy-soft to **M→H /
H→M** under every objective — the field's actual core compounds. The
leave-one-race-out season backtest (now 9 races, censoring recomputed per fold
so the held-out race's own avoidance can't leak) holds: **7/9 vs winner, 8/9 vs
field-dominant**, degradation MAE 0.069 s/lap.

**The twist that reframed the "miss".** The model still preferred a 1-stop
M→H while the classified results show most drivers making a late stop for
softs. The track status log explains it: a **safety car from lap 47 to the
flag** (and a VSC around lap 38). The field's soft dash was an opportunistic
near-free stop behind the SC — not a plannable strategy, and exactly the
scenario the simulator prices as a *random* hazard rather than a plan. The
winner's green-flag strategy shape matches the engine's call. Honest boundary,
same as ever: the engine optimises the plan you can commit to before the
lights; it cannot — and should not — pre-book a safety car.

## 12. Letting the model train on the season it predicts — rejected, and a tie admitted

By round 11 the 2026 book held 220 result rows, so an obvious question opened
up: the live next-race call trains on `year < 2026` and has therefore **never
seen a 2026 race**. After a regulation reset, those are the only rows drawn from
the current regime. Surely using them helps?

Two jobs were separated to test it. *Reporting* must never see the season it is
scored on, or the advertised AUC is worthless — that stays. *Deployment* only
has to predict the next race, and could legitimately learn from rounds already
run. The test is walk-forward, which is what deployment actually looks like: to
predict round *r*, train on pre-2026 **plus 2026 rounds < r**, never on *r* or
anything after it.

| Model (11 races, mean hit@3 of 3) | Score |
|---|---|
| Reporting — never sees 2026 | **1.73** |
| Deployment — walk-forward on 2026 | 1.64 |
| Naive grid baseline | **1.73** |

*At 16 races: reporting 1.81, deployment 1.81, grid 1.88 — still no case for the
deployment model, and the grid now edges both (§16). At 21: 1.81, 1.86, 1.81 — 38, 39 and 38 of 63 slots (§18).*

Pooled ROC-AUC was identical to four decimals (0.9295 vs 0.9294). Per race the
deployment model was better in **0**, worse in **1**, and identical in **10**.
**Rejected** — 220 rows of a new regime don't outweigh 1,398 rows of learned
grid→podium structure, and that structure transfers better across the reset than
base pace does (§7), because it encodes *how much starting position matters*
rather than *who is fast*.

The same table forces a second admission. Over 2026 the podium model's
precision@3 is **0.5758** — and the naive grid baseline's is **0.5758**. Exactly
equal. The model ranks the full field well (AUC 0.93, and it beat the grid on
2024–25), but **on this season it adds nothing to picking the top three**. The
2026 grid has been unusually predictive; a season where the front row converts
is a season where "read the grid" is hard to beat. Both numbers are published
rather than the flattering one alone.

*Reproduce: `analysis/phase_2026_deployment_model.py`*

## 13. Tuning the shrinkage constant — and what the flat curve gave away

`k` (`shrinkage_laps = 150`) sets how hard each 2026 slope is pulled toward the
pre-2026 prior: `(n·est + k·prior)/(n + k)`. It was a prior-strength *guess* made
when 2026 had two races and there was no honest way to tune it. Eleven races is
enough to stop guessing, so it was swept leave-one-race-out.

| k | LORO MAE | | k | LORO MAE |
|---|---|---|---|---|
| 0 (2026 only) | 0.4907 | | 250 | 0.4898 |
| 25 | 0.4906 | | 400 | 0.4895 |
| 50 | 0.4905 | | 800 | 0.4887 |
| 100 | 0.4903 | | 2000 (ignore 2026) | **0.4879** |
| **150 (current)** | **0.4901** | | | |

Two results, and the second matters more than the first.

**The curve is flat.** Across a range where `k=0` trusts 2026 alone and `k=2000`
effectively ignores it, MAE moves 0.57% end to end. `k` is not a lever worth
tuning — **left at 150**, since re-tuning to chase 0.45% would be fitting noise,
and the whole grid is inside the spread between individual races.

**It also slopes the wrong way.** If shrinkage were adding real signal, error
should rise as `k` grows and 2026 data is discounted. It falls, monotonically.
That is what prompted the check in §7 — and confirmed the published gain was
in-sample. A flat curve pointing the wrong direction is a smell worth chasing;
had `k` been re-tuned to 2000 on this table alone, the leak would have been
quietly buried under a "tuned hyperparameter" instead of found.

*Reproduce: `analysis/phase_2026_shrinkage_sweep.py`*

### Per-compound k — rejected, and the reason is the interesting part

§13 left one thread open: 2026 lap counts differ sharply by compound (HARD
4,915, MEDIUM 3,830, SOFT 1,354), so in principle each deserves its own prior
weight — a compound with plenty of evidence should lean on the prior less.
Swept the same way, leave-one-race-out, over a 3x3x3 grid.

| | LORO MAE |
|---|---|
| Global k=150 | 0.4901 |
| Best per-compound | **0.4878** (+0.48%) |
| Spread across all 27 combinations | 0.4878 .. 0.4916 (**0.78%**) |

The gain is *smaller than the spread of the grid it was found in*. Three free
parameters searching 27 combinations will beat a single value almost by
construction, and 0.48% is what that costs.

The decisive detail is not the size though — it is the direction. The winning
setting is : lean hardest on the pre-2026 prior
for HARD, the compound with **the most** 2026 evidence, and trust 2026 most for
MEDIUM. That is backwards from the entire rationale for splitting k. A result
that contradicts its own mechanism is fitting noise, whatever its MAE says.

**Rejected.** k stays global at 150.  now accepts a
per-compound mapping anyway, because the experiment needed it and a future
season with more data may revisit the question — but nothing passes one.


## 14. The "transferable" half of §7, finally measured

§7 splits the engine in two: regime-sensitive components get shrinkage,
transferable ones (pit loss, SC hazard, fuel physics) pool every season. The
argument for pooling the safety car is that it belongs to circuits and
marshalling rather than to cars. Reasonable — and, until now, **assumed**. It is
also not a harmless assumption: SC probability sets when the simulator expects a
cheap stop, so it moves the strategy call directly.

Eleven races of 2026 track status is enough to check. Whole races are
bootstrapped (10,000 resamples) so "different" has to clear small-sample noise:

| | SC periods | Laps | Per-lap hazard | 95% CI |
|---|---|---|---|---|
| pre-2026 (70 races) | 46 | 4,213 | 0.01092 | [0.00797, 0.01405] |
| 2026 (11 races) | 6 | 673 | 0.00892 | [0.00416, 0.01445] |

2026 runs 18% lower as a point estimate — 0.55 SC periods per race against 0.66
— but the intervals overlap almost entirely. Six SC periods simply cannot
separate themselves from the pooled rate. **The assumption holds**: pooling the
hazard across the reset is now supported by data rather than by argument.

Worth stating plainly, because it is the weaker kind of result: this is a
*failure to detect a difference*, not proof of no difference. The 2026 interval
is wide enough to accommodate a real ±40% shift. It should be re-run at
season's end, when 23 races will roughly halve that interval.

### The bigger hole this uncovered: the VSC is invisible

The table above counts what the engine counts, and the engine counts track
status `4` — a **full** safety car — and nothing else. A *virtual* safety car
(`6`/`7`) also neutralises a race and also makes a stop cheaper, and it turns
out to be at least as common:

| 2026 | Periods | Per-lap hazard |
|---|---|---|
| Safety car only — what the engine models | 6 | 0.00892 |
| **Safety car + VSC — what actually neutralises a race** | **20** | **0.02972** |

**The engine sees 6 of 20 neutralisations — 30%.** Worse, **5 of the 11 races
had no full SC but did have a VSC**, so the simulator treats them as completely
event-free when in fact a cheap-stop window opened. Pre-2026 the same gap exists
but is milder (46 → 73, +59%), which means it is not even a constant bias — it
has grown under the new regulations.

Re-running the transferability test on the VSC-inclusive rate keeps the same
verdict, but far more marginally: 2026 at 0.02972 [0.02102, 0.04032] against
pre-2026's 0.01733 [0.01351, 0.02135] — a **+71.5%** point difference with
intervals that barely touch. The conclusion above survives; it is much thinner
than the safety-car-only numbers make it look.

**Why widening the match to `4|6|7` would be the wrong fix.** The simulator
prices a stop under neutralisation at `pit_loss_sc_s = 11.0` against a full
green-flag loss — roughly half. That discount is earned by the field *bunching*
behind a safety car. Under a VSC everyone is slowed against a delta and the pack
never closes up, so a VSC stop saves real time but distinctly less. Lumping them
would trade a known under-count for an unknown over-credit.

### The three-state fix

The engine now models **green / VSC / full SC** as distinct states, with tiers
taken from the regulations and reported practice rather than invented:

| State | Lap-time factor | Pit loss | Why |
|---|---|---|---|
| Green | 1.00 | ~21 s (measured per track) | — |
| **VSC** | **1.35** | **16 s** | field slowed, never bunches (reported 15–18 s) |
| Full SC | 1.40 | 11 s | field bunches behind the pace car (12–14 s) |

`SafetyCarModel` carries a second hazard calibrated from VSC-only laps (SC laps
excluded, so a race escalating VSC → SC isn't double-counted), and
`sample_states` returns `0/1/2` with the full SC winning any overlap. Both
hazards are shrunk per circuit on the same footing — that mattered, because the
engine uses the *per-track* models, so calibrating only the global one would
have confined the fix to a fallback path.

Measured on all 81 races available at round 11: SC 0.01064/lap, VSC 0.00901/lap — a **+85%**
neutralisation hazard. Across 20,000 simulated 60-lap races the share containing
at least one neutralised lap rises from **47% to 69%**. At Silverstone, Las
Vegas, Miami and the Hungaroring the VSC hazard now *exceeds* the SC hazard.

**How much does it change the actual call?** Less than the hazard change
suggests, and that is worth saying plainly. On a Silverstone 1-stop vs 2-stop
A/B the 2-stop's win probability moves 92.8% → 91.5% — the preference doesn't
flip. Modelling more neutralisation makes every race slower *and* every stop
cheaper, and those partly cancel for a decision that was already clear-cut. The
fix matters most where a call is marginal, which is exactly where the engine
reports a coin-flip anyway. It is the right model either way; it is not a
revolution in the recommendations.

Found by a reader asking, reasonably, whether "6 safety cars in 11 races" had
counted virtual ones. It had not.

### And the red flag, which is the biggest discount in the sport

The same audit, run against the Sporting Regulations rather than the code, found
a second missing state. Track status `5` — race suspended — appeared in the data
and was modelled nowhere.

It matters more than its rarity suggests. **Article 57** permits work on a car
stopped in the pit lane during a suspension, explicitly including *"changing
wheels and tyres"*. A red-flag tyre change is therefore **free** — it skips the
entire ~21 s pit loss, the largest single discount available in a race. It can
also satisfy the two-compound requirement outright: at Monaco, drivers who
changed under a lap-one red flag never needed a later stop at all.

Measured over the 81 races available at round 11: **8 had a red flag** (~1 race in 10), a per-lap hazard of
0.00205. Modelled as a fourth state with `pit_loss = 0` and, deliberately, a lap
factor of **1.0** — a suspension is dead time every strategy serves equally, so
it cancels in a between-strategy comparison, whereas the free tyre change does
not. Charging it as a slow lap would invent a penalty that isn't there.

State resolution is by severity — red flag > full SC > VSC — so an incident that
escalates counts once. Calibration check: the model produces a red flag in 11.5%
of simulated 60-lap races against 9.9% observed.

| State | Lap factor | Pit loss |
|---|---|---|
| Green | 1.00 | ~21 s |
| VSC | 1.35 | 16 s |
| Full SC | 1.40 | 11 s |
| **Red flag** | **1.00** (dead time) | **0 s** (Art. 57) |

### Tyre sets are finite — a guard that (currently) guards nothing

The third gap the regulations audit turned up: every stint needs a *fresh set*,
and the weekend allocation is 13 sets (12 on a sprint weekend), most of which
practice and qualifying consume. The optimiser knew stint *length* limits but had
no notion of set *count*, so nothing stopped it proposing a plan requiring more
sets of a compound than a team could field.

Rather than build an allocation model, the limit is read off what teams actually
managed — the observed distinct stints per driver-race-compound already
encodes whatever sets they had. Over 2023–26: 1 stint typical, 2 common, **3 rare
(1.4%)**, 4 essentially unheard of (**0.07%**, two cases in 3,030). Taking a
0.999 quantile gives HARD 3, MEDIUM 3, SOFT 4.

And then the honest part, which is why this is documented rather than
advertised:

| `max_stops` | Candidates | With set limits | Removed |
|---|---|---|---|
| 2 | 1,668 | 1,668 | **0.0%** |
| 3 | 4,398 | 4,398 | **0.0%** |
| 4 | 7,998 | 7,698 | 3.8% |

**At the engine's default settings it removes nothing.** With at most four
stints, the two-compound rule already forbids every plan the set limits would
have. It only bites at `max_stops=4`, which the engine doesn't use.

It is kept anyway, because a constraint that is currently slack is still the
difference between "this plan is feasible" being *true* and being *accidentally
true*. Tightening the quantile to 0.99 would make it bind — and would also throw
out 43 strategies teams genuinely ran. That would be fitting the constraint to
make it look useful, which is the opposite of the point.

One incidental catch: `SafetyCarModel`'s default `prob_per_lap = 0.013` sits
above **both** measured rates. It is only ever reached when
`track_status.parquet` is missing — the engine otherwise calibrates per track
from the data — so it never biases a real call, but the default is a fossil of
an early guess rather than a measurement.

*Reproduce: `analysis/phase_2026_sc_hazard.py`*

## 15. A transformer built from scratch — three wrong verdicts, and the one that held

The app takes plain-English questions ("fastest strategy for Mexico City",
"Verstappen is behind me on softs two laps old, lap 19"). Two parsers were built
and benchmarked against each other: a hand-written rule/slot-filler, and a small
transformer written from scratch — tokeniser, scaled dot-product attention,
multi-head wrapper, pre-norm encoder, joint intent + BIO-slot heads. 461,722
parameters, ~25 minutes on a CPU, served by a numpy forward pass so the deployed
API needs no torch (the same trick as the LSTM nowcast, §8).

Training data is synthetic and self-labelling: the generator picks the slot
values, so a query and its parse are emitted together and annotation costs
nothing. Every labelled example is decoded back and compared to gold — 98.0%
round-trips, the rest discarded — because a silent alignment bug would poison
training and surface only as a mysteriously bad model.

The evaluation set is **hand-written** (31 phrasings), never generated, in
deliberately different word order and register, and written **before either
parser was scored** — the same pre-registration as the locked race prediction.

This section is longer than the others because the first three answers it
produced were all wrong, and each was wrong in a way worth keeping.

### Verdict 1: "rules win" — one run, and not enough of it

The first result was a single training run: rules ship, the transformer ties on
intent and gives up 7 points of slot F1. It came with a confident explanation of
the "odd symmetry" of both parsers scoring exactly 0.516 on intent — they must be
failing on the same examples.

Then the same config was trained twice more, changing nothing but the seed. The
intent tie was a property of seed 0. The paragraph explaining it was explaining
nothing.

Two runs would have misled just as badly in the other direction: after seeds 0
and 1 the slot-F1 spread looked like **0.012** against a gap of 0.128 — a
ten-to-one margin, apparently decisive. Seed 2 landed at 0.626 and the spread
became **0.091**. A variance estimate from two points was wrong by a factor of
seven.

### Verdict 2: "the sample is too small to decide" — plausible, and still wrong

With three seeds the spread was intent 0.129, slot F1 0.091, exact 0.161 —
comparable to the gaps between the parsers. The conclusion drawn was that the two
were good at different halves and 31 examples could not price the trade.

That is a respectable-sounding answer and it was still wrong. It attributed to
sampling noise something that was a bug.

The bug surfaced from *using the app*, not from the benchmark. Asked "what is
undercut?", the transformer answered with the championship standings. The obvious
reading is that 450k parameters is too few. It isn't — the training data was
broken in two independent ways.

**Class starvation.** `build()` drew an intent at random and discarded any
sentence it had already emitted. Reasonable-looking, quietly fatal: `next_race`
takes no slots, so only six distinct sentences existed for it, and once those
were used every further draw was thrown away — while `undercut` (tracks x
compounds x two ages x lap x phrasing) never ran out. At n=60,000:

| intent | examples | share |
|---|---|---|
| undercut | 35,323 | 58.87% |
| recommend | 21,049 | 35.08% |
| race_result | 2,309 | 3.85% |
| degradation | 1,300 | 2.17% |
| **standings** | **13** | 0.02% |
| **next_race** | **6** | 0.01% |

Six examples. The model had not been undertrained on those classes; it had
effectively never seen them. Roughly 23% of the hand-written set is drawn from
the two classes the model had 19 examples of between them.

**No reject class.** `unknown` sat in the model's output space and *zero* of the
60,000 examples carried it — a weight that never received a gradient. Argmax over
six real intents was the only thing the model could physically do. A confidence
threshold would not have helped: "how do tyres work" came back as `degradation`
at **0.9995**.

Fixed with a per-intent quota (all seven classes at 14.29%, sparse intents
allowed to repeat once distinct phrasings run out) and 45 out-of-scope examples.
Fillers ("hey", "quick one -", "pls") apply to *every* intent — applied only to
the sparse classes they would have been learned as a cue for those classes,
trading a data bug for a subtler one.

**The intent spread then collapsed from 0.129 to 0.032.** The instability
reported as a property of a 31-example set was mostly the starved classes being
learned differently on each run — a data bug wearing the costume of sampling
noise. Verdict 2 was an honest reading of dishonest data.

### Verdict 3: the composition, and what it is measured against

| Hand-written, n=31 | Intent | Slot P | Slot F1 | Exact |
|---|---|---|---|---|
| rules | 0.516 | **1.000** | **0.845** | 0.290 |
| transformer, 3 seeds | 0.645–0.677 | 0.974–0.978 | 0.705–0.786 | 0.452–0.484 |
| **hybrid, 3 seeds** | **0.645–0.677** | **1.000** | **0.845** | 0.419–0.452 |
| *seed spread* | *0.032* | — | *0.081* | *0.032* |

| Generated templates, n=2000 | Intent | Slot F1 | Exact |
|---|---|---|---|
| rules | 0.863 | 0.961 | 0.799 |
| transformer, 3 seeds | 1.000 | 0.966–0.970 | 0.916–0.920 |

The transformer takes **intent 3/3 runs**, by +0.129 to +0.161 against a seed
spread of 0.032 — four to five times the noise, where in Verdict 1 the margin sat
inside it. The rule parser takes **slots 3/3**, at precision 1.000 against
0.974–0.978.

So the answer is neither of the two parsers originally built. **The hybrid
ships**: the model's intent, the rules' slots. It is strictly better than the
rule parser on every metric, and better than the transformer on slots while tying
on intent.

Two things make that more than a shrug:

*It was pre-registered.* The previous version of this section named the
experiment — "routing intent through the transformer and slots through the rules
is the obvious next experiment" — before the data confirming it existed.

*The split matches what each tool is for.* Classifying a whole utterance into one
of seven intents is pattern recognition; pulling "18 laps old" out and deciding
*whose* tyres they are is bounded logic with a checkable right answer. The
measurement agreeing with that reasoning is the reason to trust it rather than
to suspect it.

Composition is not free, though. The hybrid inherits the model's intent errors:
"verstappen is behind me on softs 2 laps old, lap 19 at monza" came back
`degradation` at 0.594 while the rule parser read it correctly. Fixed
structurally, not with a threshold — slots are evidence about intent, so a
sentence naming two cars on different tyres at a given lap is a duel whatever the
classifier scores it. A threshold would have to be tuned, and the only set
available to tune one against is the 31 examples that decide the benchmark.

### Why the transformer is still weak on slots

24.1% of tokens in the hand-written set are out-of-vocabulary — roughly one word
in four. The vocabulary is 426 words because it was built **entirely from the
synthetic templates**, while real speech uses *gearbox*, *glued*, *boxing*,
*fitted*, *gamble*, *fresh*, *mine*, *stopper*. **Synthetic data can only teach
the vocabulary it contains.** The model generalises well inside its 426 words and
is blind outside them; the rule parser degrades gracefully, ignoring unknown
words rather than being confused by them.

Note what this does *not* explain. OOV was 25.3% before the class fix and 24.1%
after — essentially flat — while intent accuracy moved a long way. Verdict 1
blamed OOV for both halves. OOV explains the **slot** weakness; the class
imbalance explained the **intent** weakness. One number was doing work it hadn't
earned.

### A bug the held-out set was structurally unable to catch

`normalise` collapsed punctuation to spaces, apostrophes included, so `"i'm"`
became `"i m"` before either parser saw it — and the rule parser's ownership
anchors are spelled `i'?m`, `he'?s`, `they'?re`. **Not one could ever match.**
Dead code since the parser was written. With no self-anchor nothing binds a tyre
to a car, so a fully specified duel came back asking a question it had just been
told the answer to.

Deleting apostrophes rather than spacing them moved the generated set from 0.908
to 0.955 slot F1 and 0.731 to 0.828 exact.

The held-out score did not move at all — 0.845 before and after. Every one of the
31 phrasings was written as *"im"*, *"hes"*, *"ive"*, without a single
apostrophe. **The evaluation set had inherited the same blind spot as the code it
existed to audit.** It was found by typing a contraction into the chat UI.

### Leakage caught in myself

Four of the templates written to expand the sparse classes were near-paraphrases
of held-out lines — "what's coming up next" against its "whats coming up next and
whos favourite". That file had been read earlier to diagnose OOV, and it came
back out through my fingers. Removed, and an overlap audit run across every
template; what remains is unavoidable domain vocabulary ("next grand prix").

The tell is that a template feels natural *because you remember reading it*. It
is recorded here rather than quietly fixed because the same reflex is why the
conditions below are conditions and not a to-do list.

### What this section cannot claim

**The held-out set is spent as an unbiased estimate.** It has been consulted
repeatedly across a day of debugging. Nothing was tuned against it — the class
fix came from a distribution audit and a user's bug report, the hybrid was
pre-registered, the leaky templates were removed — but a set you have looked at
six times is no longer the thing it was on first use. The numbers above are
honest and their error bars are wider than the table implies.

Not done, each for a stated reason:

* **A second hand-written set, written before the next attempt.** The binding
  constraint on every open question here. n=31 cannot resolve differences this
  size, and the current set has been seen too often.
* **Broadening the training vocabulary.** The obvious remedy for 24.1% OOV, and
  the diagnosis came from inspecting the held-out set, so tuning against it would
  be fitting the test.
* **The remaining rule-parser recall gaps.** Ages without a qualifier ("on hards
  20 laps"), anchors like "mine are", "we are", "ive got", "he has" — the last
  binds tyres to the wrong car. All eleven were found by reading held-out
  failures, so the same rule applies.
* **Teaching the model temperatures.** `track_temp` is extracted by the rule
  half, so the shipped hybrid handles it; the transformer alone has never seen a
  temperature and fumbles one. Adding it means regenerating and retraining, which
  is queued behind the fresh evaluation set rather than done piecemeal.

The shipped artifact is **seed 0**, not the best-scoring seed. Seed 1 scores
higher on the held-out set, and choosing it for that reason would be selecting a
model on the test set.

*Reproduce: `analysis/nlu_train.py --seed N --out ...`, `analysis/nlu_benchmark.py`
(scores every seed present, prints the spread, and reports a SPLIT verdict when
runs disagree)*


---

## 16. Sixteen races — and two circuits that weren't what their names said

At round 16 the four headline backtests were re-run on five more unseen races.
The first eleven reproduced exactly; every change came from the new five.

Two of those five ran at circuits the engine had never seen, while believing it
had. In 2026 the Spanish GP moved from Barcelona to a new circuit in Madrid
(Barcelona kept a race, as the "Barcelona GP"), and the Bahrain GP was held in
Malaysia. Everything keyed on event name, so Madrid inherited three years of
Barcelona's degradation, pit loss and safety-car history, Kuala Lumpur inherited
Sakhir's, and Barcelona's own history sat orphaned under a name it no longer
races under. The UI even drew Barcelona's outline for Madrid.

It was found *through* the backtest, which is exactly the situation where a fix
can quietly become tuning on the test races. It isn't one here — Madrid is not
Barcelona, whatever it does to a score — but that only holds if both columns are
published, so they are. The fix lives in the data (`f1se.data.circuits`), so
every consumer became circuit-correct at once.

| | 11 races | 16, before fix | **16, after fix** |
|---|---|---|---|
| Strategy stop-count vs field | 10/11 | 11/16 | **12/16** |
| Strategy stop-count vs winner | 8/11 | 9/16 | **10/16** |
| Degradation MAE, leave-one-out | 0.060 | 0.0544 | **0.0536** |
| Shrinkage vs old-car prior | +1.0% | −0.3% | **−0.2%** |
| Shrinkage better in | 8 of 11 | 10 of 16 | **10 of 16** |
| LSTM vs persistence | +13.4%, 11/11 | +13.1%, 16/16 | **+13.1%, 16/16** |
| Podium ROC-AUC | 0.93 | 0.935 | **0.935** |
| Podium hit@3, model vs grid | 1.73 vs 1.73 | 1.81 vs 1.88 | **1.81 vs 1.88** |

**The fix did what it should, and nothing else.** Kuala Lumpur flipped from a
two-stop miss to a correct one-stop once it stopped borrowing Sakhir's wear, and
Barcelona's degradation error fell from 0.150 to 0.123 s/lap once it had its own
history back. The LSTM and the podium model don't key on circuit and didn't move
at all — a free control that the change was scoped correctly.

**Strategy got worse on new races, and the cause is not fixed.** One of the five
new races matched the field before the fix, two after. Of the three still wrong,
two over-stop — and they are the two hottest races of the season, Monza at
55 °C and Madrid at 53 °C, both above anything in the eleven-race window the
thermal prior (§9) was validated on (max 51 °C). Zandvoort under-stops. Thermal
extrapolation is the obvious suspect for the first two, and it is deliberately
left as a suspect: diagnosing it from these races and then scoring on them would
be fitting the test, the same trap §15 describes. *(Resolved in §17 — on
independent races.)*

**Era shrinkage no longer earns its place.** +1.0% over the old-car prior at
eleven races was already marginal; at sixteen it is −0.2%, before *and* after the
fix. Correcting the circuits improved both models together — the prior went from
+9.8% to +12.0% over naive — so it left the gap where it was. The 2026-aware model
is not doing harm, but the evidence for preferring it has run out. The regime
shift in §7 is still real; this is a statement about the blend, not the reset.

**The grid baseline now beats the podium model**, by one podium slot in 48 —
within noise, but it is the direction, so it is published instead of the tie
that was.

*Reproduce: `analysis/backtest_2026_season.py`, `phase_2026_shrinkage_honest.py`,
`phase_2026_lstm_perrace.py`, `phase_2026_deployment_model.py` — all derive their
races from the data, so they re-run on whatever rounds are present.*


---

## 17. The thermal prior, tested where it was never tuned — rejected

§16 left two hot-race strategy misses (Monza 55 °C, Madrid 53 °C) as a named
suspect: the thermal prior (§9), a linear correction adding 0.006 s/lap of wear
per °C above 36 °C. Fixing it from those two races and then scoring on them would
be fitting the test. But 2023–25 is independent — the prior's 0.006 came from the
2026 backtest — so the test was run there instead: 54 dry races, leave-one-out,
prior on and off.

| Track temp | Prior ON matches field | Prior OFF |
|---|---|---|
| cool < 30 °C | 5/10 | **7/10** |
| mid 30–45 °C | 21/35 | 21/35 |
| hot 45 °C+ | 4/9 | 4/9 |
| **all** | **30/54** | **32/54** |

*After §19's zero floor on wear, the prior-ON column also scores 32/54. The
rejection rests on the slope regression below, which was never a stop count.*

It doesn't help anywhere, and on cool days it *under*-stops (Bahrain 2024 at
24 °C, Zandvoort 2025 at 28 °C both lose a correct two-stop). Stop count is a blunt
test, though — a shifted wear rate often doesn't move the stop decision — so the
prior's actual claim was tested directly: regress the leave-one-out model's
degradation-slope error on track temperature, over the same 54 races.

> **Fitted: −0.0000 s/lap per °C, 95% CI [−0.0014, +0.0012]** over 143
> race-compounds. The prior assumed +0.0060 — over four times the top of the
> interval.

**There is no temperature effect left to correct.** In hindsight the reason is
structural: degradation is modelled *per circuit*, and a circuit runs at much the
same temperature every year, so the per-track slope already contains it. A
temperature correction on top double-counts. §9's 4/8 → 7/8 was real arithmetic
on the eight races the prior was tuned on — the same in-sample trap §7 describes,
caught one level up.

**Switched off** (`ThermalPrior.sensitivity` 0.006 → 0). The decision rests on the
2023–25 evidence alone, which made the 2026 backtest a genuine test of it rather
than the input to it:

| 2026, 16 races | Prior ON | **Prior OFF** |
|---|---|---|
| stop-count vs field | 12/16 | **13/16** |
| stop-count vs winner | 10/16 | **11/16** |

Madrid is fixed. **Monza is not** — it still two-stops with the prior off, so its
miss has another cause, now unexplained rather than misattributed. *(Found in §19:
the engine's soft tyre was predicted to wear at about zero.)* Australia
flipped the wrong way at 36 °C, where the prior's adjustment was ~zero, so it was
already a coin-flip between one and two stops.

The mechanism stays in the code at sensitivity 0, so it can be re-tested if a
better-conditioned temperature signal turns up (a per-session deviation from each
track's usual temperature, say). The UI's track-temperature control currently
moves nothing — that is a product decision pending, not an oversight.

### And era shrinkage — kept, on probation, with the rule written down first

§16 found the 2026 blend at −0.2% against the plain old-car prior. Unlike the
thermal prior there is no independent data to settle it now: 2023–25 can't test
a blend whose whole point is the 2026 cars. So it stays, for two reasons that
aren't "it's already built": it is a statistical tie that wins 10 of 16 races, and
the censoring guardrail (§11) is built on it — switching base models means
re-validating that too, and the only place to do it is the same 16 races.

What it doesn't get is an open-ended pass. **Pre-registered here, before those
races exist:** on 2026 rounds 17–23 only, scored leave-one-out, if shrinkage does
not beat the old-car prior on mean pace-loss MAE, it is removed. Seven races is a
small sample; writing the criterion down now is what stops it being re-argued
afterwards in whichever direction the numbers point.

*Reproduce: `analysis/thermal_out_of_sample.py` (stop counts) and
`analysis/thermal_out_of_sample.py --slopes` (the slope regression).*

---

## 18. Twenty-one races — and every strategy miss points the same way

Lap timing for rounds 17–21 arrived seven weeks late. F1's timing archive began
requiring an F1 TV account in October, and it refuses GitHub's runners outright
even with one, because it blocks datacenter IPs. Lap data is now pulled from a
home connection (`scripts/refresh_laps.ps1`). Results never stopped flowing, so
the podium model and pre-registration were unaffected.

The four backtests were re-run with the thermal prior off (§17). Leave-one-out
now predicts each race from twenty others rather than fifteen, so old races can
move too. The stop counts, LSTM and podium figures for rounds 1–16 are unchanged.
Shrinkage on those sixteen went from −0.2% to −0.0%, still better in 10.

| | 16 races | **21 races** | rounds 17–21 alone |
|---|---|---|---|
| Strategy stop-count vs field | 13/16 | **14/21** | 1/5 |
| Strategy stop-count vs winner | 11/16 | **12/21** | 1/5 |
| Degradation MAE, leave-one-out | 0.054 | **0.054** | |
| Shrinkage vs old-car prior | −0.2%, better in 10 | **−0.9%, better in 13** | interim, below |
| LSTM vs persistence | +13.1%, 16/16 | **+12.5%, 21/21** | 5/5 |
| Podium ROC-AUC | 0.935 | **0.936** | |
| Podium hit@3, model vs grid | 1.81 vs 1.88 | **1.81 vs 1.81** | 9 vs 8 slots |

**Strategy got one of five new races right, and all seven of its 2026 misses
are the same mistake.** Singapore, Austin, Mexico City and São Paulo all join
Melbourne, Montreal and Monza: the engine two-stops where the field one-stopped.
It never under-stops in 2026. These were not hot races (26–43 °C), so this is
not the thermal story §16 suspected.

The same engine does not have this lean in general. On the 54 independent
2023–25 races of §17, 15 of its 22 misses are *under*-stops. A bias that runs the
opposite way in each era is something about 2026, not about the optimiser. The
leading suspects are that the 2026 model believes in more wear than the 2026
tyres deliver, or that it prices the stop too cheaply. Neither is fixed here.
Diagnosing it from these seven races and then scoring on them would be fitting
the test again. The fix has to be found on data it isn't scored on.

**The other numbers held.** The LSTM still wins every race, and the slightly
lower mean comes mostly from São Paulo (+2.9%, its weakest race of the season). The
grid baseline's one-slot edge from §16 is gone: model and grid have both hit 38
of 63 podium places. The walk-forward deployment model (§12) hit 39, which is
also noise, so the decision stands.

**Era shrinkage, interim only.** Over rounds 17–21, shrinkage's pace-loss MAE is
0.581 against the old-car prior's 0.561 (−3.6%): better in three races, worse
in two, behind on the mean mostly because of Mexico City. The rule written in §17 judges it on
rounds 17–23, so there is no verdict until Abu Dhabi. These numbers are
published now so the verdict can't be framed later around whichever subset
reads best.

*Reproduce: the same four scripts as §16; all derive their races from the data.*

---

## 19. Why the engine over-stopped — a soft tyre that never wore out

§18 left one pattern open: all seven 2026 stop-count misses were the engine
two-stopping where the field one-stopped, while on 2023–25 the same engine's
misses mostly ran the other way. Scoring candidate fixes on stop counts would
have meant tuning on the very races the backtest reports. So the diagnosis
never looked at the field's choice. It asked the engine to account for its own.

**The decomposition.** For every 2026 race, the engine's best one-stop and best
two-stop plan (leave-one-out, as in the backtest) were split into the terms the
simulator sums. Averaged over the races where it chose two stops:

| Two-stop minus one-stop | s |
|---|---|
| tyre wear (slope × age) | **−33.6** |
| fresh-tyre pace (compound base) | −7.1 |
| cliff prior | −3.1 |
| safety-car / VSC discount | −1.6 |
| pit-lane loss | +22.7 |
| per-stop penalty | +5.3 |

Wear was buying the second stop. In the races where it one-stopped, wear was
worth only −11.9 s.

**The cause, checked against each race's own measured wear.** The engine was
not predicting too much wear. Signed, it predicted too little, and the soft was
far out: **0.011 s/lap predicted against 0.049 measured**. At six tracks the
predicted soft rate was negative, a tyre that gets faster as it ages (Melbourne
−0.153 s/lap). A soft that barely wears makes "softs plus an extra stop" nearly
free.

It came from how the 2026 shift reaches a track with no 2026 laps of its own,
which in a leave-one-out fit is every held-out track and, in use, every track
on its first visit of the year. Such a track gets its old-car rate plus the
compound's era shift. That shift was the change in the *pooled* slope, −0.040 s/lap for
softs, and the pooled slope weights each stint by roughly the cube of its
length. 2026 teams ran 3.5 times as many soft laps in 25-lap-plus stints as in
2025 (at 0.017 s/lap), and the end-of-race dashes of eight laps or fewer came
out *negative* (−0.040). A change in how teams use the soft read as a change in
the tyre.

**The rule, written down before any fix was scored:** a change is accepted only
if it lowers the leave-one-out wear-prediction error on 2026 *and* does not raise
it on 2023–25. Stop counts are then reported once, whatever they show.

| Candidate | wear error 2026 | 2023–25 | |
|---|---|---|---|
| as was | 0.0543 | 0.0509 | |
| **B. floor predicted wear at zero** | **0.0498** | **0.0496** | **adopted** |
| C. drop stints ≤ 8 laps from the fit | 0.0510 | 0.0510 | rejected: worse on 2023–25 |
| B + C | 0.0492 | 0.0498 | rejected: worse than B alone on 2023–25 |
| **B + D. era shift from the median stint** | **0.0480** | **0.0496** | **adopted, with a caveat** |

B has no parameter. It encodes that a tyre doesn't gain pace with age
(`DegradationModel.slope`; fitting code still reads the raw rate). C's eight-lap
threshold came from looking at 2026 data, and it failed on the independent
races anyway. D counts each stint once: the per-stint soft shift is −0.027, not
−0.040, and hards moved the other way (+0.014). **The caveat:** D only touches
2026 predictions, so the 2023–25 half of the rule could not have caught it. Its
only independent test is the races still to come.

A third fix is a plain bug. The pit-loss estimator excluded only full
safety-car stops, so stops under a VSC or yellow were scored as green. Monza
2026's VSC stops read as 45–58 s of pit-lane time. Pooled across years the
medians barely moved (Monza 25.4 → 25.2 s), and the fix changed no stop count.
It would have pushed toward *more* stops, not fewer, if it had.

| 2026, 21 races | before | after |
|---|---|---|
| Strategy stop-count vs field | 14/21 | **15/21** |
| Strategy stop-count vs winner | 12/21 | **13/21** |
| Exact tyre set vs winner | 4/21 | **5/21** |
| Wear-prediction error | 0.0543 | **0.0480** |
| 2023–25 stop-count vs field (guard) | 32/54 | **32/54** |
| Shrinkage vs old-car prior | −0.9%, better in 13 | **−0.7%, better in 14** |

Melbourne is fixed. **Six over-stops remain** (Montreal, Monza, Singapore,
Austin, Mexico City, São Paulo). Wear is still the largest term behind them
(−31.8 s on average; the soft is still predicted 0.020 s/lap too gentle), and two
more now show. The fresh soft is credited with a large pace advantage (Monza
−29 s, Singapore −15 s over a race), and the hand-set cliff penalises the long
soft stint in the engine's own one-stop (Montreal −25 s, Mexico City −20 s). The
pace advantage is the
track-evolution confound PROJECT_CONTEXT names: softs run later in the race
than mediums, on a rubbered-in track, so they can look faster than they are. Whether the 2026
fuel load is still 110 kg is unresolved; published sources disagree, and the
fuel correction assumes it. None of these were changed here.

**Honesty about the forking paths.** The wear error on 2026 was examined from
several angles before B and D were chosen, so their 2026 improvement is not
clean evidence. The clean test is the next two races, Qatar and Abu Dhabi,
scored by this engine as committed on 22 November 2026, with no changes in
between. *(It changed once more on 23 November, under a stricter protocol: §20.)* The shrinkage probation of §17 is also now judged on the D version of
the blend, which is the model in use from this date.

*Reproduce: `analysis/strategy_bias_diagnosis.py` (the decomposition),
`analysis/backtest_2026_season.py` (stop counts and wear error),
`analysis/thermal_out_of_sample.py` (the 2023–25 guard).*

---

## 20. Pushing further — one change kept, two rejected, and a protocol for it

After §19 the 2026 stop counts had been looked at too often to choose anything
on. So the next round ran under a stricter protocol:

- A change to the engine's **structure** (not specific to the 2026 cars) is
  developed on the **54 independent 2023–25 races** only. If it helps there, it
  is scored on 2026 **once**, and that result decides.
- A **2026-only** change is judged on 2026 wear-prediction error, as in §19.
- Every data-derived prior is fitted with the predicted race removed. That
  matters most for anything built from stint lengths, which *are* the strategy.

**Kept: a 2026-only wear rate for a track's first visit.** §19's fallback still
took a track's *old-car* rate and shifted it. The alternative ignores the
track's history and uses the 2026 median-stint rate for the compound outright
(`era_delta="replace"`, now the default). Every held-out race in a backtest goes
through this path, and so does every track's first race of a season.

| | §19 engine | **2026-only fallback** |
|---|---|---|
| Wear-prediction error, 2026 | 0.0480 | **0.0432** |
| Soft wear bias, 2026 | −0.020 | **−0.012** |
| Stop-count vs field | 15/21 | **15/21** |
| Exact tyre set vs winner | 5/21 | **6/21** |
| Shrinkage vs old-car prior (pace-loss MAE) | −0.7%, better in 14 | **−1.0%, better in 10** |

The two wear measures disagree. The stint-level error (the rule's measure) falls
10%. The lap-level pace-loss comparison, where long stints dominate and which
§17's probation uses, gets slightly worse. It is kept on the rule written down
in advance, and the disagreement is recorded here rather than resolved by
picking the friendlier number. It also makes the 2026 blend's probation harder
to pass, not easier.

**Rejected: a cliff derived from stint lengths.** The hand-set cliff starts the
soft's fall-off at 18 laps, while a quarter of 2026 soft stints ran past 25.
Onsets taken from the era's own stint lengths were developed on 2023–25:

| Cliff onset | 2023–25 match | over | under |
|---|---|---|---|
| **fixed (S 18 / M 28 / H 38)** | **32/54** | 7 | 15 |
| 75th pct of stint lengths | 32/54 | 9 | 13 |
| 90th pct | 31/54 | 7 | 16 |
| median | 30/54 | 15 | 9 |
| none | 31/54 | 7 | 16 |

Nothing beats the fixed cliff, and a tie doesn't earn a change, so it was never
scored on 2026. `CliffPrior.from_stints` stays available for a re-test.

**Rejected: compound pace measured car against car.** The per-track fresh-tyre
gaps between compounds are noisy. Monza 2026 had a new soft 1.45 s/lap faster
than a medium, Zandvoort 2.07 s/lap slower, while the median race measured about
−0.18 s. The alternative measures the gap from cars on different compounds on
the *same lap*, with lap and driver effects, so fuel, track evolution and car
speed cancel. Raw lap times are used, so no fuel assumption enters. It is then
pooled per era (`models/compound_pace.py`). On each held-out race's measured gap
it halved the error (2026: 0.728 → 0.379 s/lap; 2023–25: 1.243 → 0.951). It
also passed development: **2023–25 stop counts 32/54 → 35/54**.

**Then it failed its one 2026 test: 15/21 → 13/21.** Monza was fixed, but
Melbourne, Shanghai and Miami broke, and the engine chose soft–medium–soft almost
everywhere. Giving the soft its true pace advantage at every track, while its
wear is still under-predicted by 0.012 s/lap, makes soft-heavy two-stops win
again. One soft error was compensating for another. It is not in the engine.
Trying combinations until one scored on 2026 is exactly what the protocol rules
out.

**Where that leaves it.** 15/21 vs field and 13/21 vs winner, with the same six
over-stops. The next lever is now clear: the soft's remaining wear
under-prediction. Until that is fixed, a better soft *pace* makes the
recommendations worse. Qatar and Abu Dhabi are scored on the engine as committed
on 23 November 2026.

*Reproduce: `analysis/strategy_dev.py current|cliff_q75|pace_lapfe|…` (the
2023–25 development runs), `analysis/backtest_2026_season.py`.*

---

## 21. Tyre management — looked for, not found

§20 ended on the obvious next idea. The engine uses one wear rate per track and
compound for every stint length. Teams say they manage tyres on long stints, so
short pushed stints should wear faster and long managed ones should cost pace.
If that were true, the engine would make short stints, and so extra stops, look
too cheap. Before modelling it, the data was asked whether the effect exists.

Pooled, it seems to: 2023–25 hards wear 0.07 s/lap in short stints and 0.027 in
40-lap-plus ones. But stint length isn't random. Low-wear tracks get long
stints, so the pooled pattern can be the tracks rather than the drivers. Both of
management's signatures were therefore measured *within* each race:

| Within race | 2026 | 2023–25 |
|---|---|---|
| Wear, 12-lap minus 30-lap stint (s/lap): soft | +0.022 [−0.033, +0.098] | +0.013 [−0.009, +0.035] |
| medium | −0.017 [−0.065, +0.020] | **−0.018 [−0.034, −0.003]** |
| hard | +0.003 [−0.029, +0.040] | +0.014 [−0.000, +0.030] |
| Pace cost per +10 laps of planned stint (s/lap) | −0.007 [−0.059, +0.057] | +0.017 [−0.032, +0.038] |

Neither shows up. The one interval that excludes zero, the old-car medium, goes
the wrong way: short medium stints wear *less*. Short opening stints in traffic
and safety-car-shortened stints are the likely reasons. At this data's
resolution, a driver's tyre management within a race is not measurable.

**Management that starts mid-stint** would escape a test on stint length, but
not one on shape: it should flatten the second half of a long stint, where a
cliff would steepen it. In 20-lap-plus stints, against the same-lap field:

| Second-half minus first-half slope (s/lap) | 2026 | 2023–25 |
|---|---|---|
| hard | −0.006 [−0.025, +0.008] | **−0.011 [−0.016, −0.005]** |
| medium | −0.004 [−0.019, +0.010] | +0.001 [−0.008, +0.012] |
| soft | +0.009 [−0.011, +0.028] | **+0.019 [+0.001, +0.035]** |

Old-car hards flatten slightly, as management (or a tyre settling in) would
predict. Old-car softs steepen, the direction of the cliff prior (§3). Nothing
is significant in 2026, and the sizes are small: 0.01 s/lap over a 25-lap
second half is 1–2 s, against a ~23 s pit stop. Team radio was considered as
direct evidence and set aside. There are no transcripts, only the few clips per
race the broadcast chose to air, coded wording, and 2026's routine lift-and-coast
for energy recovery, which reads the same as tyre saving.

**Not modelled.** A stint-length wear model would have three or four free
coefficients fitted to noise. It could well have passed the 2023–25 development
check by luck, which is the exact failure the protocol exists to stop. The
pooled pattern is already where it belongs, in each track's own wear rate.

What this leaves for the six remaining over-stops is §20's conclusion. The
largest term is the soft's remaining wear under-prediction (−0.012 s/lap on
average, larger at some tracks), and a better soft pace estimate only helps once
that is fixed. The next real evidence is Qatar and Abu Dhabi.

*Reproduce: `analysis/tyre_management_check.py`.*

---

## 22. Practice long runs — reading a track's wear before its race

The engine's blind spot is a track's first race of a season. With no laps of its
own in the era, its wear is borrowed: since §20, the era's median-stint rate for
the compound. Old-car history was tried as a better guide and failed (wear
error 0.0451 against 0.0432). How hard a track is on tyres barely carries over
the rule change (r = 0.25 across 19 tracks). Teams don't borrow; they measure
it in practice, and practice comes before the race, so it is fair evidence.

`analysis/practice_longruns.py` pulls the practice a strategist would use (FP2,
or FP1 on a sprint weekend) and keeps long runs of 6+ clean laps. Laps beyond
1.5% of the run's median are dropped and the slope is Theil–Sen, correcting only
for fuel burned within the run (0.03 s/kg × 1.69 kg/lap, the race model's own
figures). That cleaning was chosen looking at 2026: it raised the
practice-to-race correlation from 0.24 to 0.41.

Practice reads high, since teams push harder than in a race, so it needs an
offset and a weight against the fallback:

    slope = (n × (practice − offset) + k × fallback) / (n + k)

**Both were fitted on 2023–25 only**: an offset of +0.048 s/lap, and k = 150 from
a grid, the same value the era blend already uses. Then 2026 was scored once,
with each race's median stint slope as the yardstick:

| Wear-prediction error | 2023–25 (fitted) | **2026 (scored once)** |
|---|---|---|
| fallback only | 0.0500 | 0.0432 |
| practice-informed | 0.0460 | **0.0389** |

**Adopted** (`models/practice.py`): a track with no race laps yet this season
blends in that weekend's practice when it has been pulled. The backtest gives
each held-out race its own practice, as the engine would have had live.

| 2026, 21 races | §20 engine | **with practice** |
|---|---|---|
| Wear-prediction error (backtest) | 0.0432 | **0.0387** |
| Stop-count vs field | 15/21 | **14/21** |
| Stop-count vs winner | 13/21 | 12/21 |
| Exact tyre set vs winner | 6/21 | 6/21 |

The stop count drops by one. Zandvoort becomes the season's first *under*-stop
(one stop where the field ran two), and the six over-stops of §19 remain. The
rule written in §20 judges a 2026-only change on wear, because these stop
counts have been examined too often to decide on, so it is kept and the drop is
published beside it.

**What the run of fixes now says.** Since §18, wear error has fallen 28%
(0.0543 → 0.0387), and the stop count has gone 14 → 15 → 14. Better wear no
longer moves the decisions. The decomposition (§19, §20) points at what does:
the per-track fresh-tyre pace gaps between compounds, and the hand-set cliff.
The one attempt at the first (§20, same-lap pace) failed on 2026. That is where
the next real gain is, and it should be developed on 2023–25 and judged on
Qatar and Abu Dhabi, not on these races again.

For live use, practice has to be pulled from a home connection after Friday's
session (`scripts/refresh_laps.ps1` now does it). Without it, a new track falls
back to the era rate, as before.

*Reproduce: `analysis/practice_longruns.py 2023 2024 2025 2026`,
`analysis/practice_wear_test.py`, `analysis/backtest_2026_season.py`.*

---

## 23. The stop count, pushed directly — and why it won't move

With wear no longer the bottleneck (§22), two direct attempts on the stop count
itself:

**The same-lap compound pace of §20, re-tested.** §20 predicted it would help
once soft wear was fixed, and soft wear has since been fixed twice. Re-tested
once on that stated reason: **14/21, unchanged.** It fixes Monza and Zandvoort
and breaks Shanghai and Miami. The prediction was wrong; not adopted.

**A per-stop cost learned from the season so far.** The field one-stopped in
16 of 21 races, and the engine's two-stop calls often won by only 8–14 s on
paper. So perhaps the margin a team needs before taking an extra stop is a
property of the season. Before each round, an extra per-stop cost (−10 to
+30 s) was chosen to best match that season's *earlier* rounds, so every call
was made before its race (`analysis/stop_penalty_walkforward.py`):

| | fixed penalty | learned from the season so far |
|---|---|---|
| 2023–25 (development) | **37/65** | 34/65 |
| 2026 | 13/20 | 13/20 |

It fails on development, and the learned value swings from −5 to +20 s within a
season. There is no stable preference to learn. Rejected.

**Why neither works.** Accuracy by the engine's own margin between its best
one-stop and two-stop:

| Margin | 2026 correct | 2023–25 correct |
|---|---|---|
| under 10 s | **9/10** | 14/24 |
| 10–20 s | 4/9 | 17/30 |
| over 20 s | 0/1 | 6/11 |

The engine's confidence carries no information about whether it is right. Its
close 2026 calls are nearly all correct; its clear ones mostly are not. The
misses are not near-ties tipping the wrong way, which tuning could fix. They are
a few races where the engine is confidently wrong, always toward the extra stop.
That is the signature of something the engine does not model at all rather than
a mis-set dial, and the dials it has have now been tested from every side the
data allows. Candidates worth testing on new data, not these races:

- tyre allocation: the plans assume a fresh set at every stop, while teams race
  on whatever qualifying left them;
- per-race rules such as Qatar's stint caps (`data/race_rules.json`);
- what the timing data cannot show: team-specific wear, and the risk a leader
  avoids by not stopping again.

The headline stays 14/21. The test that can move it is the races still to come.

*Reproduce: `analysis/strategy_bias_diagnosis.py --years 2023,2024,2025` then
`--years 2026` (margins), `analysis/stop_penalty_walkforward.py`.*

---

### The pattern

Six times the sophisticated option (boosted trees, a fitted cliff, a
recalibrated fuel coefficient, an evolution decomposition, trusting six races of
2026 form, training the deployed model on the season it predicts) was built,
evaluated honestly, and **rejected in favour of a simpler, better-validated
alternative**. Once — the sequence model — complexity **earned its place** on
the identical leakage-safe footing. That's the whole point: the framework isn't
biased toward simple *or* complex; it's biased toward what the held-out data
supports. Parsimony plus domain knowledge, verified at every step.

And once — the NLU transformer, §15 — the answer was **neither**: the model wins
intent, the rule parser wins slots, and what ships is the composition of the two.
That section is kept at length because the framework got there only after
returning three wrong verdicts in a row — a single-run result, a variance
estimate from two points that was off by a factor of seven, and an appeal to
sample size that turned out to be a data bug in costume. Each was a defensible
reading of the evidence available at the time. The discipline isn't that the
first answer is right; it's that the answer keeps getting re-derived when new
evidence arrives, and the wrong ones stay on the page.

---

## 24. The baseline that should have come first

The project's rule is to beat a dumb baseline before anything else, and the
stop count never had one. **Calling one stop every time scores 16/21 on 2026**
(16/20 on the 20 races with a breakdown; Monaco has no feasible one-stop), against the engine's
14/21. On 2023–25 the engine does beat it, 41/65 against 37/65. A classifier
learned from the simulator's own breakdown terms, leave-one-out over all 75
races, reached 16–17/20 on 2026 and 35–40/65 on 2023–25 across six variants:
no better than the baseline once the choice among variants is counted. The
backtest now prints the baseline beside the score.

Also tested this round, and kept off: used-set starting ages (measured: a soft
after a stop starts 1.7 laps old, a repeat soft 2.5). They changed no 2026 call
and cost 2023–25 three races. Kept: the Qatar stint caps of 2023 (18 laps) and
2025 (25) in `data/race_rules.json`, which lift 2023–25 from 32/54 to 34/54.
Pit loss is the same in both eras (22.6 s median), and misses are no more
common in safety-car races, so neither explains the 2026 over-stops.

---

## 25. Season's end — the verdicts

| Pre-registered or deferred | Result |
|---|---|
| Podium calls (5 races) | model **8/15**, grid baseline **8/15** — a tie |
| Strategy calls (Qatar, Abu Dhabi) | Qatar **missed**: Pirelli capped stints at 27 laps on 23 Nov and the cap was never entered before the call locked. Abu Dhabi **correct**, S-M-S, the winner's exact tyres |
| Era-shrinkage probation (§17, rounds 17–23) | the blend as pre-registered **fails** (−0.3% vs the old-car prior); the version adopted on 23 Nov passes (+2.0%) but helped choose itself on rounds 17–21. Clean evidence for it is two races (+7.5%) |
| Safety-car transferability (§14, 23 races) | full SC: no era difference (−20%, intervals overlap). **SC + VSC: +60%, intervals disjoint** — now acted on |

**The VSC fix.** 2026 VSCs ran at 1.93× the pooled rate. Each track keeps its
own pattern, scaled by that measured ratio for current-era sims
(`vsc_era_ratio`); the full-SC rate stays pooled. No 2026 stop count changed.
The sensitivity path had been dropping the VSC and red-flag states whenever it
rescaled the SC risk; fixed in the same change.

**Season backtest, 23 races, official caps applied:** stop count **16/23**,
level with "always one stop" (16/23); winner's stop count 14/23; exact tyres
8/23; wear error 0.038 s/lap. For 2027, the regulations carry over, so 2026
becomes the same-era prior and the strategy fixes of §19–24 can be developed on
2026 and tested on 2027, the separation this season never had.

---

## 26. Two leaks an external review found

A December 2026 review of the repository flagged two leaks in the code. Both
were real.

**Podium team form saw the race it predicted.** Team form was lagged by *row*
on a frame sorted by team and race. A team has two drivers per race, so the
second teammate's "previous row" was the first teammate in the same race: a
causality test (change one race's result, check that race's features) moved
team form for 11 of 22 drivers. It is now lagged by race, and
`tests/test_feature_causality.py` keeps it that way. Fixed, the model is
*better*: 44 of 69 podium slots over 2026 against 41 before (grid baseline 41),
ROC-AUC 0.939. A feature that leaks for half the field adds noise to training.
The five pre-registered calls stay as scored; their features had no same-race
result to leak, though the model was trained on the leaky version.

**The season backtest refitted wear and nothing else.** Pit loss, safety-car
and VSC hazards (including §25's VSC ratio), stint and set limits and the
overtaking prior were fitted on the full season, the target race and every
later one included. Leave-one-race-out was also not chronological. The engine
now builds `as_of=(year, round)` from earlier races only, plus that weekend's
practice, and the backtest rebuilds it before every race
(`tests/test_engine_as_of.py`).

| 2026, 23 races | leave-one-out (leaky) | **walk-forward** |
|---|---|---|
| Stop count vs field | 16/23 | **16/23** |
| Stop count vs winner | 14/23 | **14/23** |
| Exact tyre set vs winner | 8/23 | 7/23 |
| Wear-prediction error | 0.038 | **0.043 s/lap** |

The strategy calls did not depend on the leak. The wear error rises because an
early-season race now has only the races before it. Earlier sections' numbers
were measured leave-one-out and are left as published, with this as the
correction. The 2023–25 development runs (`strategy_dev.py`) remain
leave-one-out for wear with pooled calibrations; they choose between variants
but are no longer quoted as headline results.

---

## 27. Stronger baselines, ablations, calibration

The rest of the review's first phase, everything walk-forward.

**Strategy stop count, 2026 (23 races).**

| | matches field |
|---|---|
| engine | 16/23 |
| always one stop | 16/23 |
| the field at this circuit last time | 16/23 |
| the field's usual choice at this circuit | 14/23 |
| the field at the previous race | 18/23 |

"Previous race" leads on 2026 only because the season ran in long one-stop
streaks: on 2024–25 it is the *worst* of these (20/46, against 24–25 for the
others). The engine beats none of the steady baselines.

**Ablations** (one component off, everything else unchanged):

| switched off | matches field | calls changed |
|---|---|---|
| nothing | 16/23 | |
| safety-car model | 15/23 | Barcelona |
| tyre cliff | 14/23 | Barcelona, Abu Dhabi |
| per-stop penalty | 15/23 | Spa, Zandvoort, Las Vegas |

Each component earns one or two races. None of them touches the six
over-stops of §19, which is consistent with those coming from something the
engine does not model.

**Podium calibration** (model trained before 2026, scored on 2026): Brier 0.070
against 0.118 for the base rate, and each race's probabilities sum to 3.08 on
average (range 2.29–3.67). Mildly overconfident above 70% (0.84 predicted, 0.71
observed). Isotonic calibration fitted on 2025 made it worse (Brier 0.0701);
rescaling each race to sum to three improved Brier (0.0685) but worsened log
loss (0.217 → 0.233). Neither is adopted. An Elo rating (K fixed at 16) hits 29
of 69 podium slots, against the model's 44 and the grid's 41.

![Podium reliability, 2026: predicted chance against the share who made the podium, per bin, with 95% intervals](../analysis/figures/podium_reliability_2026.png)

*Reliability on the clean 2026 data (§30): every bin's 95% interval crosses the
diagonal, so the probabilities are honest within the noise of 506 driver-races;
the top bin leans overconfident (0.84 predicted, 0.71 observed).*

**LSTM** against exponential smoothing (weight 0.7, chosen on 2023–25): **+7.5%,
better in 22 of 23 races**. Smaller than the +12.5% against repeating the last
lap, and the fairer figure.

**Not built: strategy regret.** Time lost against the best strategy can only be
estimated in a simulator, and scoring the engine's choices in its own
free-air simulator would grade its own homework. It waits for the multi-car
simulator.

*Reproduce: `analysis/backtest_2026_season.py [full|no_safety_car|no_cliff|no_stop_penalty]`,
`analysis/strategy_baselines.py`, `analysis/podium_calibration.py`,
`analysis/phase_2026_lstm_perrace.py`.*

---

## 28. A multi-car simulator, and what traffic does to the stop count

The single-car engine prices a stop as pit-lane time only. `sim/multicar.py`
races the whole field lap by lap: a car closing within a minimum gap is held
unless it passes (likelier with more pace advantage, less likely at hard-to-pass
tracks), dirty air costs time, a stop rejoins into traffic, safety cars bunch
the field.

**Validated on replays first** (`analysis/multicar_replay.py`): real races with
the actual grid, strategies, retirements and neutralisations, and each car's
pace from its own free-air laps. Traffic settings fitted on 2023–25, judged on
2026, by mean error in finishing position:

| | 2023–25 (fitted) | **2026 (test)** |
|---|---|---|
| grid order | 2.38 | 2.22 |
| free air (the single-car assumption) | 1.93 | 1.43 |
| **with traffic** | **1.70** | **1.34** (better in 14 of 23) |

Two fitted settings sit at the edge of the searched grid; a wider search may do
better.

**Then the counterfactual** (`analysis/multicar_regret.py`): for every 2026
race, the walk-forward engine's best one-stop and two-stop plans, and every
classified driver replayed on each, with everyone else as they raced. The stop
count that finishes higher on average:

| 2026, 23 races | matches field |
|---|---|
| free-air engine | 16/23 |
| always one stop | 16/23 |
| **with traffic** | **18/23** |

It fixes five of the six over-stops (Montreal, Monza, Singapore, Mexico City,
São Paulo) and Zandvoort's under-stop; Austin stays wrong. It adds four misses
(Suzuka, Silverstone, Baku, Kuala Lumpur), each a near-tie of 0.04–0.21
places. The strategies actually raced cost 0.66 places on average against the
best of the three plans.

**This is hindsight, not a forecast.** It uses each car's true race pace, the
safety cars that happened, and every rival's real strategy. It shows that
traffic is the ingredient the single-car engine lacked; it does not yet show a
better pre-race call. That needs pre-race pace, sampled neutralisations and a
model of rival strategies, scored walk-forward.

---

## 29. A pre-race forecaster with traffic: the first to beat the baselines

*Corrected in §30: on clean team names it scores 17/23, and a properly scored
"field here last time" baseline scores 19/23, so the headline no longer holds.*

§28's traffic counterfactual ran on hindsight. `sim/multicar_forecast.py` makes
the same call from pre-race inputs only:

* **pace** from the qualifying grid plus the driver's and team's recent race
  pace (exponentially weighted, half-life 3 races), fitted on earlier races.
  Walk-forward pace error: 0.43 s/lap on 2026 against 0.87 for "all cars equal"
  and 0.59 for grid alone;
* **neutralisations** sampled from the walk-forward engine's per-track model;
* **rivals** one- or two-stopping in the share the field used at this circuit
  last time, on the engine's best plan for that count, pit laps jittered ±2;
* the call: the stop count that gains places on average across the field.

Designed and run on 2024–25 first, then scored on 2026 once
(`analysis/multicar_forecast_backtest.py`):

| matches field | 2024–25 (41 dry races) | **2026 (23)** |
|---|---|---|
| **multi-car forecaster** | **26** | **18** |
| free-air engine | 22 | 16 |
| always one stop | 24 | 16 |
| the field here last time | 24 | 16 |

On 2026 it fixes Montreal, Monza and Austin and gets five of the seven real
two-stop races; it still over-stops Singapore, Mexico City and São Paulo (the
last by 0.06 places), misses Zandvoort, and misses Abu Dhabi, a near-even
split. Where it disagrees with "always one stop" it is right five times and
wrong three; against the free-air engine, three and one. Two races in 23 is
not significant alone; it held in development and in the untouched season.


**Wired into pre-registration for 2027.** `analysis/preregister.py` now locks
the forecaster's stop count, calling `forecast_race`, the same function the
backtest scored. The refactor reproduces the backtest to the third decimal. The
single-car engine's call is locked beside it and scored too, so 2027 is a
head-to-head on races neither has seen. The pace history is re-measured after
every lap pull (`analysis/race_pace_offsets.py`, run by
`scripts/refresh_laps.ps1`), and each locked call records how far it reaches
(`pace_data_through`), so a stale history shows up in the file.

**Frozen for 2027 (tag `engine-2027`).** The model code, fitted traffic
settings and the bot itself are fixed at this tag; data and official stint
caps keep updating (each call records its cap and source). Every locked call records `frozen`: true while those files are
unchanged since the tag. A change during the season sets it false in every
call after it, so 2027's score can be read as the frozen engine's, or not.

---

## 30. The last two baselines, and two corrections they turned up

**Hierarchical wear baseline** (`analysis/wear_baseline_hierarchical.py`). Each
stint's wear rate = compound-and-era mean + track effect + track-by-compound
effect, both effects shrunk by how much data backs them (empirical Bayes). No
practice data, recency weighting or floor. Scored exactly like the engine,
walk-forward on 2026:

| 2026 wear error, s/lap | |
|---|---|
| engine | **0.043** |
| hierarchical regression | 0.048 |
| compound mean only | 0.051 |

The engine is better in 14 of 23 races, but the 95% bootstrap interval on the
gap (−0.006 to +0.016) includes zero. The engine's extra machinery is at
best a small gain over a plain hierarchical model.

**Grid-adjusted Elo** (`analysis/podium_calibration.py`). Each grid slot is
worth G rating points, both when predicting and when updating, so the rating
measures what a driver does beyond their grid slot. G chosen on 2024–25 (80
points per slot); there it ties the grid (102 of 144). On 2026: **42 of 69**
podium slots, against the grid's 41 and the model's 45. Plain Elo: 29.

**Correction 1: team names.** The weekly refresh runs on GitHub, which F1's
timing feed blocks, so FastF1 fell back to Ergast. Ergast names some teams
differently ("Red Bull", "RB F1 Team", "Alpine F1 Team"). In December it
re-pulled all of 2026 under those names, and some 2026 rows already had them.
Team form and the forecaster's team pace saw three teams restart from nothing.
Every pull now maps to that season's timing-feed names (`data/teams.py`), and
a test checks results and lap data agree on every driver's team (all 1,799
agree). On the clean data: podium model **45 of 69** (was 44), Brier 0.069, AUC
0.939 unchanged. The forecaster drops to **17/23**: Austin was a near-tie
(+0.05 places) and flipped.

**Correction 2: "the field here last time" was handicapped.** Where last year's
race here was wet, no dry stints were counted and the baseline called **zero
stops**, a guaranteed miss. Given the code's own no-information fallback (one
stop) instead, it scores **19/23** on 2026 and 25/41 on 2024–25. This was
found after seeing 2026; it strengthens the baseline against our own model.

| matches field | 2024–25 (41) | 2026 (23) |
|---|---|---|
| multi-car forecaster | **26** | 17 |
| the field here last time | 25 | **19** |
| always one stop | 24 | 16 |
| single-car engine | 22 | 16 |

Where the forecaster and "last time" disagree, the forecaster is right 6 times
of 11 on 2024–25 and 2 of 6 on 2026. **The pre-race forecaster does not beat
the simplest history-based call.** Traffic is still the ingredient the
single-car engine lacked (the §28 replay and counterfactual stand), but
forecasting it before the race does not yet add to what the circuit's own
history already says. The frozen 2027 bot locks three calls for every race:
the forecaster's, the single-car engine's, and "the field here last time"
(the same rule as here, checked to match all 23 of 2026). 2027 scores all
three on races none of them has seen.

**Freeze re-cut.** The team-name fix changed pipeline code, which the freeze
check covered, so `engine-2027` was moved to include it and the check narrowed
to the code that makes the calls (models, simulators, engine, podium model, the
bot, fitted settings). Data and the pipeline that pulls it stay outside it.

*Reproduce: `analysis/wear_baseline_hierarchical.py`, `analysis/podium_calibration.py`,
`analysis/multicar_forecast_backtest.py 2026`.*

---

## 31. Pit lap: the engine loses to the circuit's history

The review's last step-1 baseline. `analysis/pit_lap_baselines.py` scores the
first pit lap on 2026, walk-forward, against the field's median first stop
(laps 1–2 excluded as damage). Also on stops made under green flag only,
since the engine plans for a green race. Circuit baselines use the share of
race distance at earlier dry editions here, falling back to the all-race
median at a new circuit.

| 2026 first pit lap, mean error in laps | all stops | green only |
|---|---|---|
| single-car engine | 9.7 | 8.3 |
| the 2027 bot's plan (forecaster's stop count) | 11.0 | 9.6 |
| this circuit's last dry edition | **6.0** | 7.4 |
| this circuit's median over past editions | 6.2 | **6.8** |
| median over all past races | 6.9 | 7.1 |

The engine is better than circuit history in 10 of 23 races; the gap is +3.5
laps (95% bootstrap −0.6 to +7.9). It also loses to the plain all-race median.
The direction is consistent: **the engine stops 6.6 laps later than the field**
(4.7 on green-flag stops only), while the history baselines sit slightly
early. On 2024–25 the baselines alone score 5.7–6.2 laps.

A three-lap search grid can't explain errors this size. The likelier cause is
the one behind the over-stops: the single-car engine sees no rivals, so it
can't value the undercut (stopping first to gain track position) or the cost
of rejoining in traffic. Both push real stops earlier than the time-optimal
lap. Its time-versus-pit-lap curve is also flat near the optimum, so a small
modelling error moves the best lap a long way. The bot's plan is worse because
it takes the engine's plan for the stop count, and the late long first stint
(lap 41) dominates its misses.

This is recorded, not fixed: the engine is frozen for 2027, and the 2027 bot
locks pit laps from it. A position-based pit-lap choice in the multi-car
simulator (review #5), or the circuit history as a prior, is development work
for after the season.

*Reproduce: `analysis/pit_lap_baselines.py` (forecaster plans cached in
`analysis/figures/pit_lap_forecaster_plans_2026.csv`).*

---

## 32. Fixing the pit lap: the engine's plan, timed by the circuit's history

§31's fix, built before the 2027 freeze. Developed on 2024–25, scored once on
2026 (`analysis/pit_lap_fix_backtest.py`). Rule fixed in advance: the method
with the lowest 2024–25 first-stop error, among raceable plans, is adopted.

Three tries on development:

* **Multi-car choice** (race each of the engine's candidate plans with rivals
  stopping when the field usually does; keep the one finishing highest): 9.6
  laps, still +6.0 late. Traffic doesn't fix it: the simulator shares the
  engine's tyre model, and that model is what makes late stops look best.
* **Moving the engine's plan** to the circuit's usual first-stop lap: 5.8 laps,
  but the tyres stay the same, so 22 of 41 plans broke the engine's own
  tyre-life limits (a soft for 40 laps). Rejected; found before 2026 was
  looked at, and that test run was stopped unread.
* **Anchored**: from the engine's ranked plans for the called stop count, the
  one whose first stop is nearest the field's usual first stop here (ties to
  the engine's ranking). History decides *when*; the engine still picks the
  tyres for that timing, within its limits and any rule cap. 6.2 laps, bias −1.1.
  **Adopted.**

| 2026 first pit lap, mean error in laps | all stops | bias | green only |
|---|---|---|---|
| engine's plan (what the bot locked) | 11.0 | +8.0 | 9.6 |
| **anchored** | **6.0** | **+0.3** | 7.0 |
| circuit history alone (§31) | 6.2 | | 6.8 |
| multi-car choice | 11.0 | +8.0 | 9.9 |

Anchored minus engine: −5.1 laps (95% bootstrap −8.8 to −1.4), better in 16
of 23 races. The 2027 bot now locks the anchored plan and keeps the engine's
own plan beside it (`engine_plan`). The scorer records each plan's first-stop
error against the field, along with the history lap's, so 2027 measures this too.

The cause is still there: the engine's tyre model prefers late stops. This
corrects the output, not the model. Finding out why real teams stop earlier
(the undercut, graining, a wear model that isn't linear) is work for after
the season.

*Reproduce: `analysis/pit_lap_fix_backtest.py 2024|2025|2026 [--multicar]`;
run-1 files with the multi-car choice: `analysis/figures/pit_lap_fix_{2024,2025}_with_multicar.csv`.*

---

## 33. Why the engine stopped late: it didn't care which tyre went first

§32 corrected the pit lap the bot locks; this fixes the cause in the engine.

**The cause.** The engine prices a race as a sum of stints, and a sum doesn't
depend on order. "Soft to lap 20, then hard" and "hard to lap 38, then soft"
cost the same at Abu Dhabi to within 0.06 s over 58 laps; Malaysia's mirror
pair differed by 0.5 s, Australia's by 0.01 s. Which tyre went first, and with
it whether the stop came early or late, was decided by simulation noise. The
engine started on hards in 39% of its 2026 plans; the field did in 8%, and
started on mediums in 60–70% of cars every season.

**What breaks the tie, measured** (`models/start_effect.py`, fitted only on
races before the one being planned):

* **The start.** Against medium starters in the same race from the same grid
  area, beyond the compound's ordinary gap on laps 2–3: hard starters lose
  about 0.3 s on lap 1. Soft starters gained about 0.3 s up to 2025, and 1.5 s
  with 2026 included. The engine's lap data begins at lap 2, so it had never
  seen a standing start.
* **Safety-car timing.** 42% of safety cars and VSCs are deployed in the first
  quarter of a race; the hazard was constant per lap. A race-phase profile
  (about 1.9× in the first quarter) keeps each track's expected count and moves
  the timing.

Wear doesn't explain it: first stints wear 0.013 s/lap *slower* than the same
compound later in the race, which would favour a long first stint.

**Scored walk-forward** (`analysis/engine_start_backtest.py`). Rule fixed in
advance: adopt a version only if, on 2024–25, it improves starting-tyre match
and first-stop error without losing stop-count matches.

| | 2024–25 (41 dry) | | | **2026 (23)** | | |
|---|---|---|---|---|---|---|
| | stops | start tyre | first stop | stops | start tyre | first stop |
| engine as it was | 22 | 11 | 9.9 (+6.9) | 16 | 8 | 9.7 (+6.6) |
| + start effect | 23 | 18 | 8.6 (+2.9) | 16 | 11 | 7.3 (+2.1) |
| + safety-car timing | 23 | 14 | 8.4 (+2.1) | 16 | 11 | 8.1 (+3.3) |
| **+ both (adopted)** | **23** | **19** | **8.3 (+2.4)** | **16** | **11** | **7.4 (+1.7)** |

First-stop error in laps against the field's median first stop, bias in
brackets. The late bias falls from about seven laps to about two. It still
trails the circuit's own history (§31–32), so the bot keeps anchoring.

**Everything downstream, re-run on the fixed engine:**

| | 2024–25 | 2026 |
|---|---|---|
| multi-car forecaster, stop count | **27**/41 (was 26) | 18/23 (was 17) |
| the field here last time | 25/41 | **19**/23 |
| engine's plan for the called stop count, first-stop error | 8.1 (was 9.3) | 7.3 (was 11.0) |
| **anchored plan the bot locks** | 6.1 | **5.8** (bias +0.2; was 6.0) |

The forecaster now leads "last time" on development but still trails it by one
race on 2026, so §30's verdict stands: it has not shown it beats the
circuit's history.

*Reproduce: `analysis/engine_start_backtest.py 2024|2025|2026` (summary:
`... summary 2024 2025`), `analysis/multicar_forecast_backtest.py`,
`analysis/pit_lap_fix_backtest.py`.*

---

## 34. Parameter uncertainty: the engine was sure of wear rates it gets wrong

The simulator's only randomness was safety cars and lap noise; each compound's
wear rate was treated as exact. Before a race it is typically off by 0.05-0.06
s/lap (`analysis/wear_errors.py`, walk-forward, every race 2024-26).

**Measured.** Error = engine's pre-race rate against the race's median stint
slope. Part of that spread is noise in the race's own figure (a median of a
few stints, bootstrapped); the rest splits into a part every compound shares in
a race (the track surprised everyone) and a part per compound. Fitted on
2024-25 only (`models/wear_uncertainty.py`): **shared 0.056, own 0.026 s/lap**.
2026 alone gives 0.027 / 0.041, the same total size.

**Used.** Every simulated race now also draws how wrong the rates are, shared
by all plans like the safety cars. A rate error *d* costs *d* x tyre age per lap.

**Scored**: the engine's probability that its best one-stop beats its best
two-stop, against whether most of the field one-stopped. Rule fixed in
advance: switch on if, on 2024-25, it beats exact rates on Brier and log loss.

| | 2024-25 (38 races) | | **2026 (21)** | |
|---|---|---|---|---|
| | Brier | log loss | Brier | log loss |
| wear rates as exact | 0.393 | 1.345 | 0.346 | 1.297 |
| **with uncertainty (adopted)** | **0.249** | **0.718** | **0.268** | **0.794** |
| a fixed 60% one-stop (2024-25 rate) | 0.239 | 0.671 | 0.206 | |

Half and double the measured size were tried on development (0.285, 0.241):
the measured size is near the best, and larger helps only marginally.

**What it does and doesn't do.** It fixes overconfidence: the engine had been
giving 95%+ to calls it then got wrong. It doesn't make the engine's own
one-vs-two judgement informative: that still trails a fixed base rate, which
is why stop counts come from the multi-car forecaster (§29), not this number.
Plans barely move: re-running §32-33 and the forecaster, every count changes
by one or two races either way (forecaster 26/41 and 18/23; the anchored pit
plan 6.2 and 5.8 laps).

*Reproduce: `analysis/wear_errors.py <year>`, `analysis/wear_uncertainty.py 2024 2025`,
`analysis/wear_uncertainty_backtest.py <year>` (summary: `... summary 2024 2025`).*

---

## 35. Pitting under a safety car: built, checked, rejected

The engine raced every plan on fixed pit laps; a stop under a safety car was
cheaper only when a fixed lap happened to fall under one. `sim/adaptive.py`
adds the reaction: on a neutralised lap, a car whose next stop is still ahead
pits now if the cheaper stop saves more than the change in tyre time costs
(priced by the engine's own pace model; minimum stint and stint caps kept;
later stops unchanged).

**Policy check first.** In 2024-25, **11%** of the field's first stops were
taken under a SC/VSC. The policy as written pitted under one in **29%**: on its
own clock every cheap stop pays, but most of the field pits too, so the gain
over rivals is small. Only bringing a stop forward when it was planned at most
**2 laps** later reproduces the field (10.5%; 3 laps gives 12.8%). That window
was set on this check, not on the scores.

**Scored** (`analysis/adaptive_stops_backtest.py`; the engine's first stop is
its median over sampled races, as the field's median includes safety-car
stops). Rule fixed in advance: adopt if, on 2024-25, it improves first-stop
error without losing stop-count or starting-tyre matches.

| 2024-25 (41 dry races) | stops | start tyre | first stop | first stops under SC/VSC |
|---|---|---|---|---|
| field | | | | 11% |
| **fixed laps (kept)** | **24** | **17** | **7.9** (+2.1) | 7% |
| policy, no window | 24 | 19 | 7.8 (+2.7) | 29% |
| policy, 2-lap window | 23 | 15 | 8.1 (+1.5) | 12% |

**Rejected**; 2026 not spent. Made realistic, the reaction slightly worsens
every score, so the engine's remaining gap to the field isn't about reacting
to safety cars. The code stays (`StrategyEngine.use_adaptive_stops`, off).

*Reproduce: `analysis/adaptive_stops_backtest.py 2024|2025` (summary:
`... summary 2024 2025`).*

---

## 36. "Safety car out: pit now?" — scored on real decisions

§35 judged reacting to safety cars by the pre-race plan, which can't show it.
This asks the question where it is asked: at the moment a SC/VSC comes out.

**Data** (`analysis/sc_pit_decisions.py`). Every SC/VSC in a dry race after
lap 2 (red flags skipped), every running car's state from its last clean lap
(tyre, age, stops, laps left), and whether it pitted in the first two laps
under it: **348 decisions in 2024-25** (22 neutralisations), **525 in 2026**.

**The engine's call** (`sim/inrace.py:pit_now_margin`): the best plan that
pits this lap against the best that doesn't, over the same sampled races with
the neutralisation held for its typical length.

**Scored** (`analysis/sc_pit_score.py`, logistic models; 2024-25 by 5-fold
cross-validation grouped by race, then fitted on 2024-25 and 2026 scored once):

| log loss (lower is better) | 2024-25 | **2026** |
|---|---|---|
| base rate | 0.716 | 0.647 |
| safety car or VSC only | 0.638 | 0.574 |
| simple rule (SC/VSC, tyre age, laps left, stops) | 0.659 | **0.531** |
| engine margin and discount | 0.653 | 0.584 |
| **engine under VSC** (chosen on 2024-25) | **0.605** | 0.551 |

The simple rule first lacked the SC/VSC flag; the engine's apparent edge came
from it, so it was added (a stronger baseline). Six engine variants were tried
on 2024-25; the chosen one uses the engine only under a VSC because:

| share who pitted | engine says stay out | engine says pit |
|---|---|---|
| full safety car, 2024-25 / 2026 | 58% / 57% | 62% / 67% |
| **VSC**, 2024-25 / 2026 | **9% / 11%** | **39% / 33%** |

**Verdict.** Under a VSC the engine's tyre economics separate who pits, and that
held on 2026 (beats SC/VSC-only, 0.551 vs 0.574). Under a full safety car it
has no signal: cars pit ~60% whatever it says, because the field bunches and
pits together, so track position, not tyre time, decides, and a one-car model
can't see that. On 2026 the simple rule predicted teams best overall. Note the
target is what teams *did*, not what was best; whether following the engine
gains places is a separate test.

*Reproduce: `analysis/sc_pit_decisions.py <year>`, `analysis/sc_pit_score.py dev|test`.*

---

## 37. Does following the "pit now?" call gain places? No evidence

§36 scored whether the engine agrees with teams; this asks whether it's right.
For the §36 decisions by cars that finished (**793**), places gained from the
lap before the SC/VSC (FastF1 lap positions) to the finish. Within each
neutralisation, cars that did what the engine said against those that didn't;
averaged over neutralisations, 90% bootstrap interval over neutralisations
(`analysis/sc_pit_outcomes.py`).

| places gained by following the engine | 2024-25 | 2026 |
|---|---|---|
| all | +0.25 (-0.74 to +1.25) | -0.44 (-1.25 to +0.24) |
| full safety car | +0.05 (-1.07 to +1.13) | -1.46 (-3.62 to +0.81) |
| VSC | +0.54 (-1.21 to +2.37) | -0.27 (-1.09 to +0.39) |
| *reference: pitted vs stayed out* | -1.30 (-2.71 to +0.01) | +0.34 (-0.47 to +1.27) |

Every interval spans zero and the signs flip between periods: no measurable
benefit. With 19 and 28 neutralisations, an effect under about a place would
not show; and who pits isn't random (a car pits because its tyres are worn),
so this comparison is suggestive, not causal. **The pit-now call is not offered
as advice in the app.** What §36 established stands: under a VSC the engine's
tyre economics track what teams do.

---

## 38. Regret: what the engine's own plan would have cost a team

§28 measured the regret of the strategies teams raced. This scores the
engine's own pre-race recommendation the same way (`analysis/engine_regret.py`):
every finishing driver of a dry race is replayed in the multi-car simulator on
another plan while everyone else races as they did, under the neutralisations
that happened, at each car's real pace. The engine chose its plan from earlier
races only; the race it is judged on is the one that happened. Plans: what the
team raced; the engine's recommendation; the plan the bot records (§32); and
medium to hard on the circuit's usual first-stop lap.

| places vs what teams raced (+ = finishes further back) | 2024-25 (40 races, 717 driver-races) | **2026 (22 races, 389 driver-races)** |
|---|---|---|
| engine's recommendation | **-0.52** (-1.04 to +0.00) | **+0.72** (+0.03 to +1.50) |
| plan the bot records | -0.15 (-0.75 to +0.44) | +0.32 (-0.50 to +1.17) |
| medium to hard, usual lap | +0.95 (+0.32 to +1.62) | +1.11 (+0.18 to +2.03) |

90% bootstrap over races. Per-race medians agree (engine -0.50 and +0.42;
bot plan -0.12 and +0.34), so no single race decides it; the largest 2026 cost
is Kuala Lumpur (+7.8), a first visit the engine planned with no history there.

**Reading it.** On 2024-25 the engine's plan would have finished about half a
place *ahead* of what teams raced; on 2026, under new regulations and with
little data, about half a place *behind*. The plan the bot records, anchored
to the circuit's history, is level with the teams in both periods, and both
engine plans beat the simple medium-to-hard plan by 0.4-1.5 places.

**Caveat.** The simulator is the judge: nobody raced these plans. It is not the
engine grading itself (the replay uses each race's measured wear and real
pace, not the engine's pre-race model), but its traffic model is fitted, so
these are estimates.

*Reproduce: `analysis/engine_regret.py <year>`, `... summary 2024 2025 2026`.*

---

## 39. Why 2026 looked worse: not learning speed, but safety cars

§38 found the engine's plan ~0.5 places ahead of teams on 2024-25 and ~0.5
behind on 2026. The question was whether it learns a new regulation era too
slowly.

**No learning curve.** Errors by stage of season, 2026 against 2024-25: wear
error in 2026's first four races was 0.040 s/lap (2024-25: 0.034), and the
regret gap is as large at the end of 2026 (+0.56, rounds 17-24) as at the
start (+0.70, rounds 1-4). The era machinery (shrinkage toward the old era, unraced-track
rates) learns the tyres within a few races.

**The gap sits in races with a safety car or VSC.** Teams' actual strategies
contain their reactions to the neutralisations that happened; a pre-race plan
doesn't, so the replay favours teams there.

| engine vs teams, places | no SC/VSC | with SC/VSC |
|---|---|---|
| 2024-25 | **-0.83** (-1.33 to -0.33; 25 races) | +0.15 (16 races) |
| 2026 | (1 race) | +0.59 (22 races) |

22 of 2026's 23 dry races had one, so 2026 is almost all the hard case.
Letting the engine's plans react to the real neutralisations the way teams do
(`sim/adaptive.py`, 2-lap window, decided with the engine's own pre-race model):

| places vs teams | 2024-25 | 2026 |
|---|---|---|
| engine plan, fixed / reacting | -0.52 / **-0.56** | +0.72 / **+0.54** (-0.18 to +1.29) |
| bot's plan, fixed / reacting | -0.15 / -0.15 | +0.32 / **+0.15** (-0.63 to +0.96) |

The reaction moved the plan in only 5 of 22 races; teams often re-plan the whole
race under a safety car, which a 2-lap shift can't reproduce. So part of the
2026 gap is this measurement's built-in advantage for teams, and closing the
rest needs full in-race re-planning at each neutralisation.

*Reproduce: `analysis/engine_regret.py` (columns `engine_react`, `locked_react`).*

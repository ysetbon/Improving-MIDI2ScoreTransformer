# rules thread log

## 2026-12-04: halved note values, first two attempts (both rejected on dev)

**Problem (from `results/lead.md`).** On 18 of 30 dev phrases the baseline writes the phrase at the wrong scale: usually half the right note values (12 phrases at exactly 0.5x, one at 0.25x), once double (Chopin op. 40/1 p1, 2x), a few at in-between ratios. The model puts a bar line at only every other real bar line, so each of its bars holds two real bars. Checked not to be a setup artefact: the tokenizer round trip of the ground truth is clean (0-1% NoteDuration error), and greedy outputs are token-identical under `transformers` 4.30.2 / numpy 1.26 / Python 3.11 and 4.44.2 / numpy 2.5 / Python 3.12 (4 phrases compared, every stream).

**Tool.** `tools/rules/metric_level.py`: `rescale()` rewrites a token sequence at 2x (each bar split in two) or 0.5x (bars merged in pairs), keeping one output per input note; `log_likelihood()` scores a token sequence teacher-forced under the model.

**Attempt 1: let the model judge rescaled copies of its own output.** For each dev phrase, the greedy output, its 2x and its 0.5x version, scored by teacher-forced log-likelihood; keep the best. Result: the original wins on all 30 phrases, by 25 to 400 nats, including every phrase that needed 2x. 12 right, 13 wrong among the 25 phrases with a clean 0.5/1/2 ratio, i.e. no change from the baseline. Rejected (no change on dev, so no held-out run).

**Attempt 2: force the other scale for two bars, let the model finish, compare.** The first two bars of the 2x (or 0.5x) reading are given as a prefix to `model.generate`, the model writes the rest greedily, and the complete sequences are compared by log-likelihood. 7 dev phrases tried (5 needing a change, 2 not): the original won on all 7. Rejected.

**Conclusion.** The model has no usable preference between scales once it has chosen one, so the decision has to come from outside it.

**Next (running).** Learn the decision from data: 8-bar windows cut from ASAP training pieces (what correct notation looks like: tempo in seconds per quarter, bar length in seconds, note density) and from ASAP validation pieces, which the model never trained on (how often and how it halves). Fit a small rule that picks the reading that looks most like real notation, check it on ASAP validation, then once on dev.

Also fixed in passing: `tools/eval/run_model.py` now trims the output to one token per input note before scoring, as the paper's `run_eval.py` does. Correction: this was first logged as changing no dev number; it does. On 8 dev phrases the model marks a few padding positions as notes, so the corrected dev baseline is MeanER 6.52 (not 6.64); see `results/lead.md`.

## 2026-12-04: attempt 3, a notation prior (not a clear win on dev; no held-out run)

**Data.** 8-bar windows cut at ASAP's annotated downbeats (before the first repeat; every 16 bars; up to 3 per performance), the baseline run on each, and the true scale ratio measured (median of output/true durations, pitch-paired). Training split (the model has seen these pieces): 442 windows, one performance per piece; 345 at 1x, 58 at 0.5x, 12 at 2x. Validation split (pieces never trained on): 77 windows, up to 3 performances per piece; 52 at 1x, 12 at 0.5x, 5 at 2x. Script kept in the scratch area; its output is summarised in `tools/rules/metric_prior.json`.

**Rule.** `metric_level.prior_scale()`: the written reading, the doubled one and the halved one are each scored by a Gaussian kernel density (bandwidth 0.35 in standardised units) over two numbers measured on the true scores of the training windows: log seconds per quarter and log distinct onsets per quarter. The written reading is kept unless another beats it by more than a margin. Applied with `run_model.py --rule metric_level --margin M`.

**Choosing the features and margin (on ASAP, not on our test sets).** Five feature sets and four margins were compared on validation windows (counts are windows needing a change that were fixed, and right windows that were broken):

| Features | Margin | Validation fixed / broken | Training fixed / broken |
| --- | --- | --- | --- |
| spq | 0.5 | 8 of 17 / 9 of 52 | 24 of 70 / 108 of 345 |
| spq + note spacing | 0.5 | 10 / 5 | 11 / 61 |
| spq + density | 0.5 | 10 / 3 | 12 / 60 |
| spq + density | 1.0 | 9 / 0 | 3 / 27 |

On training windows every setting breaks more than it fixes. The likely reason: the model has learned those pieces' own notation, unusual tempi included, so the rule overrides memorised right answers. On unseen pieces it helps. spq + density was kept; margins 1.0 and 0.5 were both tried on dev.

**Dev result, paired against the corrected baseline (`baseline_trim`).**

| Margin | Phrases changed | MeanER won / lost | NoteDuration won / lost | NoteDuration mean difference | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 3 | 1 / 1 | 2 / 1 | -4.9 points (SE 3.5) | not a clear win |
| 0.5 | 6 | 2 / 3 | 4 / 2 | -9.0 points (SE 4.9) | not a clear win |

When the rule fires right, the fix is large: Bach BWV 812 p1 NoteDuration 95% to 10%, Chopin op. 28/4 p1 94% to 1%, Joplin p2 83% to 19%, Chopin op. 40/1 p1 (halved instead) 70% to 16%. It broke Grieg op. 12/1 p2 (38% to 61%, margin 0.5) and slightly worsened Schumann op. 15/1 p1 (71% to 75%, a 0.38x phrase it cannot fix by doubling). It fires on too few phrases (3 or 6 of the 13 that need it) to be a clear win on 30 phrases.

**Decision.** Not a clear win on dev at either margin, so no held-out run. The rule stays available behind `--rule metric_level` for a later, better-informed decision.

**What would make it fire more often and more safely (not tried yet):** a tempo estimate that does not depend on the model's own bar lines (for example a beat tracker on the performance), more ASAP windows (every performance, not one per piece), and features of the bar structure (where accents and long notes fall).


## 2026-12-04: attempt 3, version 2 (more data, clean windows only): better, still not a clear win on dev

**Data, clean only.** Windows every 8 bars before the first repeat, at most 8 per performance; a window is kept only if the performance has within 20% of the score's note count (wrong cuts, skipped or repeated passages and heavy ornamentation are dropped, not repaired). Prior: every ASAP training performance, 5,647 windows, 5,524 clean. Test of the rule: ASAP validation (16 pieces never trained on, 86 performances), 575 windows, 565 clean: 319 at 1x, 77 at 0.5x, 78 at 2x, 91 other.

**Choosing the setting (ASAP validation only).** 7 feature sets x 3 bandwidths x 4 margins compared by fixed minus broken. Best: spq + density, bandwidth 0.35, margin 0.5: fixes 91 of 155 windows at the wrong scale, breaks 20 of 319 right ones. Safer (bandwidth 0.5, margin 1.0): fixes 66, breaks 7. The new features (mean note length, share of short or long notes) did not beat spq + density. `tools/rules/metric_prior.json` is now version 2 (5,524 points).

**Dev, paired against `baseline_trim`** (`run_model.py --rule metric_level --margin 0.5`, name `metric_v2`):

| Error | Won / lost / tied | Mean difference | Verdict |
| --- | --- | --- | --- |
| MUSTER MeanER | 3 / 4 / 23 | +0.12 (SE 0.12) | no clear difference |
| ScoreSim NoteDuration | 5 / 3 / 22 | -9.6 points (SE 5.6) | no clear difference |

Fixed: Bach BWV 812 p1 95% to 10%, Chopin op. 28/4 p1 94% to 1%, Chopin op. 40/1 p1 70% to 16%, Joplin p2 83% to 19%, Tchaikovsky June p1 83% to 16%. Broken: Grieg op. 12/1 p1 14% to 62% and p2 38% to 61% (a slow piece really written in long notes). Schumann op. 15/1 p1 slightly worse (a 0.38x phrase that doubling cannot fix).

**Implementation gap found.** The prior chose to rescale 12 phrases, but `rescale()` refused 4: Chopin op. 28/4 p2 and Scarlatti K. 9 p2 (both would be fixed), Tchaikovsky June p2, Schumann op. 15/1 p2. Causes: notes that restart at offset 0 late in a bar without a bar-line token (the model's own quirk), and a bar whose first half would be empty. Making `rescale()` handle these is the next step for this rule; it is a code gap, not a setting to tune.

**Decision.** Not a clear win on dev, so no held-out run.

## 2026-12-04: attempt 3, version 3: rescale() gaps fixed; CLEAR WIN on dev, candidate for held-out

**Change (code only; prior, bandwidth 0.35 and margin 0.5 unchanged from version 2).** `rescale()` now (a) treats a drop of half a bar or more in the model's offsets as the start of a bar of the same length (the model sometimes restarts a bar without writing the bar-line token), (b) lets the bar before absorb an empty first half, and (c) allows the last bar to be longer than the token grid allows, since its length is never written. It refuses 1 of the 12 phrases the prior picks on dev (Scarlatti K. 9 p2, a mid-phrase bar would be too long), against 4 before. The double-then-halve round trip still returns the original tokens on 8 dev phrases (unchanged).

**Dev, paired against `baseline_trim`** (`run_model.py --rule metric_level --margin 0.5`, name `metric_v3`):

| Error | Won / lost / tied | Mean difference | Verdict |
| --- | --- | --- | --- |
| MUSTER MeanER | 4 / 5 / 21 | +0.14 (SE 0.13) | no clear difference |
| ScoreSim NoteDuration | 8 / 3 / 19 | -13.2 points (SE 6.2) | clear win |

Mean NoteDuration 56.06% to 42.85%. Overall verdict from `compare.py`: CLEAR WIN.

**Next.** One held-out run, on the laptop (`LAPTOP_TASKS.md`, step 5): the held-out baseline first, then this candidate, then `compare.py`, which prints only totals.

## 2026-12-05: version 3 on held-out (one run, laptop): CLEAR WIN, kept

Run once on the laptop (`LAPTOP_TASKS.md` step 5; WSL Ubuntu 24.04). Totals only, as printed by `compare.py --set heldout baseline metric_v3`:

| Error | Won / lost / tied | Mean (baseline, metric_v3) | Mean difference | Verdict |
| --- | --- | --- | --- | --- |
| MUSTER MeanER | 2 / 3 / 22 | 6.090, 6.149 | +0.059 (SE 0.048) | no clear difference |
| ScoreSim NoteDuration | 6 / 0 / 21 | 61.674, 48.836 | -12.838 points (SE 5.168) | clear win |

No failed phrases either side. Overall verdict: **CLEAR WIN**. Same direction and size as on dev (-13.2 NoteDuration), and MeanER unchanged, as expected (MUSTER is scale-invariant).

**Kept.** From now on the baseline is the released checkpoint followed by this rule (`--rule metric_level --margin 0.5`); see `results/lead.md`. Prior, bandwidth and margin are frozen; no further held-out runs of this rule.

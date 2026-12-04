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


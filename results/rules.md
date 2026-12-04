# rules thread log

## 2026-12-04: halved note values, first two attempts (both rejected on dev)

**Problem (from `results/lead.md`).** On 18 of 30 dev phrases the baseline writes the phrase at the wrong scale: usually half the right note values (12 phrases at exactly 0.5x, one at 0.25x), once double (Chopin op. 40/1 p1, 2x), a few at in-between ratios. The model puts a bar line at only every other real bar line, so each of its bars holds two real bars. Checked not to be a setup artefact: the tokenizer round trip of the ground truth is clean (0-1% NoteDuration error), and greedy outputs are token-identical under `transformers` 4.30.2 / numpy 1.26 / Python 3.11 and 4.44.2 / numpy 2.5 / Python 3.12 (4 phrases compared, every stream).

**Tool.** `tools/rules/metric_level.py`: `rescale()` rewrites a token sequence at 2x (each bar split in two) or 0.5x (bars merged in pairs), keeping one output per input note; `log_likelihood()` scores a token sequence teacher-forced under the model.

**Attempt 1: let the model judge rescaled copies of its own output.** For each dev phrase, the greedy output, its 2x and its 0.5x version, scored by teacher-forced log-likelihood; keep the best. Result: the original wins on all 30 phrases, by 25 to 400 nats, including every phrase that needed 2x. 12 right, 13 wrong among the 25 phrases with a clean 0.5/1/2 ratio, i.e. no change from the baseline. Rejected (no change on dev, so no held-out run).

**Attempt 2: force the other scale for two bars, let the model finish, compare.** The first two bars of the 2x (or 0.5x) reading are given as a prefix to `model.generate`, the model writes the rest greedily, and the complete sequences are compared by log-likelihood. 7 dev phrases tried (5 needing a change, 2 not): the original won on all 7. Rejected.

**Conclusion.** The model has no usable preference between scales once it has chosen one, so the decision has to come from outside it.

**Next (running).** Learn the decision from data: 8-bar windows cut from ASAP training pieces (what correct notation looks like: tempo in seconds per quarter, bar length in seconds, note density) and from ASAP validation pieces, which the model never trained on (how often and how it halves). Fit a small rule that picks the reading that looks most like real notation, check it on ASAP validation, then once on dev.

Also fixed in passing: `tools/eval/run_model.py` now trims the output to one token per input note before scoring, as the paper's `run_eval.py` does. This changes no dev number: padding positions were never marked as notes.

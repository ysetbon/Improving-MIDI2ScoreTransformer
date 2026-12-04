# lead thread log

## 2026-12-04: dev baseline

**What.** Beyer & Dai's released checkpoint (`MIDI2ScoreTF.ckpt`, release v0.0.1, SHA-256 `7b8ec6e3…`) scored on the 30 accepted dev phrases with the paper's own `eval` (MUSTER and ScoreSimilarity), transcribed as the paper's `run_eval.py` does: chunk 512, overlap 64, greedy, seed 42.

**Command (cloud container, CPU, Python 3.12).**

```
python3 evaluate.py --sets dev --name baseline
```

**Result (dev, 30 phrases, 0 failed, 5 minutes on 4 CPU cores).** Corrected on 2026-12-04: the first run passed the model's padded 512-token output to the scorer, and on 8 phrases the model marks a few padding positions as notes, which counted as extra notes. `run_model.py` now trims to one output per input note, as the paper's `run_eval.py` does; the numbers below are from that run (MeanER was 6.64 before, NoteInsertion 3.41, ExtraRate 3.38).

| MUSTER (%) | PitchER | MissRate | ExtraRate | OnsetER | OffsetER | MeanER |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.39 | 2.72 | 2.94 | 7.20 | 19.37 | 6.52 |

| ScoreSim (%) | NoteDeletion | NoteInsertion | NoteDuration | StaffAssignment | StemDirection | NoteSpelling |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 4.54 | 3.11 | 56.06 | 7.45 | 46.23 (23 phrases) | 0.91 |

**First finding: halved note values.** NoteDuration is bimodal: under 18% on 10 phrases, over 50% on 18. On the high ones the model writes the phrase at half the right note values throughout (Bach BWV 816 gavotte: quarters written as eighths; Chopin op. 28/4: eighth chords as sixteenths). MUSTER cannot see this: it rescales time before comparing, so the same phrases score low on MeanER (Chopin op. 28/4 p1: MeanER under 1%, NoteDuration 94%). It is not caused by the phrases being short: on the paper's full ASAP test pieces the same metric is also bimodal (40 of 59 performances over 50%, 9 under 20%; see below). It is the largest error on dev and a first target for the errors thread.

**Consequence for scoring.** `tools/eval/compare.py` now judges a fix on both MeanER and NoteDuration: a clear win on at least one, a clear loss on neither. With MeanER alone, a fix for the halved note values would score as no change.

**StemDirection.** Averaged over the 23 phrases whose score marks stems; the Humdrum conversions of the other 7 have none, so every stem there would count as wrong. Even with stems, part of this error is notation style, so it is not used to judge fixes.

**Held-out.** Not run yet: it needs the laptop (WSL for MUSTER).

## 2026-12-04: paper reproduction on its ASAP test split

**What.** The paper's own `evaluation/run_eval.py` logic on its test split (ASAP, Beyer's fork at commit `8cba199`, ACPAS metadata, the paper's `TEST_PIECE_IDS`): 59 performances of 14 pieces. Run step for step with three changes that do not touch the numbers: the checkpoint's config class is allow-listed for PyTorch 2.6+, model outputs are saved per batch so a restart resumes, and scoring uses 2 worker processes instead of 16 (16 ran the 15 GB container out of memory). Script: the scratch copy of `run_paper_eval2.py`, not committed. CPU, Python 3.12, `transformers==4.44.2`, about 1 h 15 min.

**Result (mean over 59 performances, as `run_eval.py` averages).**

| MUSTER (%) | PitchER | MissRate | ExtraRate | OnsetER | OffsetER | MeanER |
| --- | --- | --- | --- | --- | --- | --- |
| reproduction | 3.15 | 7.59 | 6.51 | 14.70 | 23.63 | 11.11 |

| ScoreSim (%) | NoteDeletion | NoteInsertion | NoteDuration | StaffAssignment | StemDirection | NoteSpelling | GraceF1 | StaccatoF1 | TrillF1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reproduction | 12.32 | 8.69 | 56.02 | 6.63 | 25.15 | 8.89 | 26.83 | 15.97 | 49.72 |

**Not yet checked against the paper.** The paper's tables could not be read from the cloud container (arxiv.org is blocked). Next step: compare these numbers with the paper's Table 3 and 4.

**Note.** NoteDuration on full pieces is 56%, the same as on the dev phrases, and per performance it is mostly over 50%. So the halved note values are a property of the model (or of how ScoreSim counts durations), not of short phrases.

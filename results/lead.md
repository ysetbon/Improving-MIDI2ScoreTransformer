# lead thread log

## 2026-12-04: dev baseline

**What.** Beyer & Dai's released checkpoint (`MIDI2ScoreTF.ckpt`, release v0.0.1, SHA-256 `7b8ec6e3…`) scored on the 30 accepted dev phrases with the paper's own `eval` (MUSTER and ScoreSimilarity), transcribed as the paper's `run_eval.py` does: chunk 512, overlap 64, greedy, seed 42.

**Command (cloud container, CPU, Python 3.12).**

```
python3 evaluate.py --sets dev --name baseline
```

**Result (dev, 30 phrases, 0 failed, 5 minutes on 4 CPU cores).**

| MUSTER (%) | PitchER | MissRate | ExtraRate | OnsetER | OffsetER | MeanER |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.39 | 2.73 | 3.38 | 7.24 | 19.46 | 6.64 |

| ScoreSim (%) | NoteDeletion | NoteInsertion | NoteDuration | StaffAssignment | StemDirection | NoteSpelling |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 4.53 | 3.41 | 56.06 | 7.45 | 46.25 (23 phrases) | 0.91 |

**First finding: halved note values.** NoteDuration is bimodal: under 18% on 10 phrases, over 50% on 18. On the high ones the model writes the phrase at half the right note values throughout (Bach BWV 816 gavotte: quarters written as eighths; Chopin op. 28/4: eighth chords as sixteenths). MUSTER cannot see this: it rescales time before comparing, so the same phrases score low on MeanER (Chopin op. 28/4 p1: MeanER 0.86, NoteDuration 94%). A short phrase gives the model little context to pick the notated beat level. This is the largest error on dev and a first target for the errors thread.

**Consequence for scoring.** `tools/eval/compare.py` now judges a fix on both MeanER and NoteDuration: a clear win on at least one, a clear loss on neither. With MeanER alone, a fix for the halved note values would score as no change.

**StemDirection.** Averaged over the 23 phrases whose score marks stems; the Humdrum conversions of the other 7 have none, so every stem there would count as wrong. Even with stems, part of this error is notation style, so it is not used to judge fixes.

**Held-out.** Not run yet: it needs the laptop (WSL for MUSTER).

**Paper reproduction.** In progress: the paper's own evaluation on its ASAP test split (59 performances), to check this setup matches theirs. The paper's table could not be read from the cloud (arxiv.org is blocked here).

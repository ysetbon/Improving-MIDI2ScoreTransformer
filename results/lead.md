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

## 2026-12-05: new baseline = released checkpoint + metric-level rule v3

The metric-level rule (`results/rules.md`, version 3) won on held-out by a clear margin (NoteDuration -12.8 points, SE 5.2; MeanER no clear difference), so it is kept. The baseline every later candidate is compared against is now the released checkpoint with `--rule metric_level --margin 0.5`, evaluation name `metric_v3`:

| Set | MeanER | NoteDuration |
| --- | --- | --- |
| dev (30) | 6.66 | 42.85 |
| held-out (27) | 6.15 | 48.84 |

A candidate that changes the weights (the train thread) is scored with the same rule on top, so the only difference from the baseline is the weights: `python evaluate.py --name <cand> --checkpoint <ckpt> --rule metric_level --margin 0.5`, then `compare.py --set <set> metric_v3 <cand>`.

**ft01** (`results/train.md`) was compared against the old baseline (no rule) and was not a clear win on held-out, so it is not kept and is not re-run against the new baseline (no second held-out run for a candidate).

**Training data, state on 2026-12-05 (laptop):** ASAP train, 822 of 822 performances chunked (176 pieces); our clean phrases, 534 from 190 pieces (63,597 performance notes), 265 left out by the cleanliness bar. Enough to fine-tune (ft01 trained 2,000 steps and moved dev clearly); ft02 grows our phrases about 4x with the stricter filter.

## 2026-12-05: ft02 not kept; held-out grows to 83 phrases (pooled); round 3

**ft02.** Not kept (`results/train.md`): clear win on dev, not on held-out. Its verdict is final.

**Why the dev gain did not carry over: not (only) the small held-out set.** On MeanER, held-out measured ft02 at -0.17 with a standard error of 0.25, so a real gain of 1 point would have shown as a clear win there. Dev said -1.63 (SE 0.47), and all three dev checkpoints said -1.5 to -1.8, so picking among three is not the cause either. The two numbers differ by about 2.7 combined standard errors. The likelier reason is that the paired standard error treats phrases as independent while they come in pairs from the same piece, so both sets really hold about 15 independent pieces, and a fine-tune's effect varies a lot from piece to piece. More pieces is the cure, which is what the new set adds (39 pieces). On NoteDuration (SE about 5.6) the small set is a real limit.

**Decision a: the 56 accepted heldout2 phrases join held-out, pooled.** From now on a held-out run means scoring both `data/heldout/` (27 phrases, 15 pieces) and `data/_heldout2/heldout/` (56 phrases, 39 pieces: Debussy 27 phrases, Bartok 19, Dvorak 10), and the verdict is the pooled paired comparison over all 83 (`compare.py --data data --data data/_heldout2`, which prints each part for the record and then the pool). The files stay in two roots so that the old 27 remain comparable with earlier rounds and so that a gain confined to one part (heldout2 is Debussy-heavy; the 27 are Baroque to Romantic) can be seen. Same clear-win rule as before. Decided before any model has run on the new phrases.

The set is frozen at whatever is accepted when the laptop records it (round 3, step 3): the user may first check the 49 unchecked phrases, never after. The decisions file goes in `results/checks_heldout2.json`. The 60 heldout2 pieces are test pieces (`data/test_pieces.txt`, set `heldout2`) for every later training manifest.

**Decision b: only the two reference versions are scored on heldout2.** `baseline` (the released checkpoint, which the project has to beat) and `metric_v3` (the current kept version and the reference for every candidate) each get one run on heldout2, totals only. Those runs are their one run on the new set. ft01 and ft02 are **not** scored on it: each already had its one held-out run and lost, and a run on new phrases would be a second chance, which the one-run rule exists to prevent. Their result is "not kept", and the question they leave (does fine-tuning help on unseen pieces?) is answered by the next fine-tune candidate, which gets its one run on the pooled 83. Saves about 3 hours of laptop time.

metric_v3 against baseline on heldout2 and on the pool is a confirmation of the kept rule, recorded as such. It stays kept unless it is a clear loss on the pool; in that case the lead reviews it on dev before anything else is compared against it.

**Decision c: merge PR #5.** Code (`make_heldout_manifest.py`, review page), `data/train_manifest_v2.json` and the logs; nothing under `data/` that may not be committed. The round-3 branch is built on it.

**Protocol for the next fine-tune.** Whatever its one change is, its checkpoint is the one with the lowest validation loss, fixed before training, instead of the best of three on dev, so its dev number stays an honest estimate. This is not a reason to re-run ft02 at step 800: that would be ft02 again.

## 2026-12-05: Phrase Aligner, a page for the user's own phrases (no model yet)

Asked for by the user, outside the improvement loop: a local page (`python aligner.py`, `tools/app/`) to line a MIDI performance of their own up with its bar lines before it becomes a score. It touches no test set and no model. Details in `tools/README.md`.

**Checked (cloud container).** `python -m tools.tests.aligner_app_check` passes (serve, save, reopen, refused names and cross-site requests). In a headless browser against the running server: every command on the built-in example, the check list, hands, legato, loop bounds, save through the server and reopen after a reload. The exported MIDI was parsed back by the page (86 of 86 notes, same pitches, times equal to under 0.01 ms) and read by mido (type 1, 4/4, one tempo per beat, hands as two tracks, every note-on on the 1/16 grid).

**Not checked.** Sound, tapping beats and a real MIDI keyboard recording (the test browser has no audio; the only files opened were the example and the page's own export). MuseScore's import of the exported file has not been tried.

**For the model later.** Each saved phrase keeps `performance.mid` untouched next to the bar lines, time signature and hands in `session.json`. Whether the model should read the performance as played (what it was trained on) with those as hints, or the aligned notes, is to be tested on dev before it is wired in. Saved phrases that the user corrects are candidate training pairs, never from a test piece.

## 2026-12-06: DuET (Zeng & Wang 2026) on dev: bar lines for the Phrase Aligner, and paper metrics

**What.** DuET (arXiv 2610.21467; code github.com/wei-zeng98/DuET at commit `ba5a214`, MIT; weights `Wayne42/DuET` from Hugging Face, `duet-epoch83-v1`, SHA-256 `89e07104…`, CC BY-NC 4.0) against Beyer & Dai's checkpoint, two ways: as the Phrase Aligner's auto-align (are its bar lines in the right places?) and as a transcriber scored with the paper's metrics. Dev only (30 accepted phrases). No held-out run: that is a lead decision, and the overlap check below argues against one.

**Setup (laptop, WSL Ubuntu 24.04).** DuET in its own virtualenv `~/.venvs/duet`: Python 3.12.3, torch 2.11.0+cu128 (RTX 5050, CUDA), numpy 2.5.5, `pip install ".[test]"` in `../DuET`. Beyer unchanged in `~/.venvs/midi2score-model` (torch 2.15.0+cpu, transformers 4.44.2). New scripts: `tools/eval/run_duet.py`, `tools/eval/barlines.py`; `run_model.py` is unchanged (both import helpers from it).

### Overlap with DuET's training data: most of our test pieces are in it

The DuET paper trains on (n)ASAP, Gangqinpu (18,787 pairs from gangqinpu.com, real audio through Transkun v2; pop 8,353, classical 3,064) and PERiScoPe (ASAP + ATEPP + about 28k web-collected performances transcribed with Transkun v2, the same route as our phrases). The splits were made by piece, but held out only ASAP's test pieces (Beyer's) and Gangqinpu's own test groups. None of our pieces is in ASAP.

- **PERiScoPe** (public): `v1.0/metadata_v1.0.csv` (SHA-256 `8d5f606a…`, 46,473 rows, 38,077 with an aligned score; v1.0 is the version the SyMuPe paper used; the DuET paper does not say which). Searched for every dev and held-out piece by composer folder and title.
- **Gangqinpu**: gated (sign-in and licence acceptance needed). Not checked. Titles are mostly Chinese; popular classical pieces are likely there.

| dev piece | in PERiScoPe v1.0 (performances, with aligned score) |
| --- | --- |
| Bach BWV 816 Gavotte | yes (16, 16) |
| Mozart K. 545/1, K. 333/1 | yes (26, 26), (11, 11) |
| Chopin Op. 9/2, Op. 28/4 | yes (88, 88), (151, 151) |
| Schumann Op. 15/1, Grieg Op. 12/1, Tchaikovsky June | yes (81, 81), (19, 19), (56, 56) |
| Debussy Clair de lune, Joplin Maple Leaf Rag | yes (156, 156), (26, 26) |
| Bach BWV 812 Sarabande, Chopin Op. 7/1, Op. 40/1 | performances only, no aligned score (8, 0), (10, 0), (20, 0) |
| Scarlatti K. 1, K. 9 | not found |

Held-out: 14 of 15 pieces are in PERiScoPe with aligned scores (all but Scarlatti K. 87). Heldout2: every Debussy work there and Bartók Op. 6 Nos. 1-2 have aligned scores; Dvořák Op. 8 has performances only.

**Consequence.** By the rule in the brief, DuET's numbers on the 10 dev pieces with aligned scores do not count. The 3 "performances only" pieces could not have been training pairs from PERiScoPe, but Gangqinpu is unchecked. Only Scarlatti K. 1 and K. 9 (4 phrases) are absent from what could be checked. A DuET held-out run would measure mostly memorised pieces; recommended: no held-out run of DuET.

### Step 1: bar lines (`barlines.py`)

**Command.** `run_duet.py` first (DuET outputs), then `OMP_NUM_THREADS=4 ~/.venvs/midi2score-model/bin/python tools/eval/barlines.py --set dev`. Beyer greedy, seed 42, as `run_model.py`; rule = `metric_level --margin 0.5`. Each bar line is a performance time: truth from `alignment.csv` (the earliest matched non-grace notes of each bar, earliest performance onset); Beyer from notes whose downbeat token is > 0; DuET from its notes' bars (`notes.json` + `score.npz`, same rule as the truth); "DuET frames" from local maxima of `p_downbeat` >= 0.5 in `frames.csv` (threshold set once, not tuned). Interior bar lines only (the opening one is the same for all). One-to-one matching within the tolerance.

**Failure on the way.** The first run used all 16 CPU threads and took about 3 minutes per phrase (thread oversubscription); with `OMP_NUM_THREADS=4` about 4 s per phrase. Killed and rerun; results are from the rerun.

**Result (dev, 30 phrases, 187 interior bar lines).**

| model | hit within 70 ms | within 100 ms | extra bar lines | phrases all right | bar-count ratio <0.7 / 0.7-1.4 / >1.4 |
| --- | --- | --- | --- | --- | --- |
| beyer | 48.7% | 49.7% | 86 | 3 | 12 / 12 / 6 |
| beyer + rule | 59.4% | 60.4% | 105 | 5 | 5 / 16 / 9 |
| duet (notes) | **89.3%** | 89.3% | **54** | **16** | 1 / 23 / 6 |
| duet (downbeat curve) | 80.2% | 83.4% | 64 | 11 | 0 / 27 / 3 |

By overlap group (70 ms; hit, extras):

| group | phrases | beyer | beyer + rule | duet | duet frames |
| --- | --- | --- | --- | --- | --- |
| not in PERiScoPe (Scarlatti) | 4 | 7/21, +21 | 7/21, +21 | 21/21, +24 | 18/21, +25 |
| performances only (BWV 812, Op. 7/1, Op. 40/1) | 6 | 8/35, +26 | 7/35, +24 | 24/35, +10 | 28/35, +10 |
| with aligned score (10 pieces) | 20 | 76/131, +39 | 97/131, +60 | 122/131, +20 | 104/131, +29 |

**Reading.** DuET puts bar lines in the right place far more often than Beyer, also on the pieces it cannot have trained on as pairs. It nearly never halves: one phrase with ratio under 0.7 (Bach BWV 816 gavotte p1, 0.44) against 12 for Beyer (5 with the rule). Its remaining error is the other way: on 6 phrases it writes bars of half length (ratio about 2: both Scarlatti sonatas, gavotte p2, Debussy p2), so every true bar line is found and one extra sits in the middle of each bar. In the Phrase Aligner that is one press of "halve the beats". DuET's note bars and its own downbeat curve agree on most phrases (the column in the script's table); the curve alone is worse than the notes.

### Step 2: paper metrics (`run_duet.py`, `compare.py`)

**Command.** `python3 tools/eval/run_duet.py --set dev` (in WSL). Transcription about 1.5-2 s per phrase on the GPU, 0 failures. The scored file is DuET's raw metric MusicXML (`duet.export.write_musicxml`, which the paper scored), not the readable `score.musicxml`. It is scored with the two functions Beyer's `utils.eval` calls (`score_similarity_normalized(est, gt, full=False)`, `muster(est, gt)`), without Beyer's `postprocess_score` (that tidies Beyer's own detokenized output). Note: the raw writer spells every pitch with sharps (not a prediction) and writes no stems, so DuET's NoteSpelling (21.8%) and StemDirection (59.2%) mean nothing.

| MUSTER (%) | PitchER | MissRate | ExtraRate | OnsetER | OffsetER | MeanER |
| --- | --- | --- | --- | --- | --- | --- |
| duet | 0.30 | 1.65 | 4.35 | 2.30 | 8.32 | 3.39 |

| ScoreSim (%) | NoteDeletion | NoteInsertion | NoteDuration | StaffAssignment |
| --- | --- | --- | --- | --- |
| duet | 2.99 | 4.43 | 23.13 | 5.25 |

`compare.py --set dev baseline duet`: MeanER 26 won / 4 lost, -3.14 (SE 0.65), clear win; NoteDuration 24 / 6, -32.93 (SE 8.84), clear win. CLEAR WIN.
`compare.py --set dev metric_v3 duet`: MeanER 26 / 4, -3.28 (SE 0.67), clear win; NoteDuration 23 / 6 / 1 tied, -19.72 (SE 7.86), clear win. CLEAR WIN.

By overlap group, DuET minus metric_v3 (not a verdict: the groups are tiny):

| group | phrases | MeanER (metric_v3, duet) | NoteDuration (metric_v3, duet) |
| --- | --- | --- | --- |
| not in PERiScoPe (Scarlatti) | 4 | 9.26, 5.46 (duet wins 3/4) | 35.3, 61.7 (duet wins 1/4) |
| performances only | 6 | 5.43, 3.88 (4/6) | 37.4, 7.6 (6/6) |
| with aligned score | 20 | 6.52, 2.82 (19/20) | 46.0, 20.1 (16/20) |

NoteDuration is still bimodal for DuET (23 phrases under 20%, 7 over 50%), so it reduces the wrong-scale problem but does not remove it; on the 4 Scarlatti phrases, the only ones it surely never trained on, it is worse than metric_v3 (it writes them at doubled bar count). One phrase scores exactly 0.00 on both errors (Grieg Op. 12/1 p1, a piece in its training data).

### Decision (lead, dev only)

- **Phrase Aligner auto-align: DuET.** Bar lines right 89% of the time against 49-59% for Beyer, and still clearly better on the pieces it cannot have trained on. Its usual error (bars half as long) is the one the page already fixes with one button. Licence: weights CC BY-NC 4.0, fine for this non-commercial project; the code would call it from its own virtualenv, as here.
- **Transcription reference: not on our test sets as they stand.** Its dev win is real in size but mostly on pieces it has seen. It is not a candidate for the improvement loop (it is a different model, not one change to ours) and gets no held-out run. A fair comparison needs test pieces absent from PERiScoPe and from Gangqinpu (the latter needs access to its gated metadata).

## 2026-12-06: DuET wired into the Phrase Aligner (bar lines)

The user said yes to the decision above. What was built:

- `tools/app/duet_bars.py`, run in DuET's virtualenv: transcribes one MIDI file and turns DuET's score into what the page holds: one time signature (the most common one DuET wrote), the time of every beat, and which beat starts bar 1. Each score position with notes gets the earliest performance onset among its non-grace notes; beats with no note are placed in proportion between neighbours in score time. A short first bar is a pickup.
- `tools/app/server.py`: `POST /api/duet` runs it, one phrase at a time. DuET is found automatically (`~/.venvs/duet`, or on Windows the same inside the default WSL distribution); `--duet "COMMAND"` or `--duet off` override. `/api/info` reports `duet`: checking, ready or off. Still standard library only; without DuET nothing changes.
- `tools/app/index.html`: a "Bar lines from DuET" button in step 1. Every MIDI file opened is sent to DuET at once, and its answer replaces the page's beats unless the user has changed them meanwhile. Start over reuses the answer. The page now also holds 2/2, 3/8, 9/8, 12/8, 6/4, 3/2 and 5/4, which DuET writes (12/8 and 9/8 on dev); the old indices 0 to 3 are unchanged, so saved sessions still open.

Checks (dev only, nothing on held-out):

- Grid check: bar lines taken from the page's grid (every `num`-th beat from bar 1), from the cached dev outputs of the run above, against the true bar lines: 168/187 within 70 ms (89.8%), +66 extra, 16/30 phrases all right. DuET's own note-based bar lines gave 167/187 and +54, so the grid keeps the accuracy. The extra bar lines are the known half-length bars (Scarlatti, BWV 816 p2, Debussy p2).
- `python -m tools.tests.aligner_app_check`: passes. New checks: DuET off gives 503 and writes nothing; a stand-in DuET's reply passes through, a failing one is reported (502), non-MIDI is refused, other sites are refused, and the temporary MIDI file is removed.
- Real run through the server on Windows (DuET in WSL Ubuntu-24.04, CUDA): found in 3.3 s, one phrase in 11.6 s including the model load.
- In the page (built-in browser, test data folder in the scratchpad):
  - chopin_op28n4_p1: 4/4, pickup kept, all 8 bar lines within 0 to 1 ms of the truth.
  - chopin_op28n4_p1 then Auto-align: 207/207 starts on the grid, 207/207 exact lengths.
  - chopin_op9n2_p1: 12/8, all 4 within 1 ms; after Auto-align the exported MIDI carries 12/8.
  - The same Chopin prelude sent as notes only (no file, so no pedal): bar lines unchanged, some inner beats moved by up to 192 ms. The page therefore sends the original file whenever it has one.

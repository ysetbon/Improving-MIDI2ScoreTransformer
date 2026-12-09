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

## 2026-12-09: DuET against Beyer's checkpoint: tools written and tested, dev run still to do

**Asked.** Is DuET (Zeng & Wang 2026, <https://github.com/wei-zeng98/DuET>, commit `ba5a214`) better than Beyer & Dai's checkpoint on our short phrases, (1) at putting the bar lines in the right places, for the Phrase Aligner's auto-align step, and (2) as a transcriber under the paper's metrics? Dev only.

**State.** There is no DuET number on dev yet. The tools are written and pass a known-answer test; the run itself has to happen on the laptop (`LAPTOP_TASKS.md`, round 4). Nothing was run on held-out.

**Why the dev run did not happen here (cloud container).**

- `data/dev/` is not in git and not in this container. It cannot be rebuilt here: YouTube's audio servers are refused by the network (`yt-dlp`: `Tunnel connection failed: 403 Forbidden (agent proxy: no rule or network setting allows this host)`), and a rebuild would not be the 30 phrases a person accepted anyway.
- `huggingface.co` is refused, so DuET's weights (`Wayne42/DuET`) cannot be downloaded; `arxiv.org` is refused, so the paper could not be read. A personal cloud environment named `Improving-MIDI2ScoreTransformer` that allows both was created (approved by the user), but a running session cannot move onto it, and starting a helper session on it was refused by the permission system. A new session started on that environment can reach both hosts; it would still need the dev phrases.

**DuET's training data, and what it means for our test pieces.** Sources: the README of the dataset's code repository (<https://github.com/wei-zeng98/gangqinpu>, commit `d894bcd`), read directly, and web-search summaries of the two papers (arXiv 2610.21467 for DuET, 2610.34694 for Gangqinpu), which are second-hand until someone reads the papers.

- DuET was trained on the **training split of Gangqinpu (17,773 score and performance pairs) plus ASAP's (955)**; validation 499 + 50, test 514 + 61. The split is by piece ("group-disjoint"), made jointly with ASAP, and the works of MIDI2ScoreTransformer's ASAP test split were kept in the test split ("external MIDI2ScoreTransformer test-work protection", README).
- Gangqinpu v1.0.0 is 18,786 pairs, 1,007 hours, from a sheet-music site: mostly popular music, with classical, jazz and other genres. Its performances are audio **transcribed with Transkun v2**, the transcriber our own phrases use.
- ASAP: all our test pieces are outside ASAP (`tools.fetch.leakage`), so no overlap there.
- Gangqinpu: **not checked, and overlap is likely.** Its list of pieces (title, composer, split) is in the dataset on Hugging Face, behind a licence click and a login, which this session could not reach. Dev holds some of the most played piano pieces there are (Chopin op. 9/2 and op. 28/4, Clair de lune, Mozart K. 545, Maple Leaf Rag), so some are probably in a 17,773-piece training set drawn from a sheet-music site. Until the list is checked, **every DuET number on our phrases carries "training overlap not checked", and its numbers on a piece found in the list do not count.** `tools/fetch/gangqinpu_overlap.py` searches the list for our test pieces by composer and catalogue number or nickname (Chinese names included), and `run_duet.py --exclude` leaves the flagged pieces out. A search by name can miss a piece, so "not found" is weaker than "absent".
- A second difference to keep in mind when reading the comparison: DuET has seen Transkun transcriptions in training, Beyer's checkpoint only ASAP's Disklavier MIDI. That is a real advantage on our kind of input, not leakage.
- The paper's own claim against the earlier model, from the search summary: MUSTER mean error on ASAP 11.30 to 11.22, on Gangqinpu 6.56 to 3.64. So on ASAP's whole pieces its gain is marginal by its own account (our reproduction of Beyer there: 11.11).
- Licences: DuET's code is MIT, its weights CC BY-NC 4.0, Gangqinpu CC BY-NC-SA 4.0. Fine for this research; a Phrase Aligner that ships DuET's weights would be non-commercial only.

**Tools (all new; `run_model.py` and `compare.py` are untouched).**

| File | What it does |
| --- | --- |
| `tools/eval/run_duet.py` | DuET on phrase folders, in its own virtualenv (`~/.venvs/duet`), then its raw MusicXML (`duet.export.write_musicxml`, not the tidied `score.musicxml`) scored in the model virtualenv with `score_similarity_normalized` and `muster`, the two calls inside the paper's `utils.eval`. Writes `data/_eval/duet/dev.json` in `run_model.py`'s layout. Refuses any set but dev without `--lead-approved`; on another set it keeps only the totals file. |
| `tools/eval/barlines.py` | The bar-line test on dev: truth from `alignment.csv`, Beyer with and without the rule (margin 0.5), DuET's note bars, and DuET's downbeat frames as a cross-check. |
| `tools/fetch/gangqinpu_overlap.py` | The search of Gangqinpu's list for our test pieces, above. |
| `tools/tests/duet_tools_check.py` | Known-answer test of the two tools, without DuET's weights. |
| `tools/tests/asap_phrases.py` | Stand-in phrase folders cut from ASAP's test-split pieces, for the tests. |

**How the tools measure (decided here).**

- A bar line is timed by the performance onset of the first note of its bar, for truth and models alike (grace notes aside; of a chord, the note played first). For Beyer the first note is the one carrying a downbeat token above 0, under the two conditions the paper's detokenizer applies. The first bar line of a phrase is left out: every model starts bar 1 on the first note.
- Reported per model: true bar lines hit within 70 ms (and 100 ms), extra bar lines, bars written / true bars, and a **note-value scale** (written / true note values, the median slope of written against true score time over the matched notes). The scale was added because the bar count alone misleads: on stand-in phrases Beyer wrote a 2/4 phrase in 4/4 at the right note values (bar count 0.5, scale 1.0) and a 4/8 phrase at double values with double the bars (both 2.0).
- DuET's raw writer spells every note with sharps and writes no stems, so its NoteSpelling and StemDirection are not comparable (a perfect score written by it scores 26% and 94% on them). MeanER, NoteDuration, NoteDeletion, NoteInsertion and StaffAssignment are.
- If DuET's tidying step fails after its raw score is written, the phrase still counts (found with the untrained model: the tidying raised on 15 of 17 garbage scores).

**Tests (cloud container, CPU).** Model virtualenv: Python 3.12.3, torch 2.15.0, transformers 4.44.2, the paper's music21 fork 9.2.0b3. DuET's: Python 3.12.3, torch 2.15.0, numpy 2.5.5, huggingface_hub 1.33.0, `duet-score` 0.1.0 from commit `ba5a214`. (The CPU-only PyTorch index is refused here, so both fell back to PyPI's build.)

Stand-ins: `python -m tools.tests.asap_phrases <ASAP at afc815c> <scratch>` cut 31 eight-bar phrases from the 11 pieces of the paper's ASAP test split that ASAP's repository holds (`TEST_PIECE_IDS` through ACPAS's metadata); the 27 the pipeline calls ok are used. ASAP is tool-test material only.

| Test | Command | Result |
| --- | --- | --- |
| Known answer | `python -m tools.tests.duet_tools_check --data <stand-ins>` | all checks passed. A score that is exactly right, written in DuET's formats: 188 of 188 bar lines hit, none extra, bar count and scale 1.0, MeanER 1.92, NoteDuration 0.5%. The same at half values: bar count and scale 0.5, NoteDuration 96.2%, MeanER 1.89 (unchanged, as it should be). |
| Whole path | `python tools/eval/run_duet.py --data <stand-ins> --model <untrained bundle>` | DuET's real code with random weights in the released bundle layout: 17 of 17 phrases written and scored (garbage, MeanER 71.5), result file read by `compare.py` unchanged. |
| Left-out pieces | `run_duet.py --exclude <file>` | 6 phrases of 2 pieces left out; `compare.py` pairs the other 11 and says so. |
| Held-out guard | `run_duet.py --set heldout` | refused. With `--lead-approved` on a scratch copy: only `heldout.json` is left, no per-phrase line printed. |
| Overlap search | `python -m tools.fetch.gangqinpu_overlap --csv <made-up list>` | finds "夜曲 Op.9 No.2", "Op.28-4", "月光", "雨滴前奏曲", K.545; does not match K.10 for K.1, nor Gangqinpu's own test split. Never run on the real list. |

**Failures along the way.** (1) The first stand-ins included pieces Beyer trained on, which made its bar lines look good on some; replaced by test-split pieces only. (2) `barlines.py` first took a grace note as a bar's first note for DuET but not for the truth; now grace notes are set aside for both. (3) `run_duet.py` first failed a phrase when only DuET's tidying step raised; fixed as above. (4) Three faults in the known-answer test's own made-up data (grace notes twice, a bar starting with a rest). (5) The web-reading helper could not reach arxiv.org or huggingface.co either.

**Preview, not a result: Beyer's checkpoint on the 27 stand-in phrases.** Pieces it never trained on, eight bars each, no context: the same situation as dev, but ASAP's Disklavier MIDI instead of transcribed audio, and no person has checked the phrases. No DuET here.

| 27 stand-in phrases | MeanER | NoteDuration | True bar lines hit within 70 ms | Extra bar lines | Note values right |
| --- | --- | --- | --- | --- | --- |
| baseline | 8.37 | 55.04 | 63 of 188 (34%) | 194 of 257 written (75%) | 11 phrases (half 3, double 4, other 9) |
| metric_v3 | 8.39 | 53.26 | 59 of 188 (31%) | 202 of 261 (77%) | 9 phrases (half 4, double 4, other 10) |

`compare.py` baseline against metric_v3 there: no clear difference on either error (3 won, 3 lost, 21 tied). No phrase had every bar line right. So on short unseen phrases Beyer's checkpoint finds about one bar line in three, and the rule does not help with that (it rescales note values; it does not move bar lines). That is the bar DuET has to clear on dev.

**Next.** `LAPTOP_TASKS.md` round 4: run `run_duet.py`, `barlines.py` and the two `compare.py` lines on dev, the known-answer test on the real dev phrases, and the Gangqinpu search (needs the user to accept the dataset's licence). Then the lead decides on a held-out run.

# data thread log

## 2026-12-01: phrase test set defined, pipeline built and tested (audio step not yet run)

**What and why.** The goal was 50 phrases from YouTube piano recordings with their scores, ready for the baseline run. The test set is now a recipe (`data/manifest.json`) plus a one-command builder (`tools/build_phrases.py`). The recipe covers 40 pieces and 80 phrases: 15 pieces / 30 phrases each for dev and held-out, and 10 pieces / 20 phrases in reserve.

**Not done here.** No real recording has been downloaded or transcribed. The cloud session could search YouTube, but YouTube answered audio requests with its "confirm you're not a bot" wall, and its media servers were outside the network allowlist. The build has to be run on a normal connection: `python -m tools.build_phrases`. Until then `data/dev/` and `data/heldout/` are empty, and the recordings in the manifest are candidates picked from search results by title, channel and length, not yet verified by alignment.

**Pieces.** Scarlatti (4), Bach suite movements (4), Mozart sonata first movements (5), Chopin (9), Schumann Kinderszenen (4), Grieg Lyric Pieces (5), Tchaikovsky Seasons (4), Debussy Suite bergamasque (3), Joplin (2). All composers are in the public domain.

**Leakage.** The baseline's `dataset.py` keeps only `source == "ASAP"`, so ASAP is everything the checkpoint has seen. `python -m tools.fetch.leakage` reports 40 of 40 pieces outside ASAP; for composers ASAP does contain (Bach, Mozart, Chopin, Schumann, Debussy) the whole opus or catalogue number is absent from ASAP, not just the movement. All 40 pieces are in `data/test_pieces.txt`.

**Split.** By piece, balanced by composer: each of dev and held-out has 2 Scarlatti, 2 Bach, 2 Mozart, 4 Chopin, 1 Schumann, 1 Grieg, 1 Tchaikovsky, 1 Debussy, 1 Joplin. Movements of one collection can sit on different sides (Kinderszenen no. 1 in dev, no. 7 in held-out); no piece is on both.

**Scores.** Clean symbolic sources instead of OMR, pinned to a commit: Humdrum from `craigsapp/*` and `pl-wnifc/humdrum-chopin-first-editions` (17 pieces, converted with converter21), MuseScore files from `DCMLab/*` (23 pieces, converted with MuseScore). Licences are CC BY 4.0 (Chopin first editions) and CC BY-NC-SA 4.0 (the rest); no score is committed. The Chopin scores are first editions, so a modern performance can differ from them in a few notes.

**Alignment.** Written for this job rather than calling parangonar on whole pieces, because a phrase has to be found inside a recording that may repeat sections. Stages: subsequence DTW to shortlist placements, note pairing per pitch, a rebuild of the time map from notes that cannot slip (for repeated chords), a rescue pass for rubato, then the earliest placement within 5 points of the best match rate. parangonar's `DualDTWNoteMatcher` runs on every cut phrase as a second opinion.

**Commands and results (tooling tests, no test data involved).**

| Test | Command | Result |
| --- | --- | --- |
| Scores and ranges | `python -m tools.build_phrases --scores-only` | 40 scores converted from the pinned sources, 80 of 80 bar ranges valid |
| Excerpts readable | parsed every `score.musicxml` with music21 and partitura | 80 of 80, no errors; four rendered with MuseScore and checked by eye |
| Real performances | `python -m tools.tests.asap_standin` on 6 ASAP pieces (Bach BWV 846, Beethoven op. 26 i, Chopin op. 10/3, Debussy Pour le piano i, Mozart K. 332 i, Schubert D. 899/3), 22 phrases | match rate 0.92 to 1.00; cut points within 0.04 s of ASAP's annotated downbeats, except Chopin op. 10/3 (up to 0.18 s early, where a bass note is played ahead of the beat) |
| Transcription noise | two of those performances synthesized with FluidSynth, transcribed with Transkun 2.0.1 on CPU | same cut points; match rate 0.92 to 1.00 |
| Known-answer test | `python -m tools.tests.synthetic_check --seeds 4` (seeds 0 to 3) | 319 of 320 phrase runs placed and paired correctly; the miss is `chopin_op40n1_p1` with 3 wrong pairs of 136 |
| Second opinion | parangonar `DualDTWNoteMatcher` on ASAP phrases | same pair on 100% of the notes both matchers pair; this matcher pairs more notes |
| Full dry run | `python -m tools.build_phrases --performance-dir <synthetic MIDI, seed 7> --data <scratch>` | 80 phrase folders written; 79 `ok`, 1 `needs_check` (`chopin_op40n1_p1`) |
| Clean install | new virtualenv, `pip install -r tools/requirements.txt` (Python 3.13, Linux), then the builder and review page on 3 pieces | installs; 6 of 6 phrases built and shown |

ASAP pieces were used only as stand-ins to test the tools; none is in the test set.

**Human check.** `python -m tools.fixer.review` writes an offline review page (score image, alignment picture, flagged notes, playback, accept/reject) and `tools.fixer.apply_checks` records the decisions in each `check.json`. Tested in a browser on the dry-run phrases: 80 phrases shown, no page errors, a decision exported and applied. It reviews only; one-click fixes are not built.

**Failures along the way (fixed).**
- First aligner version took the second pass of a repeat, or a reprise, because the context bar differs between passes and the DTW cost threshold dropped the first pass. Now the DTW only shortlists and the match rate decides.
- Repeated chords (Chopin op. 28/4) were paired one chord off. Fixed by a DTW penalty on time-bending steps and by rebuilding the time map from notes whose pitch does not repeat nearby.
- Two voices sharing a notehead counted as an unmatched note. Now both map to the one performance note.
- converter21 pads pickup bars with invisible rests; they are stripped after conversion.
- The DCML MuseScore files carry harmonic-analysis labels as chord symbols; they are removed from the converted scores.
- Excerpts kept hairpins and octave lines whose other end was outside the cut; these are now dropped, as dangling ties and slurs already were.

**Open points.**
- Licensing: the plan says public-domain recordings. The YouTube candidates are mostly commercial or private uploads under the standard YouTube licence. The builder records each video's licence in `check.json`; recordings and their transcriptions stay out of git.
- The human check (step 6 of the pipeline) has not happened: every phrase is `unchecked` until a person accepts it.
- All phrases come from the first half of their pieces, half of them from the opening bars.

**Kept:** yes, as the starting point for the baseline run.

## 2026-12-02: one command for the laptop run

**What and why.** `python build_data.py` at the repository root now does the whole laptop run: creates `.venv-data`, installs the data tools (GPU PyTorch when `nvidia-smi` is present), checks MuseScore is installed, builds the phrases, writes the review page and opens it. It replaces six commands that had to be pasted one by one.

**Tested here (Linux, Python 3.13).** With stand-in performances for two pieces: 4 of 4 phrases built and the review page written. On the real path for one piece the download fails as before (YouTube's audio servers are outside this container's network allowlist), and the script reports it and finishes cleanly. Not tested on Windows.

**Also re-checked.** YouTube refused 2 of 6 stream lookups from the cloud address with its bot check, so the real build still has to run on a normal connection.

**Kept:** yes.

## 2026-12-02: first Windows run failed on install; fixed

**What failed.** On the laptop (Windows, Python 3.12) `python build_data.py` stopped while installing: pip had to compile `ncls` from source (it has no Windows wheel for Python 3.12 or newer), and Windows refused to load Cython's compiler library ("An Application Control policy has blocked this file").

**Fix.** `ncls` is listed by Transkun but used only in its training code. Transkun is now installed with `--no-deps` and its other dependencies are listed in `tools/requirements.txt`, so nothing needs compiling. `torchaudio` is now listed too, since CPU-only installs lacked it. `build_data.py` imports every compiled library once after installing, so a blocked library is reported before the build starts, with a pointer to a new README section.

**Tested here (Linux, Python 3.13).** Clean install, no `ncls` installed; builder and review page work on two pieces; Transkun transcribed the synthesized Chopin op. 10/3 audio to 628 notes, the same count as with `ncls` installed. Not yet re-run on Windows.

**Kept:** yes.

## 2026-12-03: first real build, and the phrase check of dev and reserve

**Build (on the laptop).** `python build_data.py` built all 80 phrases from YouTube recordings, Transkun on the RTX 5050. Automatic verdict: dev 28 `ok` + 2 `needs_check`, held-out 29 + 1, reserve 17 + 3. Two recordings were refused by YouTube (HTTP 403); the next candidate was used.

**Check of dev and reserve (Claude, from the files; not listened to).** The 50 dev and reserve phrase folders were sent as a zip and audited with `python -m tools.fixer.audit` and the review page. Held-out was not sent and not looked at (BRIEF: the held-out set is a judge, not a teacher); the user checks it.

| Verdict | Phrases |
| --- | --- |
| Accept | 45: 28 dev, 17 reserve |
| Reject | `tchaikovsky_op37a_n1_p2` (recording plays the last bar twice), `grieg_op43n6_p1` and `_p2` (placed at double speed in both candidate recordings) |
| Rebuild | `chopin_op28n4_p1` and `_p2`, after the fix below |

Decisions with a reason each: `results/checks_dev_reserve.json`. High extra-note counts in Scarlatti K. 1, K. 9 and Chopin op. 68/2 are trills and turns played out, which is real input the model must handle, so those were accepted.

**Fix: tremolo shorthand in scores.** The Chopin first editions write repeated chords as one long chord with a slash through the stem (a single-note tremolo); the performer plays every repetition. In `chopin_op28n4_p1` this left 72 performance notes without a partner and pulled the whole time map off, so the cut started two bars late. Score conversion now writes these out as the repeated notes (`expand_tremolos` in `tools/fetch/scores.py`). It affects two pieces: Chopin op. 28/4 (dev, 20 tremolos) and op. 28/15 (held-out, 75). The fix was found on dev and is applied to every score the same way. Cached scores carry a version stamp, so the laptop rebuilds them on the next run.

**Tests after the fix.** `--scores-only`: 80 of 80 ranges valid. `synthetic_check --seeds 2`: 158 of 160 (was 159); the new miss is `chopin_op28n15_p2`, seed 1, with 5 wrong and 3 missed pairs of 89, from the long runs of identical written-out chords. ASAP stand-in: unchanged, worst boundary 0.18 s. Not testable here: the real op. 28/4 phrases, because the laptop's full transcriptions are not in this container (re-aligning the old cut excerpt was inconclusive, since that excerpt was itself cut with the bad alignment).

**Not fixed.**
- Grieg op. 43/6: the cause of the double-speed placement is not found. Both reserve phrases are rejected.
- Chopin op. 28/4 is the hardest piece in the set (repeated chords, very free tempo). If its rebuilt phrases still fail the audit, reject them; dev still has 28.

**Kept:** yes.

## 2026-12-03 (later): Chopin op. 28/4 rebuilt from the laptop's transcriptions

**What.** The three Transkun transcriptions of op. 28/4 were sent from the laptop, and both dev phrases were rebuilt here with the tremolo fix.

**Two more bugs found and fixed.**
- The first tremolo fix wrote the repeated chords as quarter notes instead of eighths (one slash = eighth notes; the formula doubled it). Fixed; the converted score now matches the Humdrum source note for note except 2 bars that differ by one grace note. `SCORE_VERSION` is now 3, so the laptop rebuilds the score again.
- With the score right, phrase 1 still skipped its first full bar in all three recordings: the DTW squeezed bar 2 (eight identical chords after a long pause on the upbeat) onto one chord, because that cost less than following the tempo. Now, when the chosen time map gives 2 quarters less than a fifth of the expected time, the search is repeated with a costlier bend (0.5 instead of 0.15), and the retry is kept only if it matches more notes. A first version kept the retry whenever it was close, which broke one synthetic case (`grieg_op43n6_p1`, seed 1); the "more notes" rule fixed it.

**Results (recording 1, Eric Lu).** `chopin_op28n4_p1`: 204 of 211 notes matched, 3 extra, cut at 0.6–41.8 s (bar lines right). `chopin_op28n4_p2`: 221 of 225, 7 extra (the turn in bar 4). Both accepted; added to `results/checks_dev_reserve.json`. Dev now has 30 accepted phrases.

**Tests.** `synthetic_check --seeds 4`: 319 of 320 (same as before any of today's changes; the one miss is the old `chopin_op40n1_p1`). ASAP stand-in: unchanged, worst boundary 0.18 s.

**Note.** The held-out piece op. 28/15 was rebuilt on the laptop with the quarter-note bug, so it must be rebuilt again; the version stamp forces that.

**Kept:** yes.

## 2026-12-03 (later): held-out check from numbers only

**How.** To keep the held-out set a fair judge, Claude did not see any held-out music. The user ran `python -m tools.fixer.audit data\heldout` on the laptop and pasted only its table of alignment numbers (match rate, extra notes, weak bars, tempo spread). No model output exists yet, so no held-out error was seen either.

**Result.** All 30 held-out phrases were `ok`. Match rate 0.95 to 1.00, no bar under 75% matched, no backward time steps. 27 accepted from the numbers (`results/checks_heldout.json`). Three left for the user to look at and hear, only because they have more extra notes than the rest (most likely ornaments played out, as on dev): `mozart_k330_1_p1` (18 extra), `bach_bwv808_gavotte1_p2` (13), and `chopin_op34n2_p1` (11, last bar 80% matched, so the end of the cut may be early).

## 2026-12-03 (end): test set finished

The three doubtful held-out phrases (`mozart_k330_1_p1`, `bach_bwv808_gavotte1_p2`, `chopin_op34n2_p1`) were rejected by the user without listening; they were not needed. Claude did not open the review-page zip the user sent, since it held the held-out music.

| Set | Accepted | Rejected |
| --- | --- | --- |
| Dev | 30 (15 pieces) | 0 |
| Held-out | 27 (15 pieces) | 3 |
| Reserve | 17 (10 pieces) | 3 |

The plan's target of 25 dev and 25 held-out phrases is met. Next: the evaluation tool and the baseline run.

## 2026-12-04: training data, recipe and tools

**Goal.** Enough clean training data for fine-tuning, with no test work in it.

**Two sources.**
1. ASAP's training split (the paper's own training data): 822 performances of 176 pieces, chunked with the paper's own `chunker.py` (`prepare_training_data.py`). Tested here: chunking runs (about 1 s per performance alone).
2. New phrases from our pipeline: `data/train_manifest.json`, built by `python -m tools.fetch.make_train_manifest --mirror <clones> --per-collection 40 --phrases 4`. 227 pieces, 815 phrases of 8 bars: Chopin 40, Scarlatti 40, Joplin 40, Bach 40, Grieg 39, Mozart 28. 220 pieces have 3 YouTube candidates, 7 have 1 or 2; pieces with no recording whose title names the catalogue number were dropped.

**Leakage.** Every test work is excluded as a whole, by source file and catalogue number rather than title: craigsapp's `sonata16` is labelled K. 498a in its header but holds K. 570, so titles are not trusted. Checked after building: no training piece shares a score file, a catalogue number, a Scarlatti K number or a Mozart sonata file with any test piece (dev, held-out or reserve), and `tools.fetch.leakage.check_training_piece` finds no hit.

**Clean data only.** No person checks training phrases, so `tools/train_data/phrases_to_chunks.py` keeps a phrase only if its automatic status is ok, at least 95% of score notes matched, at most 10% extra performance notes, and at least 97% agreement with parangonar. Anything else is left out, not repaired. On the 20 reserve phrases (format test only, never training data) this bar kept 10.

**Format.** Same layout as ASAP after the paper's chunker: `performance.mid`, `xml_score.musicxml`, `performance_chunks.json` (beats of note indices into the tokenizer's orderings); beats are quarter notes, performance notes go to the beat of their matched score note.

**Not done yet.** The phrases themselves: YouTube downloads and Transkun need the laptop. Steps for the laptop are in `LAPTOP_TASKS.md`.

## 2026-12-04: ASAP training split chunked (cloud)

The paper's `chunker.py`, unchanged, run on its training split (Beyer's ASAP fork at `8cba199`, ACPAS metadata) with 1 worker instead of 16 (16 runs out of memory here): **822 of 822 training performances chunked, 416,671 beats, 2,509,983 performance notes**, 82 minutes on one CPU core. This is the real-performance part of the data the checkpoint was trained on, in its training format, so fine-tuning has a full-size base set without any new data. `prepare_training_data.py` does the same on the laptop, where training will run.

New phrases (`data/train_manifest.json`, 815 phrases) are being built on the laptop (`LAPTOP_TASKS.md`).

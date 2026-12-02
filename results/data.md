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

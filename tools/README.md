# tools/

Run everything from the repository root, in a virtualenv of its own (the model's environment pins a music21 fork that these tools cannot use).

## The short way

```
python build_data.py
```

From the repository root, this one command creates the virtualenv, installs everything below (GPU PyTorch when an NVIDIA card is present), builds the phrases, writes the review page and opens it. Add `--pieces chopin_op9n2` to try a single piece first. The sections below are the same steps by hand.

## Setup

```
python -m venv .venv-data
.venv-data\Scripts\activate            (Windows; on Linux/macOS: source .venv-data/bin/activate)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install --prefer-binary -r tools/requirements.txt
pip install --no-deps transkun==2.0.1
```

The first `pip` line gives Transkun the GPU. Skip it to transcribe on the CPU, which takes about half the length of the audio.

You also need MuseScore 3 or 4 installed (the baseline needs it too): 23 of the 40 scores are MuseScore files. It is found automatically in the usual places; otherwise pass `--mscore PATH`.

### If Windows blocks a library

An error saying "An Application Control policy has blocked this file" comes from Windows, not from these tools: Smart App Control (Windows 11 home machines) or an App Control policy set by your organisation refused to load a downloaded library. `build_data.py` installs only ready-made packages to avoid compiling anything, which is what triggered the first block. If a block still happens, it is your decision how to handle it: Smart App Control can be switched off under Windows Security → App & browser control (Windows does not let you switch it back on without a reset), an organisation's policy needs its IT team, and the other route is to run the build on another machine or in WSL.

If YouTube downloads fail with a message about a JavaScript runtime, install [Deno](https://deno.com) and update yt-dlp (`pip install -U yt-dlp`).

## Build the phrase set

```
python -m tools.build_phrases
```

For each of the 40 pieces in `data/manifest.json` this checks the piece is outside ASAP, downloads the score at a pinned commit and converts it to MusicXML, downloads the first candidate recording from YouTube, transcribes it with Transkun, and cuts each phrase out of score and performance at the same aligned points. If a phrase aligns badly, the next candidate recording is tried and the best is kept. The run can be stopped and restarted; downloads and transcriptions are cached in `data/_cache/`.

Useful options: `--sets dev`, `--pieces chopin_op9n2`, `--scores-only`, `--device cpu`, `--max-recordings 1`.

Results land in `data/<set>/<phrase id>/` and `data/build_report.md`. See `data/README.md` for the file formats.

## Check the phrases

```
python -m tools.fixer.review
```

This writes `data/review/index.html`, which works offline. Each phrase shows its score excerpt, the score notes joined to the performance notes, the flagged notes, and buttons to hear the performance and the score. Mark each phrase accepted or rejected, download `checks.json` from the page, then record the decisions:

```
python -m tools.fixer.apply_checks checks.json --by "Your Name"
```

The page shows inputs and ground truth only, never model output, so checking held-out phrases there keeps the held-out rule.

## What is here

| Path | What it does |
| --- | --- |
| `build_phrases.py` | The one command above |
| `fetch/scores.py` | Score download and conversion (Humdrum through converter21, MuseScore files through the MuseScore command line), pickup-bar repair, removal of analysis labels |
| `fetch/recordings.py` | YouTube audio through yt-dlp, transcription through Transkun |
| `fetch/find_recordings.py` | YouTube search used to fill the manifest's recording lists |
| `fetch/leakage.py`, `fetch/asap_pieces.txt` | Leakage checks against ASAP and against `data/test_pieces.txt` |
| `align/musicxml.py` | MusicXML note reader and bar-range excerpter |
| `align/align.py` | Finds a phrase in a performance (subsequence DTW), matches notes, scores confidence, cuts |
| `align/phrase.py` | Writes a phrase folder; cross-checks every match with parangonar |
| `align/midi.py` | Performance MIDI in and out |
| `fixer/review.py`, `fixer/apply_checks.py` | The review page for the human check, and the script that records its decisions |
| `fixer/audit.py` | Per-phrase numbers for the check: match rate, extra notes, tempo spread, weak bars |
| `app/index.html`, `app/server.py` | The Phrase Aligner: a local page for lining a MIDI performance up with its bar lines (below) |
| `tests/` | Tooling tests, below |

## Tests

```
python -m tools.build_phrases --scores-only          # scores convert, all 80 bar ranges are valid
python -m tools.tests.synthetic_check --seeds 4      # fake performances with a known answer
python -m tools.tests.asap_standin DIR               # real performances against ASAP's downbeats
python -m tools.tests.aligner_app_check              # the Phrase Aligner's server: serves, saves, reopens, refuses bad requests
python -m tools.tests.asap_phrases ASAP_DIR OUT_DIR  # stand-in phrase folders from ASAP's test-split pieces, for the next line
python -m tools.tests.duet_tools_check --data DIR    # run_duet.py and barlines.py against a known answer, without DuET's weights
```

`duet_tools_check` writes, in DuET's file formats, a score that is exactly right and the same score at half the note values, and checks that the two tools report what they should (every bar line hit; half values seen by NoteDuration and by the bar count, not by MeanER). DIR is `data` or the OUT_DIR of `asap_phrases`.

`synthetic_check` plays each score with repeats, tempo drift, timing jitter, dropped and wrong notes, and checks that every phrase is found and paired correctly. `asap_standin` needs a folder per piece holding ASAP's `score.musicxml`, a performance as `perf.mid` and its annotations as `ann.txt`; ASAP pieces are only ever used to test the tools.

## Score a model

```
python evaluate.py
```

Scores Beyer's released checkpoint on the accepted dev and held-out phrases with the paper's own metrics (MUSTER and ScoreSimilarity, through the paper's `eval` function), exactly as its `evaluation/run_eval.py` transcribes: chunk 512, overlap 64, greedy, seed 42. It sets up its own virtualenv (the paper's code needs a music21 fork and `transformers==4.44.2`), fetches the paper's code at a pinned commit and the checkpoint (checked by SHA-256). On Windows it runs itself inside WSL, because MUSTER is C++ built with `g++` and run with `bash`; the first run prints the one-time WSL setup.

Results: `data/_eval/<name>/<set>.json`. For dev, the model's output scores are also saved, for the errors thread. For held-out, only totals are printed.

Comparisons use two of the paper's errors per phrase, both lower-is-better percentages: MUSTER's mean error rate (`MeanER`: pitch, missing, extra, onset, offset) and ScoreSimilarity's `NoteDuration`. Both are needed: MUSTER rescales time before comparing, so it cannot see a phrase written entirely at half or double the right note values, which is the most common baseline error on short phrases (18 of 30 dev phrases). Compare a candidate with the baseline, phrase by phrase:

```
python tools/eval/compare.py --set heldout baseline my_fix
```

For each error it prints phrases won by each, the mean difference with its standard error, and whether that is a clear win (more phrases won than lost, and a mean difference below zero by more than two standard errors) or a clear loss. The verdict is a clear win only with a clear win on at least one error and a clear loss on neither.

`StemDirection` is averaged only over phrases whose score marks stem directions: the Humdrum-sourced scores (Chopin, Mozart, Scarlatti K. 1, Joplin) have none, so every stem would count as wrong.

## DuET, a second model

DuET (Zeng & Wang 2026, <https://github.com/wei-zeng98/DuET>) is another performance-to-score model, released as inference code plus weights (weights CC BY-NC 4.0, downloaded from Hugging Face on first use). It is compared with Beyer's checkpoint in two ways, on dev only. Clone it next to this repository first: `git clone https://github.com/wei-zeng98/DuET ../DuET`.

```
python tools/eval/run_duet.py
python tools/eval/compare.py --set dev baseline duet
python tools/eval/compare.py --set dev metric_v3 duet
```

`run_duet.py` sets up a virtualenv for DuET (`~/.venvs/duet`, separate from the model's), has DuET write every accepted dev phrase, and scores DuET's raw MusicXML (its `duet.export.write_musicxml`, not the tidied `score.musicxml`) with the same two paper functions that `evaluate.py` uses. The result, `data/_eval/duet/dev.json`, has the layout `run_model.py` writes, so `compare.py` reads it as it is. DuET's files for each phrase are kept in `data/_eval/duet/dev_raw/<phrase>/`. NoteSpelling and StemDirection are not comparable: DuET's raw writer spells every note with sharps and writes no stems. Any set but dev is refused without `--lead-approved`.

```
python tools/eval/barlines.py
```

The bar-line test, for the Phrase Aligner's auto-align step: per dev phrase, how many true bar lines (from `alignment.csv`) each model hits within 70 ms, how many extra bar lines it writes, and whether it writes the phrase at the right note values, for Beyer's checkpoint with and without the metric-level rule and for DuET (its note bars, cross-checked with its downbeat frames). Run `run_duet.py` first. The table is also saved in `data/_eval/barlines/`.

DuET was trained on Gangqinpu's training split and ASAP's. A phrase from a piece that may be in that data does not count for DuET: `python -m tools.fetch.gangqinpu_overlap --csv gangqinpu_meta_v1.0.0.csv --write-exclude FILE` searches Gangqinpu's list of pieces (a gated download on Hugging Face) for our test pieces by name, and `run_duet.py --exclude FILE` leaves those pieces' phrases out.

## Phrase Aligner (your own phrases)

```
python aligner.py
```

Opens a page in the browser for a MIDI performance of your own: load the file, line it up with its bar lines, and save it. It needs only Python (no virtualenv, nothing to install) and listens on this computer only.

The page shows two piano rolls on one timeline: the phrase as played (never changes) and the aligned phrase (edit here). The steps run down the left panel:

1. **Bar lines.** The beats are found from the playing and follow its tempo. Fix them by dragging a beat mark, tapping along, halving or doubling the beats, or shifting bar 1 for a pickup.
2. **Note starts.** Move starts onto the grid (1/4 to 1/16, triplets), fully or part of the way.
3. **Note lengths.** Round to the nearest note value, set an exact value (keys 3 to 7, `.` for dotted), make notes last until the next one (legato), or drag a note's right edge.
4. **Hands.** Mark notes left or right; exported as one track per hand.
5. **Check.** A list of the notes most likely to be wrong (very short when played, or played halfway between two grid lines), stepped through with `N`.
6. **Score.** Not connected yet: the model is added once the best trained version is chosen.

Auto-align does steps 2 and 3 in one press. Drag along the bar numbers to work on one phrase only, and turn Loop on to hear just those bars repeat. The magnet makes dragged notes stick to grid lines and dragged beat marks stick to note starts.

**Save** writes `data/aligner/<name>/` (never committed): `session.json` to carry on later, `aligned.mid`, and `performance.mid` (the file you opened, untouched, which is what the model will read). **Export MIDI** downloads the aligned file: notes sit exactly on the grid, a tempo per beat keeps your timing, and it opens in MuseScore as a clean score.

Until the model is connected, the route to a score is Export MIDI, then open the file in MuseScore.

## Still planned

- `app/`: the model behind the Score step, with the score drawn under the Aligned roll and a MusicXML download

- `fixer/`: one-click fixes (re-link a note, swap the hand, mark an ornament, edit a duration); today the page only reviews
- `rules/`: decoding constraints applied at output time

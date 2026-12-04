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
| `tests/` | Tooling tests, below |

## Tests

```
python -m tools.build_phrases --scores-only          # scores convert, all 80 bar ranges are valid
python -m tools.tests.synthetic_check --seeds 4      # fake performances with a known answer
python -m tools.tests.asap_standin DIR               # real performances against ASAP's downbeats
```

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

## Still planned

- `fixer/`: one-click fixes (re-link a note, swap the hand, mark an ornament, edit a duration); today the page only reviews
- `rules/`: decoding constraints applied at output time

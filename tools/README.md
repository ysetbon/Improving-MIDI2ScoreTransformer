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
| `app/duet_bars.py` | Beats, bar lines and time signature from DuET, for the Aligner (run in DuET's virtualenv) |
| `tests/` | Tooling tests, below |

## Tests

```
python -m tools.build_phrases --scores-only          # scores convert, all 80 bar ranges are valid
python -m tools.tests.synthetic_check --seeds 4      # fake performances with a known answer
python -m tools.tests.asap_standin DIR               # real performances against ASAP's downbeats
python -m tools.tests.aligner_app_check              # the Phrase Aligner's server: serves, saves, reopens, refuses bad requests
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

### DuET (Zeng & Wang 2026), dev only

```
python3 tools/eval/run_duet.py --set dev       # in WSL, from the repository root
python tools/eval/compare.py --set dev metric_v3 duet
~/.venvs/midi2score-model/bin/python tools/eval/barlines.py --set dev
```

`run_duet.py` transcribes each phrase with DuET in its own virtualenv (`~/.venvs/duet`: Python 3.12, `pip install .` in a clone of github.com/wei-zeng98/DuET; weights `Wayne42/DuET` come from Hugging Face on first use, CC BY-NC 4.0), writes DuET's raw metric MusicXML (`duet.export.write_musicxml`, not the readable `score.musicxml`), then scores it in the model virtualenv with the paper's `muster` and `score_similarity_normalized`. Results go to `data/_eval/duet/dev.json`, in the same format as `run_model.py`, so `compare.py` reads them.

`barlines.py` is the bar-line test for the Phrase Aligner: for each dev phrase it compares where the true bar lines fall in the performance (from `alignment.csv`) with the bar lines of Beyer's checkpoint (with and without the metric-level rule) and of DuET (from its notes and from its downbeat curve). It reports hits within 70 and 100 ms, extra bar lines and the bar-count ratio per phrase.

Most of our test pieces are in DuET's training data (PERiScoPe), so its scores on them are not a fair comparison; see `results/lead.md`, 2026-12-06.

## Phrase Aligner (your own phrases)

```
python aligner.py
```

Opens a page in the browser for a MIDI performance of your own: load the file, line it up with its bar lines, and save it. It needs only Python (no virtualenv, nothing to install) and listens on this computer only.

The page shows two piano rolls on one timeline: the phrase as played (never changes) and the aligned phrase (edit here). The steps run down the left panel:

1. **Bar lines.** The beats are found from the playing and follow its tempo. If DuET is set up (below), it sets the beats, the bar lines and the time signature of every MIDI file you open. Fix them by dragging a beat mark, tapping along, halving or doubling the beats, or shifting bar 1 for a pickup.
2. **Note starts.** Move starts onto the grid (1/4 to 1/16, triplets), fully or part of the way.
3. **Note lengths.** Round to the nearest note value, set an exact value (keys 3 to 7, `.` for dotted), make notes last until the next one (legato), or drag a note's right edge.
4. **Hands.** Mark notes left or right; exported as one track per hand.
5. **Check.** A list of the notes most likely to be wrong (very short when played, or played halfway between two grid lines), stepped through with `N`.
6. **Score.** Not connected yet: the model is added once the best trained version is chosen.

Auto-align does steps 2 and 3 in one press. Drag along the bar numbers to work on one phrase only, and turn Loop on to hear just those bars repeat. The magnet makes dragged notes stick to grid lines and dragged beat marks stick to note starts.

**Save** writes `data/aligner/<name>/` (never committed): `session.json` to carry on later, `aligned.mid`, and `performance.mid` (the file you opened, untouched, which is what the model will read). **Export MIDI** downloads the aligned file: notes sit exactly on the grid, a tempo per beat keeps your timing, and it opens in MuseScore as a clean score.

Until the model is connected, the route to a score is Export MIDI, then open the file in MuseScore.

### Bar lines from DuET (optional)

The page's own beat finder often gets the pulse right and the bar lines wrong. DuET (Zeng & Wang 2026) put 9 bar lines in 10 within 70 ms on our dev phrases, against 5 to 6 in 10 for Beyer's checkpoint (`results/lead.md`, 2026-12-06). When the Aligner finds DuET, step 1 gets a **Bar lines from DuET** button, and every MIDI file you open is sent to DuET as soon as it opens (about 10 to 15 s on a GPU, the model load included). Its beats, bar lines and time signature replace the page's own, unless you have already changed the beats by then; Ctrl+Z goes back. **Start over** reuses DuET's answer. DuET's usual mistake is bars half as long as written: press **Beats ÷2**.

Setup: DuET needs a virtualenv of its own (Python 3.12, PyTorch), at `~/.venvs/duet`. On Windows, put it in WSL, where `aligner.py` finds it in the default distribution:

```
python3 -m venv ~/.venvs/duet
git clone https://github.com/wei-zeng98/DuET && ~/.venvs/duet/bin/pip install ./DuET
```

The weights (`Wayne42/DuET`, CC BY-NC 4.0: non-commercial use only) download from Hugging Face on first use. Elsewhere, pass `python aligner.py --duet "COMMAND"`: the command that runs that Python, for example `--duet "wsl -d Ubuntu-24.04 -- /root/.venvs/duet/bin/python"`. Pass `--duet off` to switch DuET off. The page sends the MIDI file you opened (its pedal matters to DuET). When it has no file (the example phrase, or a file over 3 MB), it sends the notes as played instead: the bar lines come out the same, but some beats inside a bar may differ.

## Still planned

- `app/`: the model behind the Score step, with the score drawn under the Aligned roll and a MusicXML download

- `fixer/`: one-click fixes (re-link a note, swap the hand, mark an ornament, edit a duration); today the page only reviews
- `rules/`: decoding constraints applied at output time

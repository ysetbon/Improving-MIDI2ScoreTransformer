# data/

Phrase pairs live here, but are never committed (see `.gitignore`). Only this file, `manifest.json` and `test_pieces.txt` are in git.

```
manifest.json   the test set as a recipe: pieces, score sources, bar ranges, candidate recordings
test_pieces.txt every test piece, one per line (the leakage list)
dev/            30 phrases from 15 pieces: Fable reads outputs and errors
heldout/        30 phrases from 15 pieces: only the total score is ever reported
reserve/        20 phrases from 10 pieces: spares, or the seed of the final check set
final/          ~20 phrases: run once, at the end
train/          fine-tuning phrases, never from a test piece
_cache/         downloaded scores, audio and transcribed MIDI (safe to delete)
build_report.md what the last build produced, phrase by phrase
review/         the review page for the human check (python -m tools.fixer.review)
aligner/        phrases saved from the Phrase Aligner page (python aligner.py), one folder each
```

Build everything with `python -m tools.build_phrases` (see `tools/README.md`).

The plan asks for 25 dev and 25 held-out phrases. Each set is built with 30 so that five can fail the human check; if more pass, keep them, since more phrases mean less noise.

## A phrase folder

`data/<set>/<phrase id>/` holds:

| File | Content |
| --- | --- |
| `performance.mid` | The phrase cut from the transcribed recording. First note at 0.5 s, sustain pedal kept, notes clipped at the next bar's downbeat. |
| `score.musicxml` | The same bars cut from the score, with clefs, key and time signature carried in, repeats and dangling ties removed, bars renumbered from 1. |
| `alignment.csv` | One row per score note or extra performance note. |
| `check.json` | Where the phrase came from, alignment statistics, the flagged spots, and the human check fields. |

`alignment.csv` columns:

| Column | Meaning |
| --- | --- |
| `label` | `match`, `deletion` (score note with no performance note) or `insertion` (performance note with no score note) |
| `score_id` | `n0`, `n1`, ... in the order `tools.align.musicxml.read_score` returns the notes of `score.musicxml` |
| `bar`, `score_onset_q`, `score_pitch`, `staff`, `grace` | The score note: bar in the phrase (from 1), onset in quarter notes from the phrase start, MIDI pitch |
| `perf_index`, `perf_onset_s`, `perf_velocity` | The performance note: its index in `performance.mid` by onset, onset in seconds |
| `confidence` | 0 to 1, from how far the note's timing is from what its neighbours predict; halved when the two matchers disagree |
| `parangonar` | `same`, `different` or `none`: what parangonar's matcher did with this note |

Two voices that share one notehead are both matched to the same performance note.

`check.json` fields the human check fills in (through `tools/fixer`): `status` (`unchecked` → `accepted` or `rejected`), `checked_by`, `checked_at`, `check_note`. `auto_status` is the pipeline's own verdict: `ok`, `needs_check` or `failed`. A phrase enters the test set only once a person has accepted it.

## Leakage

`test_pieces.txt` lists every piece in dev, held-out, reserve and final. Check every new training piece against it before use:

```
python -m tools.fetch.leakage --train "Chopin | Nocturne in E-flat major, Op. 9 No. 2"
```

`python -m tools.fetch.leakage` checks the manifest against ASAP, the only data the baseline checkpoint was trained on.

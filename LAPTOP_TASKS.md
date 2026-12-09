# Laptop tasks, round 4: DuET on the dev phrases

For the Claude Code session running on the laptop (Windows, RTX 5050), or for a person.
Read `BRIEF.md` first. Hard rules that matter here:

- **Dev only.** Do not run DuET, or anything else, on held-out (`data/heldout/`, `data/_heldout2/`). Whether DuET gets a held-out run is the lead's decision after the dev results. `run_duet.py` refuses any other set, and `barlines.py` has no other set.
- Commit nothing under `data/`, and never a MIDI, MusicXML or weights file.
- If a step fails, stop and report the error with its output. Do not change settings to make it pass.
- The GPU is not needed (30 short phrases; the CPU in WSL takes a few minutes).

Why this round: the cloud session wrote the tools but could not run them for real. It has no `data/dev/` and could not reach Hugging Face for DuET's weights. Everything below was tested there on stand-in phrases with a known answer and with an untrained stand-in model (`results/lead.md`, 2026-12-09).

Round 3 is done (`LAPTOP_HANDBACK.md` section 9).

Run everything from the repository root in PowerShell unless a step says otherwise. The two tools hand themselves over to WSL, as `evaluate.py` does.

## 1. Get the tools

```
git fetch origin
git checkout -B claude/trusting-hopper-jsycgq origin/claude/trusting-hopper-jsycgq
git status --short
```

`git status --short` must still show ` M data/test_pieces.txt` if the heldout2 rows are a local edit there. If it does not, stop and report.

DuET's clone must sit next to this repository, at commit `ba5a214`:

```
git -C ..\DuET rev-parse --short HEAD
```

If the folder is missing: `git clone https://github.com/wei-zeng98/DuET ..\DuET`. If the commit is different, report it and carry on (the tools record the commit they ran).

## 2. DuET on dev, scored with the paper's metrics

```
python tools/eval/run_duet.py
```

First run: it creates `~/.venvs/duet` in WSL (Python 3.11 or later, PyTorch, DuET from the clone), downloads DuET's weights from Hugging Face (`Wayne42/DuET`; if Hugging Face asks for a login, run `hf auth login` inside WSL with an account that may read the model, then run the command again), has DuET write the 30 dev phrases, and scores them. Expect about 5 minutes after the install.

It must end with a totals table for `duet on dev: 30 phrases` and `Saved ...data/_eval/duet/dev.json`. Copy the whole output.

The baseline and the kept rule must already be scored on dev (`data/_eval/baseline/dev.json`, `data/_eval/metric_v3/dev.json`). If either file is missing, make it first:

```
python evaluate.py --sets dev --name baseline
python evaluate.py --sets dev --name metric_v3 --rule metric_level --margin 0.5
```

Then:

```
python tools/eval/compare.py --set dev baseline duet
python tools/eval/compare.py --set dev metric_v3 duet
```

## 3. The bar-line test

```
python tools/eval/barlines.py
```

It runs Beyer's checkpoint on the 30 dev phrases again (with and without the rule), reads DuET's outputs from step 2, and prints one row per phrase plus a summary. The same table is saved as `data/_eval/barlines/dev.md`. Copy the whole output.

## 4. Check the tools against a known answer on the real dev phrases

```
python -m tools.tests.duet_tools_check --data data
```

It writes nothing under `data/` and must end with `all checks passed`. If it lists problems, copy them: they say which phrase the tools read wrongly, and the tables of steps 2 and 3 are not to be trusted for those phrases.

## 5. Which dev pieces may be in DuET's training data

DuET was trained on Gangqinpu's training split and ASAP's. Gangqinpu's list of pieces is on Hugging Face behind a licence click (the user's decision and account):

1. The user opens <https://huggingface.co/datasets/Wayne42/gangqinpu>, signs in, and accepts the licence (non-commercial use).
2. Download the metadata file `gangqinpu_meta_v1.0.0.csv` from the dataset's files. If the dataset holds no such CSV, export the columns `sample_id, split, title, composer, genre` of its parquet files to a CSV with that header (the columns are named in the dataset card), and say in the handback how the file was made.
3. Run:

```
python -m tools.fetch.gangqinpu_overlap --csv <path to the csv> --write-exclude data/_eval/duet/exclude.txt
```

Copy the whole output. It is a search by name: read the printed titles and say for each hit whether it really is our piece. If the composer counts look wrong (for example no row names Chopin at all), the search did not understand the titles: report that instead of "no overlap".

4. If any **dev** piece is a hit, score DuET again without those pieces and compare on the phrases that remain:

```
python tools/eval/run_duet.py --name duet_clean --exclude data/_eval/duet/exclude.txt
python tools/eval/compare.py --set dev baseline duet_clean
python tools/eval/compare.py --set dev metric_v3 duet_clean
python tools/eval/barlines.py --duet-name duet_clean
```

If the user does not want to accept the licence, skip this step and say so: every DuET number then carries the note "training overlap not checked".

## 6. Hand back

Add a section to `LAPTOP_HANDBACK.md` with: the outputs of steps 2 to 5, the versions `run_duet.py` recorded (`data/_eval/duet/dev_raw/transcribe.json`: DuET commit, weights checksum, PyTorch, Python), and anything that failed. Commit only `LAPTOP_HANDBACK.md` on this branch and push it; the lead writes the result into `results/lead.md`.

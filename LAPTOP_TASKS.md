# Laptop tasks: build the training data

For a Claude Code session running on the laptop (Windows, RTX 5050), or for a person.
Read `BRIEF.md` first. Hard rules that matter here:

- Never commit or push anything under `data/`, any recording, MIDI or score file. Only the lead (cloud) session commits.
- Never open, print or summarise anything about held-out phrases (`data/heldout/`) beyond totals.
- If a step fails, stop and report the exact error. Do not work around a failure by skipping clean-data checks.

Run everything from the repository root (`C:\Users\yonatan\Documents\Cursor\Improving-MIDI2ScoreTransformer`) in PowerShell.

## 1. Get the latest tools

```
git fetch origin
git checkout -B claude/modest-curie-yjunnn origin/claude/modest-curie-yjunnn
```

## 2. Build the training phrases (YouTube + Transkun on the GPU)

```
python build_data.py --manifest data/train_manifest.json --report-name train_report --no-open
```

This reads `data/train_manifest.json` (about 240 training pieces, none of them a test work), downloads one recording per piece (trying up to three), transcribes it with Transkun on the GPU, and writes phrase folders to `data/train/`. It can be stopped and restarted; downloads and transcriptions are cached. Expect a few hours. Some YouTube downloads fail with 403 or a bot check: that is normal, the next candidate is tried.

Afterwards, report the last lines it prints (counts of `ok` / `needs_check` per set) and the size of `data/train/`:

```
(Get-ChildItem data\train -Directory).Count
```

## 3. One-time WSL setup (skip if `python evaluate.py` already works)

The paper's tools need Linux. In PowerShell **as administrator**:

```
wsl --install -d Ubuntu-24.04
```

Restart Windows when asked; open Ubuntu once from the Start menu and choose a user name and password. Then, in normal PowerShell:

```
wsl -d Ubuntu-24.04 -- sudo apt-get install -y python3-venv python3-dev g++ git
```

## 4. Convert to the paper's training format

```
python prepare_training_data.py
```

It runs itself inside WSL. It fetches ASAP (the paper's fork and commit) and the ACPAS metadata, chunks ASAP's 822 training performances with the paper's own `chunker.py`, and converts the clean phrases from `data/train/` into `data/train_set/`, leaving unclean ones out. Expect an hour or two the first time.

Report the summary lines it prints at the end:

- `ASAP: N of 822 training performances have chunks (... pieces)`
- `Our phrases: N clean training phrases from M pieces.`

## 5. Held-out: baseline, then one candidate (totals only)

The candidate is the metric-level rule (`results/rules.md`, version 3): a clear win on dev. Run each line once:

```
python evaluate.py --sets heldout --name baseline
python evaluate.py --sets heldout --name metric_v3 --rule metric_level --margin 0.5
python tools/eval/compare.py --set heldout baseline metric_v3
```

Report only what these print (totals, phrases won, mean difference, verdict). Do not open `data/_eval/*/heldout.json` or print anything per phrase. Do not run the candidate a second time or with other settings.

## 6. Hand back

Report back to the lead session (paste into the cloud chat):

1. The counts from steps 2 and 4, and the printed output of step 5.
2. Any errors, verbatim.
3. GPU check, from the data-tools environment:

```
.venv-data\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
```

Do not send any files unless the lead session asks for a specific one.

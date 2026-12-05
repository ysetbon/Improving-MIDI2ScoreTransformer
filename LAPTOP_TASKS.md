# Laptop tasks, round 2: ft02 (more training phrases, same recipe)

For the Claude Code session running on the laptop (Windows, RTX 5050), or for a person.
Read `BRIEF.md` first. Hard rules that matter here:

- Never commit or push anything under `data/` except `data/train_manifest_v2.json`, and never a recording, MIDI, score or checkpoint file.
- Never open, print or summarise anything about held-out phrases (`data/heldout/`, `data/_eval/*/heldout.json`) beyond the totals `compare.py` prints.
- One held-out run for ft02, at the end. No second run, no other settings.
- If a step fails, stop and report the exact error. Do not get round a failure by loosening the clean-data checks.

Round 1 (done, see `LAPTOP_HANDBACK.md`): metric_v3 won on held-out and is the new baseline
(`results/lead.md`). ft01 was not a clear win on held-out.

Run everything from the repository root in PowerShell unless a step says WSL.

## 1. Get the latest tools

```
git fetch origin
git checkout -B claude/modest-curie-yjunnn origin/claude/modest-curie-yjunnn
```

## 2. The larger phrase manifest

If `data/train_manifest_v2.json` is not there yet, make it from the round-1 manifest, reusing
its pieces and recordings (the `--mirror` folder is the one used in round 1):

```
.venv-data\Scripts\python.exe -m tools.fetch.make_train_manifest --mirror <clones folder> --base data/train_manifest.json --out data/train_manifest_v2.json --extend --phrases 16
```

Report the number of pieces and phrases it ends with.

## 3. Build and convert

```
python build_data.py --manifest data/train_manifest_v2.json --report-name train_report_v2 --no-open
python prepare_training_data.py
```

Downloads and transcriptions from round 1 are cached, so only new phrase folders are built.
Report the counts lines both print (`ok` / `needs_check`, `Our phrases: N clean training phrases from M pieces`).

## 4. Train ft02 (WSL, training venv as in round 1)

Same recipe as ft01; only the data changes:

```
python tools/train/finetune.py --name ft02 --steps 2000 --eval-every 200 --lr 3e-5 --seed 1234
```

## 5. Dev: pick one checkpoint

Score candidate checkpoints on **dev only**, each with the kept rule on top so the weights are
the only difference from the baseline. First, if `data/_eval/metric_v3/dev.json` does not exist
on the laptop yet, score the baseline on dev once:

```
python evaluate.py --sets dev --name metric_v3 --rule metric_level --margin 0.5
```

Then for each candidate checkpoint:

```
python evaluate.py --sets dev --name ft02_s<N> --checkpoint checkpoints/ft02/step<N>.ckpt --rule metric_level --margin 0.5
python tools/eval/compare.py --set dev metric_v3 ft02_s<N>
```

Try at most three checkpoints from the validation curve; pick one. If none is a clear win on
dev against `metric_v3`, stop here and hand back (no held-out run).

## 6. Held-out: one run of the chosen checkpoint

```
python evaluate.py --sets heldout --name ft02 --checkpoint checkpoints/ft02/step<N>.ckpt --rule metric_level --margin 0.5
python tools/eval/compare.py --set heldout metric_v3 ft02
```

## 7. Hand back

Add an ft02 entry to `results/train.md` in the same shape as ft01 (data counts, command,
curve, dev tables, the chosen step and why, held-out totals and verdict, kept or not), update
`LAPTOP_HANDBACK.md`, then commit only code, `results/`, `LAPTOP_HANDBACK.md` and
`data/train_manifest_v2.json`, push to `claude/modest-curie-yjunnn`, and leave a one-line
comment on the pull request saying it is there.

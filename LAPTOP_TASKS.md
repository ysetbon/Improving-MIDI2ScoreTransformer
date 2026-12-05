# Laptop tasks, round 3: freeze heldout2 and score the two reference versions on it

For the Claude Code session running on the laptop (Windows, RTX 5050), or for a person.
Read `BRIEF.md` first. Hard rules that matter here:

- Commit nothing under `data/` except the two files named in step 6, and never a recording, MIDI, score or checkpoint file.
- Never open, print or summarise anything about held-out phrases beyond the totals `evaluate.py` and `compare.py` print. That covers `data/heldout/`, `data/_heldout2/` and every `data/_eval/*/heldout.json` and `data/_heldout2/_eval/*/heldout.json`. Do not run anything on `--set dev` in `data/_heldout2/` (there is no such set) and do not pass `--include-unchecked`.
- Each version gets **one** run on heldout2. If a run fails, stop and report the error; do not run it again with other settings.
- **Do not score ft01 or ft02 on heldout2.** Each already had its one held-out run (`results/lead.md`, 2026-12-05).
- The GPU is not needed this round (scoring runs on the CPU in WSL).

Round 2 (done, see `LAPTOP_HANDBACK.md` sections 7-8): ft02 not kept. The lead's decisions are in
`results/lead.md` under "2026-12-05: ft02 not kept; held-out grows to 83 phrases (pooled); round 3".
In short: the 56 accepted heldout2 phrases join held-out, and from now on the held-out verdict is
on all 83 phrases pooled. Only `baseline` and `metric_v3` are scored on them now.

Run everything from the repository root in PowerShell unless a step says otherwise.

## 1. Get the latest tools

The round-3 branch is built on round 2 (PR #5). Your local edit to `data/test_pieces.txt` (the 60
`heldout2` rows) must survive the switch: git keeps it because the branch does not change that file.

```
git fetch origin
git checkout -B claude/clever-faraday-gw9csx origin/claude/clever-faraday-gw9csx
git status --short
```

`git status --short` must show ` M data/test_pieces.txt`. If it does not, stop and report: the
heldout2 rows are missing and must be put back before anything else (regenerate them as in round 2).

## 2. Optional: the user finishes checking heldout2

49 heldout2 phrases are still unchecked. If the user wants to check them, do it now, on the same
review page (`data/_heldout2/review/index.html`), and download a new `checks.json`. This is the last
moment the set can change: after step 3 no phrase is added, removed or re-judged.

## 3. Freeze heldout2

Record the user's decisions in the phrase folders (safe to run again if they are already recorded),
with the path of the `checks.json` the review page downloaded:

```
.venv-data\Scripts\python.exe -m tools.fixer.apply_checks <path to checks.json> --by "<user's name>" --data data/_heldout2
```

Count what is in the set now (counts only):

```
.venv-data\Scripts\python.exe -c "import json, pathlib, collections; f = list(pathlib.Path('data/_heldout2/heldout').glob('*/check.json')); s = collections.Counter(json.loads(p.read_text(encoding='utf-8')).get('status', 'unchecked') for p in f); a = [json.loads(p.read_text(encoding='utf-8')) for p in f]; print(dict(s), 'accepted pieces:', len({c.get('piece') for c in a if c.get('status') == 'accepted'}))"
```

Expect `accepted: 56` from 39 pieces (more if step 2 was done). Then keep the decisions file:

```
copy <path to checks.json> results\checks_heldout2.json
```

## 4. Leakage checks

The heldout2 pieces against ASAP (expect no hits):

```
.venv-data\Scripts\python.exe -m tools.fetch.leakage --manifest data/heldout2_manifest.json
```

Both training manifests against `data/test_pieces.txt` with the heldout2 rows (expect `0` for each):

```
.venv-data\Scripts\python.exe -c "import json; from tools.fetch.leakage import check_training_piece as c; [print(f, sum(1 for p in json.load(open(f, encoding='utf-8'))['pieces'] if c(p['composer'], p['work']))) for f in ('data/train_manifest.json', 'data/train_manifest_v2.json')]"
```

If either check finds a hit, stop and report it (the piece names only).

## 5. Score the two reference versions on heldout2, once each

Same commands as on the first held-out set, pointed at the second data root. Each takes about
1.5 hours; `evaluate.py` hands itself to WSL as before. The first one fetches Beyer's code once more
into `data/_heldout2/_cache/` (a few seconds).

```
python evaluate.py --data data/_heldout2 --sets heldout --name baseline
python evaluate.py --data data/_heldout2 --sets heldout --name metric_v3 --rule metric_level --margin 0.5
```

Then the comparison. It needs the round-1 results already on the laptop
(`data/_eval/baseline/heldout.json`, `data/_eval/metric_v3/heldout.json`); it prints each part and
then the pool of 83, and the pooled verdict is the one that counts:

```
python tools/eval/compare.py --set heldout --data data --data data/_heldout2 baseline metric_v3
```

## 6. Hand back

Add a section 9 to `LAPTOP_HANDBACK.md`: the counts from step 3 (accepted, rejected, unchecked,
pieces), the step 4 results, the totals lines both `evaluate.py` runs print, and the full output of
the `compare.py` command. Then commit only these files and push:

```
git add data/test_pieces.txt data/heldout2_manifest.json results/checks_heldout2.json LAPTOP_HANDBACK.md
git commit -m "Round 3: heldout2 frozen, baseline and metric_v3 scored on it"
git push -u origin claude/clever-faraday-gw9csx
```

Leave a one-line comment on the round-3 pull request saying it is there.

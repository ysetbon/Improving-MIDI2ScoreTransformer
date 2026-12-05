# Laptop hand-back (2026-12-04)

## 1. Counts

Step 2, `build_data.py --manifest data/train_manifest.json` (815 phrases, 240.0 min):

```
train: 68 needs_check, 16 no recording, 731 ok
```

`data/train/`: 799 phrase folders.

Step 4, `prepare_training_data.py` (exit 0; ASAP chunking took 21.3 min):

```
ASAP: 822 of 822 training performances have chunks (176 pieces)
534 training phrases from 190 pieces (63597 performance notes); 265 left out
Our phrases: 534 clean training phrases from 190 pieces.
```

## 2. Errors

The first run of step 4 failed while chunking ASAP:

```
File ".../data/_cache/baseline_code/midi2scoretransformer/chunker.py", line 123, in handle_file
    annots = annotations[midi_path.replace("./data/asap-dataset/", "")]
NameError: name 'annotations' is not defined
Chunking ASAP failed; see above.
```

Cause: `CHUNK_ASAP` sets `chunker.annotations` in the parent process. joblib's default loky backend starts fresh workers that import `chunker` again, so they never get the global.

Local fix (uncommitted, made with the user's OK). Please apply it on the branch:

```diff
-Parallel(n_jobs=int(sys.argv[1]), verbose=5)(delayed(chunker.handle_file)(a, b, c) for a, b, c in todo)
+Parallel(n_jobs=int(sys.argv[1]), backend="multiprocessing", verbose=5)(delayed(chunker.handle_file)(a, b, c) for a, b, c in todo)
```

The rerun with this fix finished cleanly.

## 3. GPU check

```
2.11.0+cu128 True NVIDIA GeForce RTX 5050 Laptop GPU
```

## Notes

- WSL: Ubuntu-24.04 was registered without the first-launch user prompt, so it runs as `root`. The model venv is at `/root/.venvs/midi2score-model`.
- There is an untracked `reject3.json` in the repo root. It was there before this session and nobody touched it.

## 5. metric_v3 on held-out (one run)

```
metric_v3 vs baseline on heldout (lower error is better)
  muster MeanER: 27 paired phrases
    mean: baseline 6.090, metric_v3 6.149
    phrases won: metric_v3 2, baseline 3, tied 22
    mean difference (metric_v3 - baseline): +0.059 points, standard error 0.048
    no clear difference
  sim NoteDuration: 27 paired phrases
    mean: baseline 61.674, metric_v3 48.836
    phrases won: metric_v3 6, baseline 0, tied 21
    mean difference (metric_v3 - baseline): -12.838 points, standard error 5.168
    clear win
  failed phrases: baseline 0, metric_v3 0
  VERDICT: CLEAR WIN for metric_v3
```

## 6. Train thread: ft01 (details in results/train.md)

Fine-tuned the released checkpoint (tools/train/finetune.py) on ASAP train plus our 534 clean phrases, 2,000 steps at 3e-5. Step 1000: dev CLEAR WIN (MeanER 6.52 -> 5.52, NoteDuration 56.06 -> 40.11). Held-out, one run: MeanER 6.09 -> 5.63, NoteDuration 61.67 -> 52.42, not a clear win (both within 2 SE). Not kept as the new model. Next: ft02, same recipe on the larger phrase set (data/train_manifest_v2.json, stricter filter in phrases_to_chunks.py).

## 7. Round 2: ft02 (details in results/train.md)

- Manifest v2 (`data/train_manifest_v2.json`, committed): 336 pieces, 2,815 phrases (109 new pieces; 80 candidates skipped as test works, 15 with no recording, 7 with score problems).
- Build: 2,432 ok, 286 needs_check, 97 no recording. Converted with the stricter filter in `tools/train_data/phrases_to_chunks.py` (not `prepare_training_data.py`'s default, into `data/train_set_v2/`): 1,684 clean phrases from 295 pieces. Leakage: 0 hits.
- Trained `--train-set train_set_v2`, otherwise the round-2 command; 19 minutes. Validation loss lowest at step 800 (0.544), flat after.
- Dev vs metric_v3 (kept rule on top): steps 800, 1400 and 2000 all CLEAR WIN. Chose step 2000 (MeanER 6.67 -> 5.03, NoteDuration 42.85 -> 29.37, both clear).
- Held-out, one run, step 2000 vs metric_v3:

```
  muster MeanER: 27 paired phrases
    mean: metric_v3 6.149, ft02 5.975
    phrases won: ft02 16, metric_v3 10, tied 1
    mean difference (ft02 - metric_v3): -0.174 points, standard error 0.246
    no clear difference
  sim NoteDuration: 27 paired phrases
    mean: metric_v3 48.836, ft02 45.265
    phrases won: ft02 10, metric_v3 12, tied 5
    mean difference (ft02 - metric_v3): -3.572 points, standard error 5.617
    no clear difference
  failed phrases: metric_v3 0, ft02 0
  VERDICT: not a clear win
```

Not kept.

## 8. Proposal: a larger held-out set (asked for by the user; the lead decides)

27 held-out phrases cannot separate gains below about 1 MeanER point from luck. On the user's request the laptop has started collecting extra held-out pieces, kept apart from `data/heldout/`:

- `tools/fetch/make_heldout_manifest.py` (committed) takes pieces from DCML collections not used before (Dvorak Silhouettes, Debussy Preludes, Estampes, Children's Corner, Arabesques, Bartok Bagatelles; pinned commits in the script). It drops any work in ASAP, in `data/test_pieces.txt` (any set; matched by catalogue number as well as title) or in a training manifest. Kinderszenen, The Seasons and Suite bergamasque are dropped whole as test works; most Chopin mazurkas as training works.
- Result: `data/heldout2_manifest.json` (local; `data/` rule) with 60 pieces, 116 phrases (8-bar, 2 per piece).
- The 60 pieces are appended to the laptop's `data/test_pieces.txt` as set `heldout2`, so no training manifest can take them. This file is under `data/` and so not committed: please add the same rows on the branch (regenerate with the script, or ask for the lines). Both training manifests still pass with the rows added.
- Next on the laptop: build them into a separate data root and have the user check them on the review page, as for the original test set. Nothing is scored on them until the lead decides how they join held-out (and every compared version is rescored on the new set).
- Built (`build_data.py --manifest data/heldout2_manifest.json --data data/_heldout2`): 116 phrases, 98 ok, 18 needs_check. Review page `data/_heldout2/review/index.html`, waiting for the user's check. No model has been run on them.
- Human check (the user, on the review page, now with a plain-language guide, worked examples from training phrases and phrases grouped by coloured marks): 56 accepted (39 pieces: Debussy 27, Bartok 19, Dvorak 10), 11 rejected, 49 not checked. With the current 27, held-out could grow to 83 phrases. Waiting for the lead's decision on how they join held-out; nothing has been scored on them.

## 9. Round 3: heldout2 frozen, baseline and metric_v3 scored on it

- Step 2 (more checking): skipped; the user stopped at 56 accepted.
- Step 3 (freeze): re-applied the user's `data/_heldout2/checks_v2_1.json`: accepted 56, rejected 11, unchecked 49; 39 accepted pieces. Copied to `results/checks_heldout2.json`.
- Step 4 (leakage): 60 of 60 pieces are outside ASAP; `data/train_manifest.json`: 0 hits; `data/train_manifest_v2.json`: 0 hits.
- Step 5: one run each on `data/_heldout2` (exit 0 for both; no failed phrases). Totals:

```
baseline on heldout: 56 phrases
MUSTER (%):       PitchER MissRate ExtraRat  OnsetER OffsetER   MeanER
                     0.78     7.67     5.92    24.01    28.83    13.35
ScoreSim (%):    NoteDele NoteInse NoteDura StaffAss StemDire NoteSpel
                     7.80     3.65    52.98    14.75    31.70    11.65

metric_v3 on heldout: 56 phrases
MUSTER (%):       PitchER MissRate ExtraRat  OnsetER OffsetER   MeanER
                     0.80     7.75     6.14    24.06    29.17    13.50
ScoreSim (%):    NoteDele NoteInse NoteDura StaffAss StemDire NoteSpel
                     7.88     3.72    50.98    14.78    31.66    11.65
```

`python tools/eval/compare.py --set heldout --data data --data data/_heldout2 baseline metric_v3`, full output:

```
metric_v3 vs baseline on heldout (lower error is better)

-- part: data (for the record; the verdict is on the pool below)

  muster MeanER: 27 paired phrases
    mean: baseline 6.090, metric_v3 6.149
    phrases won: metric_v3 2, baseline 3, tied 22
    mean difference (metric_v3 - baseline): +0.059 points, standard error 0.048
    no clear difference

  sim NoteDuration: 27 paired phrases
    mean: baseline 61.674, metric_v3 48.836
    phrases won: metric_v3 6, baseline 0, tied 21
    mean difference (metric_v3 - baseline): -12.838 points, standard error 5.168
    clear win

  failed phrases: baseline 0, metric_v3 0

-- part: data/_heldout2 (for the record; the verdict is on the pool below)

  muster MeanER: 56 paired phrases
    mean: baseline 13.355, metric_v3 13.499
    phrases won: metric_v3 2, baseline 5, tied 49
    mean difference (metric_v3 - baseline): +0.145 points, standard error 0.074
    no clear difference

  sim NoteDuration: 56 paired phrases
    mean: baseline 52.979, metric_v3 50.980
    phrases won: metric_v3 6, baseline 1, tied 49
    mean difference (metric_v3 - baseline): -1.998 points, standard error 2.471
    no clear difference

  failed phrases: baseline 0, metric_v3 0

-- pooled: 2 data roots

  muster MeanER: 83 paired phrases
    mean: baseline 10.991, metric_v3 11.108
    phrases won: metric_v3 4, baseline 8, tied 71
    mean difference (metric_v3 - baseline): +0.117 points, standard error 0.053
    clear loss

  sim NoteDuration: 83 paired phrases
    mean: baseline 55.807, metric_v3 50.283
    phrases won: metric_v3 12, baseline 1, tied 70
    mean difference (metric_v3 - baseline): -5.524 points, standard error 2.415
    clear win

  failed phrases: baseline 0, metric_v3 0
  VERDICT: not a clear win
```

Pooled over 83 phrases: metric_v3 is a clear win on NoteDuration (-5.52, SE 2.42) but a clear loss on MeanER (+0.12, SE 0.05; 4 phrases won, 8 lost, 71 tied). Verdict: not a clear win. The MeanER loss is small and comes mostly from the new phrases (+0.15, SE 0.07, on its own not past 2 SE).

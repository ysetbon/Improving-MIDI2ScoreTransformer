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

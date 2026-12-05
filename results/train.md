# train thread log

## 2026-12-05: ft01, first fine-tune of the released checkpoint (laptop)

**What.** One fine-tune of Beyer & Dai's released checkpoint on ASAP's training split plus our clean training phrases, with the paper's own recipe scaled down. This is the first candidate of the train thread; it changes one thing: the weights, by training on our phrases.

**Why.** On our phrase-style data the released model is clearly weaker than on ASAP (teacher-forced accuracy on held-aside training phrases: voice 82%, stem 83%, duration 89%; on ASAP: 98%, 97%, 95%).

**Training code.** The released repository has no training loop ("more instructions to follow"), so `tools/train/finetune.py` rebuilds one from what the code and checkpoint record:

- loss: per output stream, cross-entropy with `config.FEATURES`' `loss_weight` and `ignore_index`, padding positions ignored, plus binary cross-entropy on the pad head; teacher forcing as in `BaseModel.forward` (the decoder embedding shifts the targets);
- data: the paper's `ASAPDataset("train")` (per-beat padding, 512 notes, the checkpoint's own augmentations: transpose, random crop, tempo and onset jitter, random shift, velocity jitter), and our phrases read by the same `__getitem__` from `data/train_set/`;
- optimiser: AdamW with the checkpoint's betas and weight decay 0.2 (none on biases and norms), linear warmup then half-cosine to 0, as the checkpoint's scheduler state shows (it was trained 40,000 steps at 3e-4, batch 32).
- Not reproduced: `input_dropout` 0.75 and `unconditional_dropout` 0.5 are named in the checkpoint's hyperparameters but not defined in the released code.

Sanity check: on a fixed ASAP sample the released model gets 99.5% offset and 97% pitch accuracy under this loss, so the target shift is right.

**Data.** ASAP: 822 training performances. Ours: 534 clean phrases (`data/train_set/`), of which 19 pieces (47 phrases) are kept aside for validation by a hash of the piece id; 487 phrases from 171 pieces train. Each batch is half ASAP, half ours. Leakage: all 190 pieces pass `tools.fetch.leakage.check_training_piece`; the 40 test pieces are all outside ASAP.

**Command (laptop, WSL Ubuntu 24.04, RTX 5050, PyTorch 2.11 cu128, bf16 autocast).**

```
python tools/train/finetune.py --name ft01 --steps 2000 --eval-every 200 --lr 3e-5 --seed 1234
```

Batch 32 (4 x 8 accumulated), warmup 100, gradient clipping 1.0. 35 minutes.

**Training curve (validation pieces, teacher-forced).** Loss 1.10 at step 0, lowest 0.60 at step 200, then 0.64 to 0.66 (overconfident), while accuracy kept rising: voice 82 -> 94%, stem 83 -> 89-91%, duration 89 -> 92%. The ASAP sample also improved (no forgetting).

**Dev (30 phrases), two checkpoints chosen by hand from the curve.**

| MUSTER (%) | PitchER | MissRate | ExtraRate | OnsetER | OffsetER | MeanER |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.39 | 2.72 | 2.94 | 7.20 | 19.37 | 6.52 |
| ft01 step 200 | 0.40 | 2.21 | 2.94 | 6.04 | 17.82 | 5.88 |
| ft01 step 1000 | 0.34 | 1.89 | 2.84 | 5.80 | 16.72 | 5.52 |

| ScoreSim (%) | NoteDeletion | NoteInsertion | NoteDuration | StaffAssignment | StemDirection | NoteSpelling |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 4.54 | 3.11 | 56.06 | 7.45 | 46.23 | 0.91 |
| ft01 step 200 | 3.70 | 2.61 | 46.28 | 7.44 | 48.22 | 1.06 |
| ft01 step 1000 | 3.82 | 2.81 | 40.11 | 5.87 | 49.93 | 1.28 |

`compare.py --set dev baseline ft01_s1000`: MeanER 20 phrases won, 10 lost, -1.01 (SE 0.49), clear win; NoteDuration 18 won, 11 lost, -15.96 (SE 7.31), clear win. **CLEAR WIN on dev.** Step 200 was not a clear win (MeanER -0.64, SE 0.57; NoteDuration -9.78, SE 7.91). Step 1000 vs step 200: no clear difference, both errors lower. Step 1000 goes to held-out.

**Held-out.** Baseline on held-out (27 phrases, laptop): MeanER 6.09, NoteDuration 61.67. ft01 step 1000, one run:

| held-out (27) | MeanER | NoteDuration |
| --- | --- | --- |
| baseline | 6.09 | 61.67 |
| ft01 step 1000 | 5.63 | 52.42 |

`compare.py --set heldout baseline ft01`: MeanER 14 won, 12 lost, 1 tied, -0.46 (SE 0.42), no clear difference; NoteDuration 15 won, 8 lost, 4 tied, -9.25 (SE 6.10), no clear difference. **Not a clear win on held-out.** Full held-out MuSTER: 0.83 / 2.57 / 1.68 / 4.99 / 18.08 / 5.63; ScoreSim: 4.78 / 1.79 / 52.42 / 4.72 / 44.50 / 0.40. Both totals moved the same way as on dev, by less than 2 SE.

**Kept?** No, not as the new model: clear win on dev, not on held-out. The training code is kept; next candidate ft02 changes only the data (about 4x more clean phrases, stricter filter), same recipe.

## 2026-12-05: ft02, same recipe on about 3x more clean phrases (laptop)

**What.** ft01's recipe unchanged; the one change is the data: our phrases from `data/train_manifest_v2.json` (the round-1 pieces with up to 16 phrases each, plus new pieces) through the stricter filter in `tools/train_data/phrases_to_chunks.py` (adds mean alignment confidence >= 0.85, at most 10% low-confidence notes, tempo within 0.5x-2x of the piece's median).

**Why.** ft01 was a clear win on dev but not on held-out; its validation loss bottomed at step 200 and then rose, a sign of too little data.

**Data.** Manifest v2: 336 pieces, 2,815 phrases. Built: 2,432 ok, 286 needs_check, 97 no recording. After the filter: 1,684 phrases from 295 pieces (196,193 performance notes) in `data/train_set_v2/`; 1,050 left out (match rate 389, automatic status 286, extra notes 182, mean confidence 87, conversion failed 78, low-confidence share 17, tempo 11). Validation by piece hash: 155 phrases from 29 pieces; 1,529 train. Leakage: all 295 pieces pass `check_training_piece`.

**Command.**

```
python tools/train/finetune.py --name ft02 --train-set train_set_v2 --steps 2000 --eval-every 200 --lr 3e-5 --seed 1234
```

19 minutes.

**Training curve (validation pieces, teacher-forced).**

| step | val loss | voice | stem | duration | ASAP ref loss |
| --- | --- | --- | --- | --- | --- |
| 0 | 1.372 | 78.0 | 76.7 | 88.3 | 0.603 |
| 200 | 0.590 | 92.8 | 83.7 | 92.0 | 0.169 |
| 800 | 0.544 | 94.1 | 85.2 | 92.9 | 0.126 |
| 1400 | 0.550 | 94.3 | 85.5 | 93.1 | 0.118 |
| 2000 | 0.556 | 94.3 | 85.3 | 93.0 | 0.116 |

Unlike ft01, the loss kept falling to step 800 and stayed flat after.

**Dev (30 phrases), three checkpoints picked from the curve (lowest loss, second lowest, end), each with the kept rule on top (`--rule metric_level --margin 0.5`), against metric_v3.**

| MUSTER (%) | PitchER | MissRate | ExtraRate | OnsetER | OffsetER | MeanER |
| --- | --- | --- | --- | --- | --- | --- |
| metric_v3 | 0.39 | 2.83 | 3.15 | 7.27 | 19.68 | 6.67 |
| ft02 step 800 | 0.46 | 2.11 | 2.38 | 4.82 | 16.22 | 5.20 |
| ft02 step 1400 | 0.46 | 2.02 | 2.25 | 5.00 | 14.63 | 4.87 |
| ft02 step 2000 | 0.48 | 2.08 | 2.55 | 5.06 | 14.99 | 5.03 |

| ScoreSim (%) | NoteDeletion | NoteInsertion | NoteDuration | StaffAssignment | StemDirection | NoteSpelling |
| --- | --- | --- | --- | --- | --- | --- |
| metric_v3 | 4.52 | 3.07 | 42.85 | 7.45 | 46.25 | 0.91 |
| ft02 step 800 | 3.73 | 2.45 | 30.09 | 4.92 | 50.02 | 1.08 |
| ft02 step 1400 | 3.89 | 2.71 | 34.26 | 5.05 | 50.75 | 0.91 |
| ft02 step 2000 | 4.10 | 2.94 | 29.37 | 5.01 | 50.38 | 1.09 |

`compare.py --set dev metric_v3 ft02_s<N>`:

- step 800: MeanER 21 won / 9 lost, -1.47 (SE 0.44), clear win; NoteDuration 18 / 9, -12.76 (SE 5.28), clear win. CLEAR WIN.
- step 1400: MeanER 25 / 5, -1.80 (SE 0.46), clear win; NoteDuration 18 / 11, -8.59 (SE 5.60), no clear difference. CLEAR WIN.
- step 2000: MeanER 21 / 8, -1.63 (SE 0.47), clear win; NoteDuration 17 / 10, -13.49 (SE 5.99), clear win. CLEAR WIN.

**Chosen: step 2000**, a clear win on both errors with the largest NoteDuration gain; its MeanER is within 0.2 of step 1400's.

**Held-out, one run of step 2000** (with the kept rule), against metric_v3:

| held-out (27) | MeanER | NoteDuration |
| --- | --- | --- |
| metric_v3 | 6.15 | 48.84 |
| ft02 step 2000 | 5.98 | 45.27 |

`compare.py --set heldout metric_v3 ft02`: MeanER 16 won, 10 lost, 1 tied, -0.17 (SE 0.25), no clear difference; NoteDuration 10 won, 12 lost, 5 tied, -3.57 (SE 5.62), no clear difference. **Not a clear win on held-out.** Full held-out MuSTER: 0.63 / 2.60 / 2.43 / 4.94 / 19.27 / 5.98; ScoreSim: 4.79 / 2.08 / 45.27 / 4.25 / 43.50 / 0.35.

**Kept?** No. A large clear win on dev (MeanER -1.63) shrank to -0.17 on held-out. Both fine-tunes now show the same pattern: clear on dev, small on held-out. Possible reasons, not tested: dev was used to pick the checkpoint (three tries); and 27 held-out phrases cannot show gains much below 1 MeanER point. A larger held-out set has been proposed (see `LAPTOP_HANDBACK.md`).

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

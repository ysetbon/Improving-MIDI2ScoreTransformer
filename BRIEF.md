# Brief for every session and sub-agent

We are trying to beat the Beyer & Dai (ISMIR 2024) MIDI2ScoreTransformer checkpoint on short phrases (4 to 8 bars) from pieces it never saw. See `README.md` for the full plan.

## Hard rules

- **No leakage.** No test piece (dev, held-out or final) ever appears in fine-tuning data, synthetic or real. Check every new piece against `data/test_pieces.txt` before using it.
- **The held-out set is a judge, not a teacher.** Never read held-out outputs or per-phrase errors. Each candidate fix gets one held-out run, and only its total score is reported.
- **No tuning loops on held-out numbers.** No sweeps, random search or automated search against held-out. Choosing a few constants by hand after reading **dev** errors is fine.
- **One fix per candidate.** Each candidate changes one thing (one rule, one data fix, or one recipe change) so that its effect can be measured.
- **The final check set runs once**, at the end, on the shipped version only.
- **Log everything.** Every variant goes in `results/<thread>.md` with its command, seed, reason and result, failures included.
- **Compute:** one training job on the GPU at a time. Data work and alignment run on the CPU alongside it.
- **Licensing:** public-domain pieces only. Never commit recordings, MAESTRO files or downloaded scores.
- **Never commit or push.** The lead session does that.

## Scoring

- Use the paper's own metrics and evaluation code.
- Compare paired, phrase by phrase: count phrases won, and give the mean error difference with its standard error.
- A fix is kept only if it wins on held-out by a clear margin, not a tie.

## Hardware

- NVIDIA GeForce RTX 5050 Laptop GPU, 8 GB. It needs a PyTorch build for CUDA 12.8 or newer (`cu128`). Older builds install, then fail with "no kernel image is available".
- Use mixed precision, small batches and gradient accumulation. Fine-tune from a checkpoint; never pretrain large models here.

## Threads

| Thread | Owns |
| --- | --- |
| lead | the loop, merging, the baseline file, commits |
| errors | reads dev outputs, groups errors by type, proposes the next fix |
| rules | decoding constraints and post-processing rules |
| train | fine-tune runs and recipe changes |
| data | phrase pipeline, alignment, the fixing UI, leakage checks |

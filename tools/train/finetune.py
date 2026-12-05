"""Fine-tune Beyer & Dai's released checkpoint on ASAP's training split plus our clean phrases.

Runs inside WSL in the CUDA training environment (/root/.venvs/midi2score-train), with the
paper's code (data/_cache/baseline_code/midi2scoretransformer) on the path:

    python tools/train/finetune.py --name ft01 --steps 1000

The released code has no training loop ("more instructions to follow"), so this rebuilds one
from what the code and the checkpoint record:
- loss: per output stream, cross-entropy with config.FEATURES' loss_weight and ignore_index,
  padding positions ignored; plus binary cross-entropy on the pad head (the decoder predicts
  where per-beat padding goes). Teacher forcing: forward(x, y), the decoder embedding shifts y.
- data: ASAPDataset("train") exactly as the paper builds it (per-beat padding, seq 512, the
  checkpoint's own augmentations), mixed with our phrases from data/train_set/ in the same layout.
- optimiser: AdamW, betas and weight decay as in the checkpoint (no decay on biases / norms),
  linear warmup then half-cosine to 0, as its lr_scheduler state shows.
Not reproduced (semantics not in the released code): input_dropout, unconditional_dropout.

A few training pieces (not dev, not held-out) are kept aside as validation. Every
--eval-every steps it reports teacher-forced loss and per-stream accuracy on them and on a
fixed ASAP sample (to watch forgetting), and saves a checkpoint that evaluate.py loads:
checkpoints/<name>/step<N>.ckpt and checkpoints/<name>/best.ckpt (lowest validation loss).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--code", default=str(ROOT / "data" / "_cache" / "baseline_code" / "midi2scoretransformer"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--train-set", default="train_set", help="folder under --data made by tools/train_data/phrases_to_chunks.py")
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "MIDI2ScoreTF.ckpt"))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32, help="sequences per optimiser step (as the paper)")
    ap.add_argument("--micro", type=int, default=8, help="sequences per forward pass; batch/micro = accumulation")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--mix", type=float, default=0.5, help="share of each batch drawn from our phrases")
    ap.add_argument("--val-share", type=float, default=0.08, help="share of our training pieces kept aside")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cache-jobs", type=int, default=4, help="processes for the one-time token cache")
    ap.add_argument("--smoke", action="store_true", help="a few steps only, to test the pipeline")
    return ap.parse_args()


def main():
    args = parse_args()
    code = Path(args.code).resolve()
    data = Path(args.data).resolve()
    ckpt_in = Path(args.checkpoint).resolve()
    out_dir = ROOT / "checkpoints" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(code))
    os.chdir(code)                                   # the paper's code reads ./data/ relative to itself
    warnings.filterwarnings("ignore")

    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import get_cosine_schedule_with_warmup
    import config
    from config import FEATURES
    from dataset import ASAPDataset, sha256
    from models.roformer import Roformer
    from tokenizer import MultistreamTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    log_path = out_dir / "log.jsonl"
    log_f = open(log_path, "a", encoding="utf-8")

    def log(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        log_f.write(json.dumps(kw) + "\n")
        log_f.flush()

    def say(text):
        print(text, flush=True)

    # ------------------------------------------------------------------ model
    with torch.serialization.safe_globals([config.MyModelConfig]):
        orig = torch.load(ckpt_in, map_location="cpu", weights_only=False)
        model = Roformer.load_from_checkpoint(str(ckpt_in), map_location="cpu")
    hp = orig["hyper_parameters"]["hyperparameters"]
    augment = hp["augmentations"]
    device = "cuda"
    model.to(device)

    # ------------------------------------------------------------------ data
    kept = json.loads((data / args.train_set / "index.json").read_text(encoding="utf-8"))["kept"]
    pieces = sorted({k["piece"] for k in kept})
    val_pieces = {p for p in pieces
                  if int(hashlib.sha256(p.encode()).hexdigest(), 16) % 10000 < args.val_share * 10000}
    rows = lambda keep: [dict(performance_MIDI_external=str(data / args.train_set / k["phrase"] / "performance.mid"),
                              piece=k["piece"], phrase=k["phrase"]) for k in kept if keep(k["piece"])]
    train_rows = rows(lambda p: p not in val_pieces)
    val_rows = rows(lambda p: p in val_pieces)

    class Phrases(ASAPDataset):
        """Our phrase folders in ASAP's layout, read by the paper's own __getitem__."""
        def __init__(self, rows, **kw):
            self._rows = rows
            super().__init__(data_dir="./data/", split="phrases", **kw)

        def _load_metadata(self, data_dir, split):
            return pd.DataFrame(self._rows)

    common = dict(seq_length=args.seq, padding="per-beat", cache=True)
    asap = ASAPDataset("./data/", "train", augmentations=augment, **common)
    ours = Phrases(train_rows, augmentations=augment, **common)
    ours_val = Phrases(val_rows, augmentations={}, **common)
    asap_ref = ASAPDataset("./data/", "train", augmentations={}, **common)
    say(f"ASAP train: {len(asap)} performances; ours: {len(train_rows)} phrases "
        f"({len(pieces) - len(val_pieces)} pieces), validation: {len(val_rows)} phrases ({len(val_pieces)} pieces)")
    log(event="data", asap=len(asap), ours=len(train_rows), val=len(val_rows), val_pieces=sorted(val_pieces))

    # One-time token cache (the paper's dataset.py does the same, serially).
    todo = []
    for path in list(asap.metadata["performance_MIDI_external"]) + [r["performance_MIDI_external"] for r in train_rows + val_rows]:
        p = path.replace("{ASAP}", "./data/asap-dataset")
        if not os.path.exists(os.path.join("./data/cache", f"{sha256(p + asap.id)}.pkl")):
            todo.append(p)
    if todo:
        say(f"Building the token cache for {len(todo)} performances (one time)")
        from joblib import Parallel, delayed
        Parallel(n_jobs=args.cache_jobs, backend="multiprocessing", verbose=5)(delayed(cache_one)(p, asap.id) for p in todo)

    class Mix(Dataset):
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            for _ in range(20):                  # a sample the paper's code cannot cut is skipped
                try:
                    if random.random() < args.mix:
                        return ours[random.randrange(len(ours))]
                    return asap[0]               # the train split samples its own index
                except Exception:
                    continue
            raise RuntimeError("20 unusable samples in a row")

    def worker_init(wid):
        s = args.seed * 1000 + wid + int(time.time()) % 1000
        random.seed(s)
        torch.manual_seed(s)

    n_micro = args.steps * (args.batch // args.micro)
    loader = DataLoader(Mix(n_micro * args.micro), batch_size=args.micro, num_workers=args.workers,
                        worker_init_fn=worker_init, persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)

    def fixed_batches(ds, n):
        rng_state = random.getstate(), torch.get_rng_state()
        random.seed(0)
        torch.manual_seed(0)
        items = []
        idx = list(range(len(ds)))
        for i in range(n):
            try:
                items.append(ds[idx[i % len(idx)]])
            except Exception:
                pass
        random.setstate(rng_state[0])
        torch.set_rng_state(rng_state[1])
        out = []
        for j in range(0, len(items), args.micro):
            chunk = items[j:j + args.micro]
            out.append(tuple({k: torch.stack([c[t][k] for c in chunk]) for k in chunk[0][t]} for t in (0, 1)))
        return out

    val_batches = fixed_batches(ours_val, len(ours_val))
    ref_batches = fixed_batches(asap_ref, 64)

    # ------------------------------------------------------------------ loss
    streams = [k for k, f in FEATURES.items() if f["loss_weight"] > 0 and k != "onset"]

    def loss_fn(x, y, with_acc=False):
        x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
        y = {k: v.to(device, non_blocking=True) for k, v in y.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, y)
        mask = y["pad"].bool()
        total, parts, acc = 0.0, {}, {}
        for k in streams:
            f = FEATURES[k]
            ign = f["ignore_index"]
            tgt = y[k].argmax(-1).masked_fill(~mask, ign)
            logits = out[k].float()
            valid = tgt != ign
            if valid.any():
                l = F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), ignore_index=ign)
                total = total + f["loss_weight"] * l
                parts[k] = l.item()
                if with_acc:
                    acc[k] = ((logits.argmax(-1) == tgt) & valid).sum().item() / valid.sum().item()
        lp = F.binary_cross_entropy_with_logits(out["pad"].squeeze(-1).float(), y["pad"].float())
        total = total + lp
        parts["pad"] = lp.item()
        return total, parts, acc

    @torch.no_grad()
    def evaluate(batches):
        model.eval()
        tot, n, accs = 0.0, 0, {}
        for x, y in batches:
            l, _, a = loss_fn(x, y, with_acc=True)
            tot += l.item()
            n += 1
            for k, v in a.items():
                accs.setdefault(k, []).append(v)
        model.train()
        return tot / max(n, 1), {k: round(sum(v) / len(v), 4) for k, v in accs.items()}

    # ------------------------------------------------------------------ optimiser
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in n_.lower() else decay).append(p)
    opt = torch.optim.AdamW([{"params": no_decay, "weight_decay": 0.0},
                             {"params": decay, "weight_decay": hp["weight_decay"]}],
                            lr=args.lr, betas=tuple(hp["betas"]))
    sched = get_cosine_schedule_with_warmup(opt, args.warmup, args.steps)

    def save(tag):
        ck = {k: orig[k] for k in ("hyper_parameters", "hparams_name", "pytorch-lightning_version") if k in orig}
        ck.update(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                  epoch=0, global_step=step, finetune=dict(vars(args), base=ckpt_in.name))
        path = out_dir / f"{tag}.ckpt"
        torch.save(ck, path)
        return path

    # ------------------------------------------------------------------ train
    step = 0
    v0, a0 = evaluate(val_batches)
    r0, ra0 = evaluate(ref_batches)
    say(f"step 0: val loss {v0:.4f} acc {a0}\n        ASAP ref loss {r0:.4f} acc {ra0}")
    log(event="eval", step=0, val_loss=v0, val_acc=a0, ref_loss=r0, ref_acc=ra0)
    best = v0
    accum = args.batch // args.micro
    model.train()
    t0 = time.time()
    run_loss, run_n = 0.0, 0
    it = iter(loader)
    max_steps = 5 if args.smoke else args.steps
    while step < max_steps:
        opt.zero_grad(set_to_none=True)
        parts_sum = {}
        for _ in range(accum):
            x, y = next(it)
            loss, parts, _ = loss_fn(x, y)
            (loss / accum).backward()
            run_loss += loss.item() / accum
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0) + v / accum
        if args.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        sched.step()
        step += 1
        run_n += 1
        if step % 25 == 0 or args.smoke:
            el = time.time() - t0
            say(f"step {step}/{max_steps}  loss {run_loss / run_n:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                f"{el / step:.2f} s/step  eta {el / step * (max_steps - step) / 60:.0f} min")
            log(event="train", step=step, loss=run_loss / run_n, lr=sched.get_last_lr()[0], parts=parts_sum)
            run_loss, run_n = 0.0, 0
        if step % args.eval_every == 0 or step == max_steps:
            v, a = evaluate(val_batches)
            r, ra = evaluate(ref_batches)
            path = save(f"step{step}")
            say(f"step {step}: val loss {v:.4f} acc {a}\n        ASAP ref loss {r:.4f} acc {ra}  -> {path.name}")
            log(event="eval", step=step, val_loss=v, val_acc=a, ref_loss=r, ref_acc=ra, ckpt=path.name)
            if v < best:
                best = v
                save("best")
                say(f"        new best validation loss -> best.ckpt")
    say(f"done in {(time.time() - t0) / 60:.1f} min; best validation loss {best:.4f} (step 0 was {v0:.4f})")
    log(event="done", best_val=best, val0=v0, minutes=(time.time() - t0) / 60)


def cache_one(path, ds_id):
    """Parse one performance and its score into the paper's token cache (dataset.py's format)."""
    import torch
    from dataset import sha256
    from tokenizer import MultistreamTokenizer
    pkl = os.path.join("./data/cache", f"{sha256(path + ds_id)}.pkl")
    if os.path.exists(pkl):
        return
    try:
        inp = MultistreamTokenizer.parse_midi(path)
        out = MultistreamTokenizer.parse_mxl(os.path.dirname(path) + "/xml_score.musicxml")
        torch.save((inp, out), pkl)
    except Exception as e:
        print(f"cache failed for {path}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()

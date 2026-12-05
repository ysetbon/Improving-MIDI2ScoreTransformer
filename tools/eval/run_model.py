"""Run a MIDI2ScoreTransformer checkpoint on phrase folders and score it with the paper's metrics.

Runs inside the model environment (see tools/eval/requirements.txt), with Beyer's code
(the `midi2scoretransformer` package folder of his repository) passed as --code.

    python tools/eval/run_model.py --code PATH --checkpoint CKPT --data data --set dev --name baseline

Per phrase it tokenizes performance.mid, transcribes it greedily exactly as the paper's
evaluation/run_eval.py does (chunk 512, overlap 64, top-k 1, seed 42), and computes
ScoreSimilarity and MUSTER against score.musicxml with the paper's own `eval` function.

Writes data/_eval/<name>/<set>.json with every phrase's metrics. For dev it also writes the
model's output score to data/_eval/<name>/dev/<phrase>.musicxml, for the errors thread.
For held-out it writes no output scores and prints only the totals: per-phrase held-out
numbers exist only for tools/eval/compare.py, which reports wins and mean differences.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import warnings
from pathlib import Path

MUSTER_KEYS = ["PitchER", "MissRate", "ExtraRate", "OnsetER", "OffsetER", "MeanER"]
SIM_KEYS = ["NoteDeletion", "NoteInsertion", "NoteDuration", "StaffAssignment", "StemDirection", "NoteSpelling"]
PRIMARY = ("muster", "MeanER")          # the per-phrase error used for paired comparison


def phrase_folders(data: Path, name: str, include_unchecked: bool) -> list:
    out = []
    for folder in sorted((data / name).glob("*")):
        check = folder / "check.json"
        if not (check.exists() and (folder / "performance.mid").exists()):
            continue
        status = json.loads(check.read_text(encoding="utf-8")).get("status")
        if status == "accepted" or (include_unchecked and status == "unchecked"):
            out.append(folder)
    return out


def has_stems(xml_path: Path) -> bool:
    return "<stem" in xml_path.read_text(encoding="utf-8", errors="replace")


def aggregate(rows: list) -> dict:
    """Mean over phrases, as the paper's run_eval does (counts are summed there; not used here)."""
    agg = {}
    for group, keys in (("muster", MUSTER_KEYS), ("sim", SIM_KEYS)):
        for k in keys:
            vals = [r[group][k] for r in rows if r.get(group) and r[group].get(k) is not None
                    and not (k == "StemDirection" and not r["gt_has_stems"])]
            agg[f"{group}.{k}"] = (sum(vals) / len(vals)) if vals else None
            agg[f"{group}.{k}.n"] = len(vals)
    return agg


def print_totals(name: str, set_name: str, agg: dict, n: int, failed: int) -> None:
    fmt = lambda v, scale=1: "  n/a" if v is None else f"{v * scale:5.2f}"
    print(f"\n{name} on {set_name}: {n} phrases" + (f", {failed} failed" if failed else ""))
    print("MUSTER (%):      " + " ".join(f"{k[:8]:>8s}" for k in MUSTER_KEYS))
    print("                 " + " ".join(f"{fmt(agg[f'muster.{k}']):>8s}" for k in MUSTER_KEYS))
    print("ScoreSim (%):    " + " ".join(f"{k[:8]:>8s}" for k in SIM_KEYS))
    print("                 " + " ".join(f"{fmt(agg[f'sim.{k}'], 100):>8s}" for k in SIM_KEYS))
    if agg["sim.StemDirection.n"] < n:
        print(f"StemDirection uses only the {agg['sim.StemDirection.n']} phrases whose score marks stem directions.")


def apply_metric_level(y, folder, tokenizer, postprocess, margin):
    """Rescale the output's note values if another metric level looks more like real notation."""
    import tempfile
    import music21
    from tools.rules import metric_level
    from tools.align.midi import read_performance
    with tempfile.TemporaryDirectory() as tmp:
        score = postprocess(tokenizer.detokenize_mxl(y), inPlace=True)
        score.write("musicxml", f"{tmp}/out.musicxml", makeNotation=False)
        s = music21.converter.parse(f"{tmp}/out.musicxml", forceSource=True).stripTies(preserveVoices=False)
        onsets_q = [float(n.getOffsetInHierarchy(s)) for n in s.recurse().notes]
    perf = [n.onset for n in read_performance(str(folder / "performance.mid"))[0]]
    scale, _ = metric_level.prior_scale(onsets_q, perf, margin)
    if scale == 1.0:
        return y, 1.0
    yb = {k: v.unsqueeze(0) for k, v in y.items()}
    new = metric_level.rescale(yb, scale)
    if new is None:                     # the other reading does not fit the token grid: keep the original
        return y, 1.0
    return {k: v[0] for k, v in new.items()}, scale


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, help="Beyer's midi2scoretransformer package folder")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--set", required=True, choices=["dev", "heldout", "reserve", "final"])
    ap.add_argument("--name", required=True, help="name of this variant, e.g. baseline")
    ap.add_argument("--include-unchecked", action="store_true", help="also run phrases nobody has checked yet")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--rule", default=None, choices=["metric_level"],
                    help="decoding rule applied to the output (see tools/rules/)")
    ap.add_argument("--margin", type=float, default=1.0, help="metric_level: log-density margin to change the scale")
    args = ap.parse_args()

    code = Path(args.code).resolve()
    args.checkpoint = str(Path(args.checkpoint).resolve())             # before chdir below
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # for tools.rules
    os.chdir(code)                      # the paper's code reads some files relative to itself
    warnings.filterwarnings("ignore")
    import torch
    import config
    from lightning.pytorch import seed_everything
    from models.roformer import Roformer
    from score_utils import postprocess_score
    from tokenizer import MultistreamTokenizer
    from utils import eval as paper_eval, infer

    data = Path(args.data).resolve() if Path(args.data).is_absolute() else (Path(__file__).resolve().parents[2] / args.data)
    folders = phrase_folders(data, args.set, args.include_unchecked)
    if not folders:
        sys.exit(f"No accepted phrases in {data / args.set}.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    with contextlib.redirect_stdout(io.StringIO()):
        seed_everything(42, workers=True)
    # PyTorch 2.6+ loads checkpoints with weights_only=True; allow the checkpoint's config class only.
    with torch.serialization.safe_globals([config.MyModelConfig]):
        model = Roformer.load_from_checkpoint(args.checkpoint, map_location=device)
    model.to(device)
    model.eval()

    out_dir = data / "_eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_outputs = args.set == "dev"
    if keep_outputs:
        (out_dir / args.set).mkdir(exist_ok=True)
    rows, failed, t0 = [], 0, time.time()
    for i, folder in enumerate(folders, 1):
        row = dict(phrase=folder.name, gt_has_stems=has_stems(folder / "score.musicxml"))
        try:
            x = MultistreamTokenizer.tokenize_midi(str(folder / "performance.mid"))
            with torch.no_grad():
                y = infer(x, model, overlap=64, chunk=512, kv_cache=True, verbose=False)
            n = x["pitch"].shape[0]
            y = {k: v[:n] for k, v in y.items()}       # as run_eval.py does: keep one output per input note
            if args.rule == "metric_level":
                y, row["scale"] = apply_metric_level(y, folder, MultistreamTokenizer, postprocess_score, args.margin)
            with contextlib.redirect_stdout(io.StringIO()):
                sims = paper_eval(y, str(folder / "score.musicxml"))
            row["sim"] = sims["mxl <-> gt_mxl"]
            row["muster"] = sims["muster"]
            row["error"] = (row["muster"] or {}).get(PRIMARY[1])
            if keep_outputs:
                mxl = postprocess_score(MultistreamTokenizer.detokenize_mxl(y), inPlace=True)
                mxl.write("musicxml", str(out_dir / args.set / f"{folder.name}.musicxml"), makeNotation=False)
        except Exception as e:                 # a phrase that breaks the model's code is a result too
            failed += 1
            row["error"] = None
            row["failure"] = f"{type(e).__name__}: {str(e)[:200]}"
        rows.append(row)
        if args.set != "heldout":
            err = "failed" if row["error"] is None else f"MeanER {row['error']:.2f}"
            print(f"[{i}/{len(folders)}] {folder.name}: {err}", flush=True)
        else:
            print(f"[{i}/{len(folders)}]", end="\r", flush=True)

    agg = aggregate(rows)
    result = dict(name=args.name, set=args.set, checkpoint=str(Path(args.checkpoint).name), device=device,
                  rule=args.rule, margin=args.margin if args.rule else None,
                  primary_error=".".join(PRIMARY), seconds=round(time.time() - t0, 1),
                  n=len(rows), failed=failed, aggregate=agg, phrases=rows)
    (out_dir / f"{args.set}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print_totals(args.name, args.set, agg, len(rows), failed)
    print(f"\nSaved {out_dir / (args.set + '.json')}")


if __name__ == "__main__":
    main()

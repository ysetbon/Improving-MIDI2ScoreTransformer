"""Bar-line test for the Phrase Aligner's auto-align: does a model put bar lines in the right places?

    python tools/eval/barlines.py --set dev          (from the repository root, in WSL, model venv)

Runs in Beyer's model virtualenv (as tools/eval/run_model.py). DuET must already have run
(tools/eval/run_duet.py --stage transcribe), since DuET needs a virtualenv of its own;
this script only reads its raw outputs from data/_eval/duet/raw/<set>/<phrase>/.

Per phrase, every bar line is a time in the performance (seconds):

  truth     alignment.csv: for each bar, its matched, non-grace notes with the earliest
            score onset; the bar line is the earliest performance onset among them.
  beyer     the released checkpoint, transcribed as run_model.py does (chunk 512, overlap
            64, greedy, seed 42, one output per input note). Every note whose downbeat
            token is > 0 starts a bar, and so does the first note; the bar line is that
            note's performance onset.
  beyer+rule  the same output after the kept metric_level rule (--margin 0.5), which may
            merge bars in pairs or split them in two.
  duet      DuET's bars from notes.json (bar and input_id per note) and score.npz (score
            onset per note): as for the truth, the earliest non-grace notes of each bar,
            and the earliest performance onset among them.
  duet-frames  local maxima of p_downbeat >= 0.5 in DuET's frames.csv (50 Hz), within
            +-100 ms. Also used to cross-check the note-derived DuET bar lines.

Scored on interior bar lines: the opening bar line (at the first note) is the same for
every model and would only pad the hit rate, so true bar lines are bars 2.. and predicted
bar lines within the tolerance of the first performance note are dropped. A true bar line
is hit when a predicted one lies within the tolerance (one-to-one, nearest first); every
predicted bar line left over is an extra. The bar-count ratio is predicted bars / true
bars over the whole phrase: about 0.5 means the model's bars are twice as long (note
values halved), about 2 means doubled.

Writes data/_eval/barlines/<set>.json and prints one row per phrase (dev outputs may be
read; there is no held-out option).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import statistics
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOLS = (0.070, 0.100)
MODELS = ["beyer", "beyer+rule", "duet", "duet-frames"]
PEAK_MIN, PEAK_HALF = 0.5, 5           # p_downbeat threshold, half-window in frames (5 frames = 100 ms)


def true_barlines(folder: Path):
    by_bar, bars = {}, set()
    with open(folder / "alignment.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["bar"]:
                bars.add(int(r["bar"]))
            if r["label"] != "match" or r["grace"] not in ("0", "False", "false", ""):
                continue
            by_bar.setdefault(int(r["bar"]), []).append((float(r["score_onset_q"]), float(r["perf_onset_s"])))
    lines = {}
    for b, notes in by_bar.items():
        first = min(q for q, _ in notes)
        lines[b] = min(t for q, t in notes if abs(q - first) < 1e-6)
    return lines, len(bars)


def first_onsets_per_bar(bar_of, q_of, t_of, is_grace):
    """bar -> earliest performance onset among the bar's non-grace notes with the earliest score onset."""
    groups = {}
    for b, q, t, g in zip(bar_of, q_of, t_of, is_grace):
        if not g:
            groups.setdefault(int(b), []).append((float(q), float(t)))
    out = {}
    for b, notes in groups.items():
        first = min(q for q, _ in notes)
        out[b] = min(t for q, t in notes if abs(q - first) < 1e-6)
    return out


def duet_barlines(raw: Path):
    import numpy as np
    z = np.load(raw / "score.npz", allow_pickle=False)
    records = json.loads((raw / "notes.json").read_text())
    perf = json.loads((raw / "perf_onsets.json").read_text())
    notes = z["notes"]
    if len(records) != len(notes):
        raise ValueError("notes.json and score.npz disagree on the number of notes")
    bars = [r["bar"] for r in records]
    lines = first_onsets_per_bar(bars, notes[:, 1], [perf[r["input_id"]] for r in records], notes[:, 2] == 0)
    n_bars = max(bars) - min(bars) + 1          # empty (rest-only) bars count: they are bars of the score
    # How many bars start with a note on beat 1 (otherwise the bar line falls on a later note)
    starts = z["bar_starts"]
    on_one = sum(1 for b, t in lines.items()
                 if any(abs(notes[i, 1] - starts[b]) < 1e-6 and notes[i, 2] > 0 for i in range(len(notes)) if bars[i] == b))
    return sorted(lines.values()), n_bars, on_one, len(lines)


def frame_peaks(raw: Path):
    t, p = [], []
    with open(raw / "frames.csv", newline="") as f:
        for r in csv.DictReader(f):
            t.append(float(r["performance_time_sec"]))
            p.append(float(r["p_downbeat"]))
    peaks = []
    for i, v in enumerate(p):
        lo, hi = max(0, i - PEAK_HALF), min(len(p), i + PEAK_HALF + 1)
        if v >= PEAK_MIN and v == max(p[lo:hi]) and (not peaks or t[i] - peaks[-1] > PEAK_HALF / 50):
            peaks.append(t[i])
    return peaks


def beyer_barlines(y, onsets):
    db = y["downbeat"].argmax(-1)
    starts = [0] + [i for i in range(1, len(db)) if int(db[i]) > 0]
    return [float(onsets[i]) for i in starts]


def match(true, pred, tol):
    pairs = sorted((abs(t - p), i, j) for i, t in enumerate(true) for j, p in enumerate(pred) if abs(t - p) <= tol)
    ui, uj = set(), set()
    for _, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
    return len(ui), len(pred) - len(uj)


def score_phrase(true_lines: dict, n_true_bars: int, first_note: float, pred: list, n_pred_bars: int) -> dict:
    interior_true = [t for b, t in sorted(true_lines.items()) if b != min(true_lines)]
    out = dict(true_lines=len(interior_true), pred_bars=n_pred_bars, ratio=n_pred_bars / n_true_bars)
    for tol in TOLS:
        p = [x for x in pred if x - first_note > tol]
        hits, extra = match(interior_true, p, tol)
        out[f"hits@{int(tol * 1000)}"] = hits
        out[f"extra@{int(tol * 1000)}"] = extra
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="dev", choices=["dev"])
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--code", default=str(ROOT / "data" / "_cache" / "baseline_code" / "midi2scoretransformer"))
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "MIDI2ScoreTF.ckpt"))
    ap.add_argument("--margin", type=float, default=0.5, help="metric_level margin (the kept rule uses 0.5)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    data = Path(args.data).resolve()
    code = Path(args.code).resolve()
    ckpt = str(Path(args.checkpoint).resolve())
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(ROOT))
    os.chdir(code)
    warnings.filterwarnings("ignore")
    import torch
    import config
    from lightning.pytorch import seed_everything
    from models.roformer import Roformer
    from score_utils import postprocess_score
    from tokenizer import MultistreamTokenizer
    from utils import infer
    from tools.eval.run_model import apply_metric_level, phrase_folders

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    with contextlib.redirect_stdout(io.StringIO()):
        seed_everything(42, workers=True)
    with torch.serialization.safe_globals([config.MyModelConfig]):
        model = Roformer.load_from_checkpoint(ckpt, map_location=device)
    model.to(device).eval()

    rows = []
    for folder in phrase_folders(data, args.set, False):
        row = dict(phrase=folder.name)
        true_lines, n_true = true_barlines(folder)
        midi = str(folder / "performance.mid")
        onsets = MultistreamTokenizer.parse_midi(midi)["onset"].tolist()
        first_note = min(onsets)
        row["true_bars"] = n_true
        row["true_bars_with_matched_notes"] = len(true_lines)

        x = MultistreamTokenizer.tokenize_midi(midi)
        with torch.no_grad():
            y = infer(x, model, overlap=64, chunk=512, kv_cache=True, verbose=False)
        n = x["pitch"].shape[0]
        y = {k: v[:n] for k, v in y.items()}
        pred = beyer_barlines(y, onsets)
        row["beyer"] = score_phrase(true_lines, n_true, first_note, pred, len(pred))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                yr, scale = apply_metric_level(y, folder, MultistreamTokenizer, postprocess_score, args.margin)
            pred = beyer_barlines(yr, onsets)
            row["beyer+rule"] = score_phrase(true_lines, n_true, first_note, pred, len(pred))
            row["beyer+rule"]["scale"] = scale
        except Exception as e:
            row["beyer+rule"] = dict(failure=f"{type(e).__name__}: {e}")

        raw = data / "_eval" / "duet" / "raw" / args.set / folder.name
        try:
            pred, n_bars, on_one, n_with_notes = duet_barlines(raw)
            row["duet"] = score_phrase(true_lines, n_true, first_note, pred, n_bars)
            row["duet"]["bars_with_note_on_beat_1"] = f"{on_one}/{n_with_notes}"
            peaks = frame_peaks(raw)
            row["duet-frames"] = score_phrase(true_lines, n_true, first_note, peaks, len(peaks))
            # cross-check: DuET's note-derived bar lines against its own downbeat peaks
            interior = [x for x in pred if x - first_note > TOLS[0]]
            agree, _ = match(interior, [p for p in peaks if p - first_note > TOLS[0]], TOLS[0])
            row["duet"]["agree_with_peaks@70"] = f"{agree}/{len(interior)}"
        except Exception as e:
            row["duet"] = row["duet-frames"] = dict(failure=f"{type(e).__name__}: {e}")
        rows.append(row)
        print(".", end="", flush=True)
    print()

    # ---- per-phrase table
    def cell(r, m, tol=70):
        d = r.get(m, {})
        if "failure" in d:
            return f"{'failed':>14s}"
        return f"{d[f'hits@{tol}']:>2d}/{d['true_lines']:<2d} +{d[f'extra@{tol}']:<2d} x{d['ratio']:.2f}"
    print(f"\nBar lines on {args.set}, tolerance 70 ms. Each cell: interior bar lines hit / true, +extra, x bar-count ratio")
    print(f"{'phrase':32s} {'bars':>4s} " + " ".join(f"{m:>16s}" for m in MODELS) + "   duet peaks-agree")
    for r in rows:
        print(f"{r['phrase']:32s} {r['true_bars']:>4d} " + " ".join(f"{cell(r, m):>16s}" for m in MODELS)
              + f"   {r['duet'].get('agree_with_peaks@70', '')}")

    # ---- totals
    summary = {}
    print("\nTotals (pooled over interior bar lines; phrase share = mean of per-phrase hit shares)")
    for tol in (70, 100):
        print(f"\n  tolerance {tol} ms")
        for m in MODELS:
            ok = [r[m] for r in rows if "failure" not in r.get(m, {"failure": 1})]
            hits = sum(d[f"hits@{tol}"] for d in ok)
            true = sum(d["true_lines"] for d in ok)
            extra = sum(d[f"extra@{tol}"] for d in ok)
            share = statistics.mean(d[f"hits@{tol}"] / d["true_lines"] for d in ok if d["true_lines"])
            perfect = sum(1 for d in ok if d[f"hits@{tol}"] == d["true_lines"] and d[f"extra@{tol}"] == 0)
            ratios = [d["ratio"] for d in ok]
            bins = dict(half=sum(x < 0.7 for x in ratios), right=sum(0.7 <= x <= 1.4 for x in ratios),
                        double=sum(x > 1.4 for x in ratios))
            summary[f"{m}@{tol}"] = dict(phrases=len(ok), hits=hits, true=true, hit_share=hits / true,
                                         phrase_share=share, extra=extra, perfect_phrases=perfect, ratio_bins=bins)
            print(f"    {m:12s} hit {hits:3d}/{true} = {100 * hits / true:5.1f}%  phrase share {100 * share:5.1f}%  "
                  f"extra {extra:3d}  all-right phrases {perfect:2d}/{len(ok)}  "
                  f"ratio <0.7: {bins['half']}, 0.7-1.4: {bins['right']}, >1.4: {bins['double']}")

    out = data / "_eval" / "barlines"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.set}.json").write_text(json.dumps(dict(set=args.set, tolerances_s=TOLS, margin=args.margin,
                                                          device=device, summary=summary, phrases=rows), indent=1))
    print(f"\nSaved {out / (args.set + '.json')}")


if __name__ == "__main__":
    main()

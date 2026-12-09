"""Bar-line test on the dev phrases: which model puts the bar lines where they belong?

    python tools/eval/run_duet.py          # first: DuET's outputs for dev (data/_eval/duet/dev_raw/)
    python tools/eval/barlines.py          # then: this table

For the Phrase Aligner (tools/app/), whose auto-align step has to find the bar lines of a
short phrase. Dev only: it prints one row per phrase, which is never allowed on held-out.

A bar line is timed by the performance onset of the first note of its bar, for the truth
and for both models alike:

  truth    alignment.csv: per bar, the matched score note with the smallest score onset
           (grace notes aside), and of a chord there the note played first; its perf_onset_s.
  Beyer    the released checkpoint, transcribed as tools/eval/run_model.py does (chunk 512,
           overlap 64, greedy, seed 42, one output per input note). A note whose downbeat
           token is above 0 starts a bar, under the two conditions the paper's detokenizer
           applies before it writes a bar line (not the last note; not the first of two
           flagged notes in a row that go backwards). Its bar line is that note's onset.
           The score it writes can have one bar fewer than this count: the paper's
           postprocess_score merges two short neighbouring bars when it can.
           Run twice: as released, and with the kept rule (--rule metric_level --margin 0.5).
  DuET     notes.json and score.npz: per bar, the note with the smallest written onset (grace
           notes aside; the one played first among equals); input_notes.json gives its onset
           in seconds.
           Cross-check: DuET's own downbeat frames (frames.csv, peaks of p_downbeat).

The first bar line of a phrase is left out everywhere: every model starts its first bar on
the first note, so it is always "right".

Per model and phrase:
  hit      true bar lines with a model bar line within 70 ms (and 100 ms), matched one to one
  extra    model bar lines that are at no true bar line
  bars     bars written / true bars. 0.5 means two real bars in each written bar, which is how
           Beyer's checkpoint writes a phrase at half the right note values; 2.0 the reverse.
  scale    written note values / true note values, measured on the notes themselves (the
           slope of written score time against true score time over the matched notes). It
           catches a phrase at half values whose bar count is right because the metre was
           halved too (2/4 for 4/4).

Results are also saved in data/_eval/barlines/dev.json and dev.md.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from run_model import phrase_folders  # noqa: E402

TOLERANCES = (0.070, 0.100)
VARIANTS = ("beyer", "beyer_rule", "duet")
LABELS = {"beyer": "Beyer", "beyer_rule": "Beyer + rule", "duet": "DuET", "frames": "DuET frames"}
MARGIN = 0.5                      # the kept rule's margin (results/rules.md)
SAME_NOTE = 0.003                 # seconds: the same performance note read by two MIDI readers


# ---------------------------------------------------------------- truth
def read_matches(folder: Path) -> list:
    out = []
    with open(folder / "alignment.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] == "match":
                out.append(dict(bar=int(r["bar"]), onset_q=float(r["score_onset_q"]), pitch=int(r["score_pitch"]),
                                grace=r["grace"] in ("1", "True", "true"), t=float(r["perf_onset_s"])))
    return out


def measure_starts(folder: Path) -> list:
    """Start of every measure of score.musicxml, in quarters from the phrase start."""
    from tools.align.musicxml import read_score
    measures = read_score(str(folder / "score.musicxml")).measures
    return [m.start - measures[0].start for m in measures]


def true_bars(matches: list, starts: list) -> list:
    """One entry per bar with a played note: its bar line in seconds, and whether the note sits on the downbeat."""
    bars = []
    for bar in sorted({m["bar"] for m in matches}):
        notes = [m for m in matches if m["bar"] == bar]
        notes = [m for m in notes if not m["grace"]] or notes
        first = min(m["onset_q"] for m in notes)
        head = [m for m in notes if m["onset_q"] <= first + 1e-6]
        bars.append(dict(bar=bar, time=min(m["t"] for m in head), onset_q=first,
                         on_downbeat=any(abs(first - s) < 1e-3 for s in starts)))
    return bars


# ---------------------------------------------------------------- the models' notes, one layout for both
# A written note: t (performance onset, seconds), pitch, bar (index), pos (quarters into its bar),
# onset_q (quarters from the start of the written score).
def beyer_notes(y: dict, midi_notes: list) -> tuple:
    """(written notes, indices of the notes that start a bar) from the checkpoint's token streams."""
    n = len(midi_notes)
    keep = [i for i in range(n) if float(y["pad"].reshape(-1)[i]) > 0.5]      # as detokenize_mxl does
    off = [int(y["offset"][i].argmax()) for i in keep]                         # 1/24 quarters into the bar
    db = [int(y["downbeat"][i].argmax()) for i in keep]                        # 0, or 1 + length of the bar before
    notes, starts, bar, bar_start = [], [], 0, 0.0
    for k, i in enumerate(keep):
        new_bar = (k >= 1 and k + 1 < len(keep) and db[k] >= 1
                   and not (db[k + 1] >= 1 and off[k - 1] != 0 and off[k + 1] <= off[k]))
        if new_bar:
            bar += 1
            bar_start += (db[k] - 1) / 24
            starts.append(len(notes))
        notes.append(dict(t=float(midi_notes[i].start), pitch=int(midi_notes[i].pitch), bar=bar,
                          pos=off[k] / 24, onset_q=bar_start + off[k] / 24))
    return notes, starts


def duet_notes(raw: Path) -> list:
    import numpy as np
    records = json.loads((raw / "notes.json").read_text(encoding="utf-8"))
    inputs = {n["input_id"]: n for n in json.loads((raw / "input_notes.json").read_text(encoding="utf-8"))}
    z = np.load(raw / "score.npz", allow_pickle=False)
    notes = []
    for rec, row in zip(records, z["notes"]):
        bar = int(rec["bar"])
        notes.append(dict(t=float(inputs[rec["input_id"]]["onset_s"]), pitch=int(rec["pitch"]), bar=bar,
                          pos=float(row[1] - z["bar_starts"][bar]), onset_q=float(row[1]), grace=float(row[2]) == 0))
    return notes


def first_note_bars(notes: list) -> list:
    """Bar lines of a written score: per bar, the onset in seconds of its first written note."""
    bars = []
    for bar in sorted({n["bar"] for n in notes}):
        inside = [n for n in notes if n["bar"] == bar]
        inside = [n for n in inside if not n.get("grace")] or inside      # grace notes aside, as for the truth
        first = min(n["pos"] for n in inside)
        bars.append(dict(bar=bar, time=min(n["t"] for n in inside if n["pos"] <= first + 1e-6),
                         on_downbeat=first < 1e-6))
    return bars


def downbeat_peaks(raw: Path, threshold: float) -> list:
    """Times of the local maxima of DuET's downbeat probability (50 frames a second)."""
    with open(raw / "frames.csv", newline="", encoding="utf-8") as f:
        rows = [(float(r["performance_time_sec"]), float(r["p_downbeat"])) for r in csv.DictReader(f)]
    peaks = []
    for i, (t, p) in enumerate(rows):
        near = [q for _, q in rows[max(0, i - 7):i + 8]]             # 0.14 s each side
        if p >= threshold and p == max(near) and (not peaks or t - peaks[-1] > 0.14):
            peaks.append(t)
    return peaks


# ---------------------------------------------------------------- comparing
def match_times(true: list, pred: list, tol: float) -> int:
    """Number of true times with a predicted time within tol, each predicted time used once."""
    pairs = sorted((abs(a - b), i, j) for i, a in enumerate(true) for j, b in enumerate(pred) if abs(a - b) <= tol)
    used_true, used_pred = set(), set()
    for _, i, j in pairs:
        if i not in used_true and j not in used_pred:
            used_true.add(i)
            used_pred.add(j)
    return len(used_true)


def note_value_scale(matches: list, notes: list) -> float | None:
    """Written note values / true note values: the median slope of written against true score time."""
    by_pitch = {}
    for n in notes:
        by_pitch.setdefault(n["pitch"], []).append(n)
    pairs = []
    for m in matches:
        if m["grace"]:
            continue
        near = [n for n in by_pitch.get(m["pitch"], []) if abs(n["t"] - m["t"]) <= SAME_NOTE]
        if near:
            pairs.append((m["onset_q"], min(near, key=lambda n: abs(n["t"] - m["t"]))["onset_q"]))
    pairs.sort()
    slopes = [(b2 - b1) / (a2 - a1) for k, (a1, b1) in enumerate(pairs) for a2, b2 in pairs[k + 1:] if a2 - a1 >= 1.0]
    if len(slopes) < 5:
        return None
    slopes.sort()
    return slopes[len(slopes) // 2]


def scale_class(x: float | None) -> str:
    if x is None:
        return "unknown"
    for name, target in (("right", 1.0), ("half", 0.5), ("double", 2.0)):
        if target * 0.85 <= x <= target * 1.18:
            return name
    return "other"


def judge(truth: list, bars: list, matches: list, notes: list) -> dict:
    """One model on one phrase. `truth` and `bars` are bar lists as above; the first of each is left out."""
    true_t, pred_t = [b["time"] for b in truth[1:]], [b["time"] for b in bars[1:]]
    out = dict(n_true=len(true_t), n_pred=len(pred_t),
               bars_true=truth[-1]["bar"] - truth[0]["bar"] + 1, bars_pred=bars[-1]["bar"] - bars[0]["bar"] + 1,
               scale=note_value_scale(matches, notes))
    out["bar_ratio"] = out["bars_pred"] / out["bars_true"]
    for tol in TOLERANCES:
        ms = round(tol * 1000)
        out[f"hit{ms}"] = match_times(true_t, pred_t, tol)
        out[f"extra{ms}"] = len(pred_t) - out[f"hit{ms}"]
    return out


def judge_frames(truth: list, duet_bars: list, peaks: list, last_onset: float) -> dict:
    """DuET's downbeat frames against the truth, and against DuET's own bar lines."""
    tol = TOLERANCES[0]
    first = truth[0]["time"]
    inside = [p for p in peaks if first + tol < p <= last_onset + tol]         # between the first bar line and the last note
    true_t = [b["time"] for b in truth[1:] if b["on_downbeat"]]
    own = [b["time"] for b in duet_bars[1:] if b["on_downbeat"]]
    hit = match_times(true_t, inside, tol)
    return dict(n_true=len(true_t), n_pred=len(inside), hit70=hit, extra70=len(inside) - hit,
                own_lines=len(own), own_agree=match_times(own, inside, tol))


# ---------------------------------------------------------------- report
def pct(a: int, b: int) -> str:
    return "n/a" if not b else f"{100 * a / b:.0f}%"


def table(rows: list, markdown: bool) -> list:
    def cells(r):
        out = [r["phrase"], str(r["bars_true"])]
        for v in VARIANTS:
            m = r.get(v)
            if not m:
                out += ["failed", "", "", ""]
                continue
            scale = "n/a" if m["scale"] is None else f"{m['scale']:.2f}"
            out += [f"{m['bar_ratio']:.2f}", f"{m['hit70']}/{m['n_true']}", str(m["extra70"]), scale]
        f = r.get("frames")
        out += [f"{f['hit70']}/{f['n_true']}", str(f["extra70"]), f"{f['own_agree']}/{f['own_lines']}"] if f else ["", "", ""]
        return out

    head = ["phrase", "true bars"]
    for v in VARIANTS:
        head += [f"{LABELS[v]}: bars", "hit", "extra", "scale"]
    head += ["frames: hit", "extra", "agree with DuET's bars"]
    body = [cells(r) for r in rows]
    if markdown:
        return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)] + ["| " + " | ".join(c) + " |" for c in body]
    widths = [max(len(x[i]) for x in [head] + body) for i in range(len(head))]
    return ["  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip() for line in [head] + body]


def summary(rows: list) -> list:
    lines = []
    for v in VARIANTS + ("frames",):
        got = [r[v] for r in rows if r.get(v)]
        if not got:
            continue
        n_true, n_pred = sum(m["n_true"] for m in got), sum(m["n_pred"] for m in got)
        hit70 = sum(m["hit70"] for m in got)
        share = [m["hit70"] / m["n_true"] for m in got if m["n_true"]]
        text = (f"{LABELS[v]}: {len(got)} phrases. True bar lines hit within 70 ms: {hit70} of {n_true} "
                f"({pct(hit70, n_true)}; mean per phrase {100 * sum(share) / max(len(share), 1):.0f}%)")
        if v != "frames":
            hit100 = sum(m["hit100"] for m in got)
            text += f"; within 100 ms: {hit100} of {n_true} ({pct(hit100, n_true)})"
        text += (f". Bar lines written: {n_pred}, of which extra: {n_pred - hit70} "
                 f"({pct(n_pred - hit70, n_pred)}).")
        lines.append(text)
        if v == "frames":
            own, agree = sum(m["own_lines"] for m in got), sum(m["own_agree"] for m in got)
            lines.append(f"  DuET's own bar lines that have a downbeat peak within 70 ms: {agree} of {own} ({pct(agree, own)}).")
            continue
        all_hit = sum(1 for m in got if m["hit70"] == m["n_true"] and m["extra70"] == 0)
        ratio = lambda lo, hi: sum(1 for m in got if lo <= m["bar_ratio"] <= hi)
        classes = [scale_class(m["scale"]) for m in got]
        lines.append(f"  Phrases with every bar line right and none extra: {all_hit}. "
                     f"Bar count about right (0.9 to 1.1): {ratio(0.9, 1.1)}; about half (0.4 to 0.6): {ratio(0.4, 0.6)}; "
                     f"about double (1.8 to 2.2): {ratio(1.8, 2.2)}.")
        lines.append("  Note values: " + ", ".join(f"{name} {classes.count(name)}" for name in
                                                    ("right", "half", "double", "other", "unknown") if classes.count(name)) + ".")
    for a, b in (("beyer", "duet"), ("beyer_rule", "duet")):
        both = [(r[a], r[b]) for r in rows if r.get(a) and r.get(b)]
        if both:
            more = sum(1 for x, y in both if y["hit70"] > x["hit70"])
            fewer = sum(1 for x, y in both if y["hit70"] < x["hit70"])
            lines.append(f"{LABELS[b]} against {LABELS[a]}, bar lines hit within 70 ms: more on {more} phrases, "
                         f"fewer on {fewer}, the same on {len(both) - more - fewer}.")
    return lines


# ---------------------------------------------------------------- running
def run(args) -> None:
    code = Path(args.code).resolve()
    checkpoint = str(Path(args.checkpoint).resolve())
    data = Path(args.data).resolve()
    raw_root = data / "_eval" / args.duet_name / "dev_raw"
    folders = phrase_folders(data, "dev", args.include_unchecked)
    if not folders:
        sys.exit(f"No accepted phrases in {data / 'dev'}.")
    if not raw_root.exists():
        sys.exit(f"No DuET outputs in {raw_root}: run  python tools/eval/run_duet.py --name {args.duet_name}  first.")
    info = raw_root / "transcribe.json"
    left_out = json.loads(info.read_text(encoding="utf-8")).get("excluded", []) if info.exists() else []

    sys.path.insert(0, str(code))
    os.chdir(code)                      # the paper's code reads some files relative to itself
    warnings.filterwarnings("ignore")
    import torch
    import config
    from lightning.pytorch import seed_everything
    from models.roformer import Roformer
    from score_utils import postprocess_score
    from tokenizer import MultistreamTokenizer
    from utils import infer
    from run_model import apply_metric_level

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    with contextlib.redirect_stdout(io.StringIO()):
        seed_everything(42, workers=True)
    with torch.serialization.safe_globals([config.MyModelConfig]):
        model = Roformer.load_from_checkpoint(checkpoint, map_location=device)
    model.to(device)
    model.eval()

    rows = []
    for i, folder in enumerate(folders, 1):
        matches = read_matches(folder)
        truth = true_bars(matches, measure_starts(folder))
        row = dict(phrase=folder.name, bars_true=truth[-1]["bar"] - truth[0]["bar"] + 1,
                   true_times=[round(b["time"], 4) for b in truth])
        midi = str(folder / "performance.mid")
        midi_notes = MultistreamTokenizer.midi_to_list(midi)
        x = MultistreamTokenizer.tokenize_midi(midi)
        with torch.no_grad():
            y = infer(x, model, overlap=64, chunk=512, kv_cache=True, verbose=False)
        y = {k: v[:x["pitch"].shape[0]] for k, v in y.items()}       # one output per input note
        y_rule, row["rule_scale"] = apply_metric_level(y, folder, MultistreamTokenizer, postprocess_score, MARGIN)
        for name, tokens in (("beyer", y), ("beyer_rule", y_rule)):
            notes, starts = beyer_notes(tokens, midi_notes)
            bars = [dict(bar=0, time=notes[0]["t"])] + [dict(bar=notes[s]["bar"], time=notes[s]["t"]) for s in starts]
            row[name] = judge(truth, bars, matches, notes)
            row[name]["times"] = [round(b["time"], 4) for b in bars]
        raw = raw_root / folder.name
        if folder.name in left_out:
            row["duet_note"] = "left out: its piece may be in DuET's training data"
        elif (raw / "notes.json").exists() and (raw / "input_notes.json").exists():
            notes = duet_notes(raw)
            bars = first_note_bars(notes)
            row["duet"] = judge(truth, bars, matches, notes)
            row["duet"]["times"] = [round(b["time"], 4) for b in bars]
            peaks = downbeat_peaks(raw, args.peak)
            row["frames"] = judge_frames(truth, bars, peaks, max(n["t"] for n in notes))
            row["frames"]["times"] = [round(p, 2) for p in peaks]
        else:
            row["duet_note"] = "DuET wrote no score for this phrase"
        rows.append(row)
        print(f"[{i}/{len(folders)}] {folder.name}", flush=True)

    out_dir = data / "_eval" / "barlines"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = dict(set="dev", tolerances_s=list(TOLERANCES), rule_margin=MARGIN, downbeat_peak=args.peak,
                  checkpoint=Path(checkpoint).name, duet=args.duet_name, phrases=rows)
    (out_dir / "dev.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    notes_ = [f"{r['phrase']}: {r['duet_note']}" for r in rows if r.get("duet_note")]
    legend = ("hit = true bar lines with a model bar line within 70 ms; extra = model bar lines at no true bar line; "
              "bars = bars written / true bars; scale = written / true note values. The first bar line of each "
              "phrase is left out.")
    (out_dir / "dev.md").write_text("\n".join(table(rows, True) + ["", legend, ""] + summary(rows) + notes_) + "\n",
                                    encoding="utf-8")
    print("\n" + "\n".join(table(rows, False)))
    print("\n" + legend + "\n\n" + "\n".join(summary(rows) + notes_))
    print(f"\nSaved {out_dir / 'dev.json'} and dev.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--duet-name", default="duet", help="the run_duet.py variant whose outputs are read")
    ap.add_argument("--peak", type=float, default=0.5, help="smallest downbeat probability that counts as a peak")
    ap.add_argument("--include-unchecked", action="store_true", help="also phrases nobody has checked yet")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--checkpoint", default=None, help="default: Beyer's released checkpoint")
    ap.add_argument("--code", default=None, help="Beyer's midi2scoretransformer package folder")
    ap.add_argument("--model-venv", default=str(Path.home() / ".venvs" / "midi2score-model"))
    ap.add_argument("--in-venv", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.in_venv:
        return run(args)

    import subprocess
    import evaluate                     # the repository's own setup of the model virtualenv
    if os.name == "nt":
        evaluate.wsl_relay(sys.argv[1:], script="tools/eval/barlines.py")
    data = Path(args.data).resolve()
    py = evaluate.setup_env(Path(args.model_venv))
    code = Path(args.code) if args.code else evaluate.fetch_code(data / "_cache" / "baseline_code")
    ckpt = Path(args.checkpoint) if args.checkpoint else evaluate.fetch_checkpoint(ROOT / "checkpoints" / "MIDI2ScoreTF.ckpt")
    cmd = [py, __file__, "--in-venv", "--data", data, "--duet-name", args.duet_name, "--peak", args.peak,
           "--device", args.device, "--checkpoint", ckpt, "--code", code]
    cmd += ["--include-unchecked"] if args.include_unchecked else []
    sys.exit(subprocess.run([str(c) for c in cmd]).returncode)


if __name__ == "__main__":
    main()

"""Known-answer check of tools/eval/run_duet.py and tools/eval/barlines.py, without DuET's weights.

    python -m tools.tests.duet_tools_check --data DIR      # DIR holds dev/<phrase folders>

For every phrase it writes, in DuET's own file formats, what DuET would write if it were
exactly right (taken from alignment.csv and score.musicxml), and the same score at half the
note values with the bars merged in pairs. Then it runs the two tools' scoring on both and
checks the answers:

  right score   every bar line hit, none extra, bar count and note values at 1.0; the
                downbeat frames agree; the paper's metrics run and NoteDuration is low
  half values   bar count and note values at 0.5, NoteDuration high, and MUSTER's MeanER
                unchanged (it rescales time, so it must not see the difference)

It needs both virtualenvs (DuET's for its file writers, the model's for the metrics) and
works in a temporary folder: nothing is written under DIR. DIR can be data/ (dev phrases
are open) or stand-in phrases cut from ASAP pieces. DuET's model itself is not run here.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ("performance_time_sec,p_background,p_ordinary_beat,p_downbeat,p_any_beat,"
           "phase_cos_raw,phase_sin_raw,bar_phase_0_1").split(",")


def make_fakes(dev: Path, out_root: Path) -> None:
    """Runs in DuET's virtualenv: perfect and half-value 'DuET outputs' for every phrase in dev."""
    import numpy as np
    from duet.export import write_musicxml
    from duet.midi import read_performance_midi
    from duet.score import Score
    sys.path.insert(0, str(ROOT))
    from tools.align.musicxml import read_score

    for variant in ("right", "half"):
        raw_root = out_root / "_eval" / variant / "dev_raw"
        names = []
        for folder in sorted(p for p in dev.iterdir() if (p / "alignment.csv").exists()):
            score = read_score(str(folder / "score.musicxml"))
            q0 = score.measures[0].start
            by_id = {n.id: n for n in score.notes}
            with open(folder / "alignment.csv", newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r["label"] == "match"]
            perf = read_performance_midi(folder / "performance.mid")
            notes, bars, last = [], [], (0.0, 0)
            for pitch, onset in zip(perf["ref_pitch"], perf["ref_onset"]):
                hit = [r for r in rows if int(r["score_pitch"]) == pitch and abs(float(r["perf_onset_s"]) - onset) < 0.003]
                if hit:                                  # a played score note: its true place, length and staff
                    hit = [r for r in hit if r["grace"] != "1"] or hit     # one played note can stand for a grace and a main note
                    n = by_id[hit[0]["score_id"]]
                    last = (float(n.onset - q0), n.measure)
                    notes.append([pitch, last[0], float(n.duration), 0 if n.staff <= 1 else 1])
                else:                                    # an extra note: written where the note before it is
                    notes.append([pitch, last[0], 0.25, 0])
                bars.append(last[1])
            starts = [float(m.start - q0) for m in score.measures]
            lengths = [float(m.end - m.start) for m in score.measures]
            meters = [m.time or "4/4" for m in score.measures]
            notes, bars = np.array(notes, dtype=float), np.array(bars)
            if variant == "half":                        # half the note values, two real bars in each bar
                notes[:, 1:3] /= 2
                bars = bars // 2
                lengths = [sum(lengths[k:k + 2]) / 2 for k in range(0, len(lengths), 2)]
                starts = [s / 2 for s in starts[::2]]
                meters = meters[::2]
            raw = raw_root / folder.name
            raw.mkdir(parents=True)
            n_bars = int(bars.max()) + 1
            s = Score(notes, np.array(starts[:n_bars]), np.array(lengths[:n_bars]), meters[:n_bars],
                      np.zeros(len(notes), dtype=int), np.zeros(n_bars, dtype=int))
            np.savez_compressed(raw / "score.npz", notes=s.notes, bar_starts=s.bar_starts, bar_lengths=s.bar_lengths,
                                meters=np.asarray(s.meters, dtype=str), voices=s.voices, keys=s.keys)
            write_musicxml(s, raw / "raw.musicxml")
            (raw / "notes.json").write_text(json.dumps(
                [dict(input_id=k, pitch=int(p), bar=int(b), row=[]) for k, (p, b) in enumerate(zip(notes[:, 0], bars))]))
            (raw / "input_notes.json").write_text(json.dumps(
                [dict(input_id=k, pitch=int(p), onset_s=float(t)) for k, (p, t) in enumerate(zip(perf["ref_pitch"], perf["ref_onset"]))]))
            # Downbeat frames: a peak where a written bar's first note is played, if that note is on the downbeat.
            times = np.arange(0.0, float(perf["ref_onset"].max()) + 1.0, 0.02)
            p_down = np.zeros_like(times)
            for b in np.unique(bars):
                inside = np.flatnonzero(bars == b)
                plain = inside[notes[inside, 2] > 0]             # grace notes aside
                inside = plain if len(plain) else inside
                if notes[inside, 1].min() > s.bar_starts[b] + 1e-6:
                    continue                             # the bar starts with a rest: no note marks its downbeat
                first = inside[notes[inside, 1] <= notes[inside, 1].min() + 1e-6]
                p_down = np.maximum(p_down, np.exp(-0.5 * ((times - perf["ref_onset"][first].min()) / 0.03) ** 2))
            table = np.zeros((len(times), len(COLUMNS)))
            table[:, 0], table[:, 3] = times, p_down
            with open(raw / "frames.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(COLUMNS)
                w.writerows(table.tolist())
            names.append(folder.name)
        (raw_root / "transcribe.json").write_text(json.dumps(
            dict(model=f"known answer ({variant})", device="none", seconds=0, excluded=[], phrases=[dict(phrase=n) for n in names])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="a folder holding dev/<phrase folders>")
    ap.add_argument("--duet-venv", default=str(Path.home() / ".venvs" / "duet"))
    ap.add_argument("--model-venv", default=str(Path.home() / ".venvs" / "midi2score-model"))
    ap.add_argument("--code", default=str(ROOT / "data" / "_cache" / "baseline_code" / "midi2scoretransformer"))
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "MIDI2ScoreTF.ckpt"))
    ap.add_argument("--make-fakes", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    dev = (Path(args.data) / "dev").resolve()
    if args.make_fakes:
        return make_fakes(dev, Path(args.make_fakes))

    if os.name == "nt":                                  # the metrics need Linux: run inside WSL, as evaluate.py does
        sys.path.insert(0, str(ROOT))
        import evaluate
        evaluate.wsl_relay(sys.argv[1:], script="-m tools.tests.duet_tools_check")
    duet_py, model_py = Path(args.duet_venv) / "bin" / "python", Path(args.model_venv) / "bin" / "python"
    for py in (duet_py, model_py):
        if not py.exists():
            sys.exit(f"Missing {py}: run python tools/eval/run_duet.py once to set both virtualenvs up.")
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        os.symlink(dev, tmp / "dev")
        run = lambda cmd: subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, capture_output=True, text=True)
        run([duet_py, "-m", "tools.tests.duet_tools_check", "--data", args.data, "--make-fakes", tmp])
        for variant in ("right", "half"):
            raw = tmp / "_eval" / variant / "dev_raw"
            run([model_py, ROOT / "tools/eval/run_duet.py", "--stage", "score", "--name", variant, "--data", tmp,
                 "--raw-dir", raw, "--code", args.code])
            run([model_py, ROOT / "tools/eval/barlines.py", "--in-venv", "--data", tmp, "--duet-name", variant,
                 "--code", args.code, "--checkpoint", args.checkpoint])
            scores = json.loads((tmp / "_eval" / variant / "dev.json").read_text())
            bars = json.loads((tmp / "_eval" / "barlines" / "dev.json").read_text())["phrases"]
            by_name = {r["phrase"]: r for r in scores["phrases"]}
            dur, mean_er = scores["aggregate"]["sim.NoteDuration"], scores["aggregate"]["muster.MeanER"]
            print(f"{variant}: {scores['n']} phrases, {scores['failed']} failed, MeanER {mean_er:.2f}, "
                  f"NoteDuration {100 * dur:.1f}%")
            if scores["failed"] or mean_er is None:
                problems.append(f"{variant}: the paper's metrics failed on {scores['failed']} phrases")
            for r in bars:
                d, f, name = r.get("duet"), r.get("frames"), r["phrase"]
                if not d:
                    problems.append(f"{variant} {name}: barlines.py read no DuET output")
                    continue
                want = 1.0 if variant == "right" else 0.5
                even = r["bars_true"] % 2 == 0
                if d["scale"] is None or abs(d["scale"] - want) > 0.02:
                    problems.append(f"{variant} {name}: note-value scale {d['scale']}, expected {want}")
                if variant == "right":
                    if d["hit70"] != d["n_true"] or d["extra70"] or d["bar_ratio"] != 1.0:
                        problems.append(f"{name}: right score scored {d['hit70']}/{d['n_true']} hits, "
                                        f"{d['extra70']} extra, bar ratio {d['bar_ratio']}")
                    if f["own_agree"] != f["own_lines"] or f["extra70"]:
                        problems.append(f"{name}: downbeat frames disagree with the bars they were written from")
                elif even and (d["bar_ratio"] != 0.5 or d["extra70"] or d["hit70"] != d["n_pred"]):
                    problems.append(f"{name}: half-value score scored bar ratio {d['bar_ratio']}, {d['extra70']} extra")
                if by_name[name].get("failure"):
                    problems.append(f"{variant} {name}: {by_name[name]['failure']}")
            if variant == "right":
                right = scores
            else:
                if not dur > right["aggregate"]["sim.NoteDuration"] + 0.3:
                    problems.append(f"NoteDuration does not see the halved note values ({100 * dur:.1f}%)")
                if abs(mean_er - right["aggregate"]["muster.MeanER"]) > 1.0:
                    problems.append(f"MeanER moved with the note values ({right['aggregate']['muster.MeanER']:.2f} to {mean_er:.2f})")
    print("\n".join(problems) if problems else "all checks passed")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

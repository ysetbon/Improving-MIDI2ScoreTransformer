"""Run DuET (Zeng & Wang 2026) on phrase folders and score it with the paper's metrics.

    python tools/eval/run_duet.py --set dev                  (from the repository root, in WSL)

DuET and Beyer's code need different environments, so this runs in two stages, each in
its own virtualenv, and the command above starts both:

  1. transcribe  (DuET venv, default ~/.venvs/duet; DuET installed with `pip install .`)
     Per phrase, DuET.transcribe(performance.mid) into data/_eval/duet/raw/<set>/<phrase>/
     (score.npz, notes.json, frames.csv, report.json, plus perf_onsets.json: each input
     note's onset in seconds as DuET read it, for tools/eval/barlines.py). Then the raw
     metric MusicXML, written by DuET's own `duet.export.write_musicxml` (the serializer
     the paper scored, not the tidied score.musicxml), to data/_eval/duet/<set>/<phrase>.musicxml.
  2. score  (Beyer's model venv, default ~/.venvs/midi2score-model)
     Per phrase, the paper's MUSTER and ScoreSimilarity on that MusicXML against
     score.musicxml: the same two functions Beyer's `utils.eval` calls
     (`score_similarity_normalized(est, gt, full=False)` and `muster(est, gt)`). `eval`
     itself takes token streams, so it is not called; the only step of it left out is
     Beyer's `postprocess_score`, which tidies Beyer's own detokenized output.
     Writes data/_eval/duet/<set>.json in the format tools/eval/run_model.py writes, so
     tools/eval/compare.py reads it unchanged.

Only dev is allowed: whether DuET gets a held-out run is a lead decision taken after
the dev results (results/lead.md).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "duet"
MODEL_ID = "Wayne42/DuET"


def stage_transcribe(args) -> None:
    import numpy as np
    from duet import DuET
    from duet.export import write_musicxml
    from duet.midi import read_performance_midi
    from duet.score import Score

    sys.path.insert(0, str(ROOT))
    from tools.eval.run_model import phrase_folders

    data = Path(args.data).resolve()
    folders = phrase_folders(data, args.set, False)
    raw_root = data / "_eval" / NAME / "raw" / args.set
    xml_root = data / "_eval" / NAME / args.set
    raw_root.mkdir(parents=True, exist_ok=True)
    xml_root.mkdir(parents=True, exist_ok=True)
    model = DuET.from_pretrained(MODEL_ID, device=None if args.device == "auto" else args.device)
    print(f"DuET {model.metadata.get('format')} weights {model.metadata.get('weights_sha256', '')[:12]} on {model.device}")
    for i, folder in enumerate(folders, 1):
        out = raw_root / folder.name
        if (out / "report.json").exists() and json.loads((out / "report.json").read_text()).get("status") == "complete" \
                and (xml_root / f"{folder.name}.musicxml").exists():
            print(f"[{i}/{len(folders)}] {folder.name}: done before")
            continue
        if out.exists():                    # DuET refuses an existing directory; clear a failed attempt
            for f in out.iterdir():
                f.unlink()
            out.rmdir()
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.transcribe(str(folder / "performance.mid"), str(out))
                perf = read_performance_midi(folder / "performance.mid")
            (out / "perf_onsets.json").write_text(json.dumps([float(t) for t in perf["ref_onset"]]))
            z = np.load(out / "score.npz", allow_pickle=False)
            score = Score(z["notes"], z["bar_starts"], z["bar_lengths"], [str(m) for m in z["meters"]],
                          z["voices"], z["keys"])
            write_musicxml(score, xml_root / f"{folder.name}.musicxml")
            print(f"[{i}/{len(folders)}] {folder.name}: {len(z['notes'])} notes, {len(z['bar_starts'])} bars, "
                  f"{time.time() - t0:.1f} s", flush=True)
        except Exception as e:              # a phrase DuET cannot do is a result too; stage 2 records it
            (xml_root / f"{folder.name}.musicxml").unlink(missing_ok=True)
            print(f"[{i}/{len(folders)}] {folder.name}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)


def stage_score(args) -> None:
    sys.path.insert(0, str(ROOT))
    from tools.eval.run_model import PRIMARY, aggregate, has_stems, phrase_folders, print_totals

    data = Path(args.data).resolve()
    code = Path(args.code).resolve()
    sys.path.insert(0, str(code))
    os.chdir(code)                          # as run_model.py: the paper's code reads files relative to itself
    warnings.filterwarnings("ignore")
    from muster import muster
    from utils import score_similarity_normalized

    folders = phrase_folders(data, args.set, False)
    xml_root = data / "_eval" / NAME / args.set
    rows, failed, t0 = [], 0, time.time()
    for i, folder in enumerate(folders, 1):
        row = dict(phrase=folder.name, gt_has_stems=has_stems(folder / "score.musicxml"))
        est = xml_root / f"{folder.name}.musicxml"
        try:
            if not est.exists():
                raise FileNotFoundError("DuET produced no MusicXML for this phrase (see the transcribe stage)")
            gt = str(folder / "score.musicxml")
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                row["sim"] = score_similarity_normalized(str(est), gt, full=False)
                row["muster"] = muster(str(est), gt)
            row["error"] = (row["muster"] or {}).get(PRIMARY[1])
            if row["error"] is None:
                raise ValueError("MUSTER returned no score")
        except Exception as e:
            failed += 1
            row["error"] = None
            row["failure"] = f"{type(e).__name__}: {str(e)[:200]}"
        rows.append(row)
        err = "failed" if row["error"] is None else f"MeanER {row['error']:.2f}"
        print(f"[{i}/{len(folders)}] {folder.name}: {err}", flush=True)

    agg = aggregate(rows)
    out_dir = data / "_eval" / NAME
    result = dict(name=NAME, set=args.set, checkpoint=f"{MODEL_ID} (Hugging Face)", device="see raw/*/report.json",
                  rule=None, margin=None, primary_error=".".join(PRIMARY), seconds=round(time.time() - t0, 1),
                  n=len(rows), failed=failed, aggregate=agg, phrases=rows,
                  scored_xml="duet.export.write_musicxml (raw metric XML), not the readable score.musicxml")
    (out_dir / f"{args.set}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print_totals(NAME, args.set, agg, len(rows), failed)
    print(f"\nSaved {out_dir / (args.set + '.json')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=["dev"], help="dev only (held-out is a lead decision)")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--stage", choices=["all", "transcribe", "score"], default="all")
    ap.add_argument("--duet-venv", default=str(Path.home() / ".venvs" / "duet"))
    ap.add_argument("--model-venv", default=str(Path.home() / ".venvs" / "midi2score-model"))
    ap.add_argument("--code", default=str(ROOT / "data" / "_cache" / "baseline_code" / "midi2scoretransformer"),
                    help="Beyer's midi2scoretransformer package folder (for the paper's metrics)")
    ap.add_argument("--device", default="auto", help="DuET device: auto, cpu or cuda")
    args = ap.parse_args()
    if args.stage == "transcribe":
        return stage_transcribe(args)
    if args.stage == "score":
        return stage_score(args)
    common = ["--set", args.set, "--data", args.data, "--code", args.code, "--device", args.device]
    for stage, venv in (("transcribe", args.duet_venv), ("score", args.model_venv)):
        py = Path(venv) / "bin" / "python"
        print(f"\n== {stage} ({py})", flush=True)
        if subprocess.run([str(py), __file__, "--stage", stage, *common]).returncode != 0:
            sys.exit(f"The {stage} stage failed; see above.")


if __name__ == "__main__":
    main()

"""Run DuET (Zeng & Wang 2026) on phrase folders and score it with the paper's metrics.

    python tools/eval/run_duet.py                 # dev, written as data/_eval/duet/dev.json
    python tools/eval/compare.py --set dev baseline duet

DuET is a second model, not a version of Beyer & Dai's, so this is run_model.py's twin: the
result file has the same layout, and tools/eval/compare.py reads it unchanged.

It runs in two steps, each in its own virtualenv, because DuET needs torch >= 2.5 and
Python >= 3.11 while the paper's metrics need a music21 fork and transformers 4.44.2:

  transcribe  (DuET's virtualenv, ~/.venvs/duet)
      DuET.from_pretrained(...).transcribe(performance.mid) per phrase. Kept per phrase in
      data/_eval/<name>/dev_raw/<phrase>/: DuET's own files (score.npz, notes.json,
      frames.csv, its tidied score.musicxml, score.mid, report.json), plus the two below.
      If only DuET's tidying step fails, the phrase still counts: its raw score exists.
        raw.musicxml      DuET's raw writer (duet.export.write_musicxml) on score.npz. This
                          is the file that is scored; the tidied score.musicxml is not.
        input_notes.json  pitch and onset in seconds of every input note, by input_id, for
                          tools/eval/barlines.py.
  score       (the model virtualenv of evaluate.py, ~/.venvs/midi2score-model)
      raw.musicxml against the phrase's score.musicxml with the two functions behind the
      paper's utils.eval: score_similarity_normalized (ScoreSimilarity) and muster (MUSTER).
      utils.eval itself takes the paper's token streams, so it cannot be called on DuET.

Called with no --stage, it sets up whatever is missing and runs both steps.

What the numbers can and cannot say:
  - DuET's raw writer spells every pitch with sharps and writes no stems, so NoteSpelling
    and StemDirection are not comparable with Beyer's. MeanER, NoteDuration, NoteDeletion,
    NoteInsertion and StaffAssignment are.
  - DuET was trained on Gangqinpu's training split and ASAP's (results/lead.md). A phrase
    from a piece that may be in that data does not count: list such pieces in a file and
    pass --exclude FILE (one piece id per line, e.g. chopin_op9n2); their phrases are left
    out of the result, and compare.py then pairs only the phrases both versions have.

Held-out is refused unless --lead-approved is given: whether DuET gets its one held-out
run is the lead's decision, made after the dev results (BRIEF.md). On held-out nothing but
the totals is kept or printed, as in run_model.py.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from run_model import PRIMARY, aggregate, has_stems, phrase_folders, print_totals  # noqa: E402

DUET_MODEL = "Wayne42/DuET"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def say(text: str) -> None:
    print(f"\n== {text}", flush=True)


def run(cmd: list, **kw) -> int:
    return subprocess.run([str(c) for c in cmd], **kw).returncode


def data_root(arg: str) -> Path:
    return Path(arg).resolve() if Path(arg).is_absolute() else (ROOT / arg).resolve()


def excluded_pieces(path: str | None) -> list:
    if not path:
        return []
    lines = [ln.split("#")[0].strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln]


def selected_folders(args) -> tuple:
    """(phrase folders to run, phrase names left out because their piece is excluded)."""
    folders = phrase_folders(data_root(args.data), args.set, args.include_unchecked)
    pieces = excluded_pieces(args.exclude)
    left_out = [f.name for f in folders if any(f.name == p or f.name.startswith(p + "_p") for p in pieces)]
    return [f for f in folders if f.name not in left_out], left_out


# ---------------------------------------------------------------- setting up DuET's virtualenv
def duet_python_base() -> str:
    if sys.version_info[:2] >= (3, 11):
        return sys.executable
    for name in ("python3.12", "python3.13", "python3.11"):
        if shutil.which(name):
            return shutil.which(name)
    sys.exit("DuET needs Python 3.11 or later (this is %d.%d). Install one, e.g. "
             "sudo apt-get install -y python3.12 python3.12-venv" % sys.version_info[:2])


def duet_commit(repo: Path) -> str:
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def setup_duet_env(folder: Path, repo: Path) -> Path:
    """A virtualenv with DuET installed from its clone; reinstalled when the clone's commit changes."""
    py = folder / "bin" / "python"
    if not (repo / "pyproject.toml").exists():
        sys.exit(f"No DuET clone at {repo}. Get it with:\n  git clone https://github.com/wei-zeng98/DuET {repo}")
    stamp, commit = folder / "duet.commit", duet_commit(repo)
    if py.exists() and stamp.exists() and stamp.read_text().strip() == commit:
        return py
    if not py.exists():
        say(f"Creating DuET's virtualenv in {folder}")
        base = duet_python_base()
        if run([base, "-m", "venv", folder]) != 0:
            sys.exit(f"Could not create a virtualenv with {base} (Ubuntu: sudo apt-get install -y python3-venv).")
    say(f"Installing DuET at commit {commit[:7]} (several minutes the first time)")
    run([py, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
    if run([py, "-m", "pip", "install", "--quiet", "torch", "--index-url", TORCH_CPU_INDEX]) != 0:
        print("The CPU-only PyTorch index failed; installing PyTorch from PyPI instead (larger download).")
        if run([py, "-m", "pip", "install", "--quiet", "torch"]) != 0:
            sys.exit("Installing PyTorch failed; see the messages above.")
    if run([py, "-m", "pip", "install", "--quiet", repo]) != 0:
        sys.exit(f"Installing DuET from {repo} failed; see the messages above.")
    stamp.write_text(commit)
    return py


# ---------------------------------------------------------------- step 1, in DuET's virtualenv
def transcribe(args) -> None:
    import importlib.metadata
    import numpy as np
    import torch
    from duet import DuET
    from duet.export import write_musicxml
    from duet.midi import read_performance_midi
    from duet.score import Score

    folders, left_out = selected_folders(args)
    if not folders:
        sys.exit(f"No accepted phrases in {data_root(args.data) / args.set}.")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False      # as DuET's own command line does
    torch.backends.cudnn.allow_tf32 = False
    model = DuET.from_pretrained(args.model, device=None if args.device == "auto" else args.device,
                                 local_files_only=args.offline)
    raw = Path(args.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    quiet = args.set == "heldout"
    rows, t0 = [], time.time()
    for i, folder in enumerate(folders, 1):
        out = raw / folder.name
        if out.exists():
            shutil.rmtree(out)                         # DuET refuses to write into an existing folder
        row = dict(phrase=folder.name)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    model.transcribe(folder / "performance.mid", out)
                except Exception as e:
                    # DuET writes its raw score, then tidies it for reading. Only the raw score is
                    # scored, so a failure in the tidying step does not fail the phrase.
                    if not all((out / name).exists() for name in ("score.npz", "notes.json", "frames.csv")):
                        raise
                    row["tidy_failure"] = f"{type(e).__name__}: {str(e)[:200]}"
                z = np.load(out / "score.npz", allow_pickle=False)
                score = Score(z["notes"], z["bar_starts"], z["bar_lengths"], [str(m) for m in z["meters"]],
                              z["voices"], z["keys"])
                write_musicxml(score, out / "raw.musicxml")
                perf = read_performance_midi(folder / "performance.mid")
            notes = [dict(input_id=k, pitch=int(p), onset_s=round(float(on), 6), offset_s=round(float(off), 6))
                     for k, (p, on, off) in enumerate(zip(perf["ref_pitch"], perf["ref_onset"], perf["ref_offset"]))]
            (out / "input_notes.json").write_text(json.dumps(notes) + "\n", encoding="utf-8")
            row.update(notes=len(notes), bars=int(len(z["bar_starts"])))
        except Exception as e:                         # a phrase DuET cannot write is a result too
            row["failure"] = f"{type(e).__name__}: {str(e)[:200]}"
        rows.append(row)
        if quiet:
            print(f"[{i}/{len(folders)}]", end="\r", flush=True)
        else:
            print(f"[{i}/{len(folders)}] {folder.name}: " +
                  (row.get("failure") or f"{row['notes']} notes in {row['bars']} bars") +
                  ("; DuET's tidied score.musicxml failed (not scored, so no matter)" if "tidy_failure" in row else ""),
                  flush=True)
    info = dict(model=str(args.model), weights_sha256=model.metadata.get("weights_sha256"),
                bundle_format=model.metadata.get("format"), device=str(model.device),
                duet_package=importlib.metadata.version("duet-score"), duet_commit=args.duet_commit,
                torch=torch.__version__, python=sys.version.split()[0],
                seconds=round(time.time() - t0, 1), excluded=left_out, phrases=rows)
    (raw / "transcribe.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    failed = sum(1 for r in rows if "failure" in r)
    print(f"\nDuET wrote {len(rows) - failed} of {len(rows)} phrases" +
          (f"; {len(left_out)} left out by --exclude" if left_out else "") + ".")


# ---------------------------------------------------------------- step 2, in the model virtualenv
def score(args) -> None:
    code = Path(args.code).resolve()
    sys.path.insert(0, str(code))
    os.chdir(code)                                     # the paper's code reads some files relative to itself
    warnings.filterwarnings("ignore")
    from muster import muster                          # the two calls inside the paper's utils.eval
    from utils import score_similarity_normalized

    data = data_root(args.data)
    folders, left_out = selected_folders(args)
    raw = Path(args.raw_dir)
    info = json.loads((raw / "transcribe.json").read_text(encoding="utf-8"))
    failures = {r["phrase"]: r["failure"] for r in info["phrases"] if "failure" in r}
    out_dir = data / "_eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_outputs = args.set == "dev"
    if keep_outputs:
        (out_dir / args.set).mkdir(exist_ok=True)
    rows, failed, t0 = [], 0, time.time()
    for i, folder in enumerate(folders, 1):
        row = dict(phrase=folder.name, gt_has_stems=has_stems(folder / "score.musicxml"))
        est, gt = raw / folder.name / "raw.musicxml", folder / "score.musicxml"
        try:
            if not est.exists():
                raise RuntimeError("DuET wrote no score: " + failures.get(folder.name, "not transcribed"))
            with contextlib.redirect_stdout(io.StringIO()):
                row["sim"] = score_similarity_normalized(str(est), str(gt), full=False)
                row["muster"] = muster(str(est), str(gt))
            row["error"] = (row["muster"] or {}).get(PRIMARY[1])
            if keep_outputs:
                shutil.copyfile(est, out_dir / args.set / f"{folder.name}.musicxml")
        except Exception as e:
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
    duet = {k: info.get(k) for k in ("model", "weights_sha256", "bundle_format", "duet_package", "duet_commit",
                                     "torch", "python")}
    result = dict(name=args.name, set=args.set, checkpoint=f"DuET {info.get('model')}", device=info.get("device"),
                  rule=None, margin=None, primary_error=".".join(PRIMARY),
                  seconds=round(time.time() - t0 + info.get("seconds", 0), 1),
                  n=len(rows), failed=failed, aggregate=agg, phrases=rows, duet=duet, excluded=left_out,
                  note="NoteSpelling and StemDirection are not comparable: DuET's raw writer spells with "
                       "sharps and writes no stems.")
    (out_dir / f"{args.set}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print_totals(args.name, args.set, agg, len(rows), failed)
    if left_out:
        print(f"{len(left_out)} phrases left out by --exclude (pieces that may be in DuET's training data).")
    print(f"\nSaved {out_dir / (args.set + '.json')}")


# ---------------------------------------------------------------- both steps
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="dev", choices=["dev", "heldout", "reserve", "final"])
    ap.add_argument("--name", default="duet", help="name of this variant in data/_eval/")
    ap.add_argument("--data", default="data")
    ap.add_argument("--stage", default="all", choices=["all", "transcribe", "score"])
    ap.add_argument("--exclude", default=None, help="file of piece ids whose phrases do not count (one per line)")
    ap.add_argument("--include-unchecked", action="store_true", help="also run phrases nobody has checked yet")
    ap.add_argument("--lead-approved", action="store_true", help="needed for any set but dev (see above)")
    ap.add_argument("--model", default=DUET_MODEL, help="Hugging Face repository or a local model folder")
    ap.add_argument("--offline", action="store_true", help="use only DuET weights already downloaded")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--duet-repo", default=str(ROOT.parent / "DuET"), help="DuET's clone")
    ap.add_argument("--duet-venv", default=str(Path.home() / ".venvs" / "duet"))
    ap.add_argument("--model-venv", default=str(Path.home() / ".venvs" / "midi2score-model"))
    ap.add_argument("--code", default=None, help="Beyer's midi2scoretransformer package folder")
    ap.add_argument("--raw-dir", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--duet-commit", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.set != "dev" and not args.lead_approved:
        sys.exit(f"Refusing to run DuET on {args.set}: only dev is open. A run on another set is the lead's "
                 "decision (BRIEF.md, results/lead.md); pass --lead-approved once it is made.")
    if args.stage == "transcribe":
        return transcribe(args)
    if args.stage == "score":
        return score(args)

    import evaluate                                    # the repository's own setup of the model virtualenv
    if os.name == "nt":
        evaluate.wsl_relay(sys.argv[1:], script="tools/eval/run_duet.py")
    data = data_root(args.data)
    if not selected_folders(args)[0]:
        sys.exit(f"No accepted phrases in {data / args.set}.")
    duet_py = setup_duet_env(Path(args.duet_venv), Path(args.duet_repo))
    model_py = evaluate.setup_env(Path(args.model_venv))
    code = Path(args.code) if args.code else evaluate.fetch_code(data / "_cache" / "baseline_code")
    out_dir = data / "_eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = args.set == "dev"                           # only dev outputs may be kept and read
    raw = out_dir / f"{args.set}_raw" if keep else Path(tempfile.mkdtemp(prefix=".raw_", dir=out_dir))
    common = ["--set", args.set, "--name", args.name, "--data", data, "--raw-dir", raw]
    common += ["--exclude", Path(args.exclude).resolve()] if args.exclude else []
    common += ["--include-unchecked"] if args.include_unchecked else []
    common += ["--lead-approved"] if args.lead_approved else []
    try:
        say(f"DuET writes {args.set}")
        if run([duet_py, __file__, "--stage", "transcribe", *common, "--model", args.model, "--device", args.device,
                "--threads", args.threads, "--duet-commit", duet_commit(Path(args.duet_repo)),
                *(["--offline"] if args.offline else [])]) != 0:
            sys.exit("DuET's step failed; see above.")
        say(f"Scoring {args.name} on {args.set} with the paper's metrics")
        if run([model_py, __file__, "--stage", "score", *common, "--code", code]) != 0:
            sys.exit("Scoring failed; see above.")
    finally:
        if not keep:
            shutil.rmtree(raw, ignore_errors=True)
    print(f"\nCompare:  python tools/eval/compare.py --set {args.set} baseline {args.name}"
          f"\n          python tools/eval/compare.py --set {args.set} metric_v3 {args.name}")


if __name__ == "__main__":
    main()

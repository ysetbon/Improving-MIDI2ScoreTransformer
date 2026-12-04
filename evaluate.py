"""One command to score a model on the phrase sets with the paper's metrics.

    python evaluate.py                          # baseline checkpoint on dev and held-out
    python evaluate.py --sets heldout --name my_fix --checkpoint checkpoints/my_fix.ckpt

It makes a virtualenv for the model (separate from the data tools: the paper's code needs
its own music21 fork and an older transformers), fetches Beyer's code at a pinned commit
and his released checkpoint, then runs tools/eval/run_model.py on each set. Results go to
data/_eval/<name>/<set>.json. Held-out prints totals only.

The MUSTER metric is C++ built with g++ and run through bash, so on Windows this script
runs itself inside WSL (Windows Subsystem for Linux). It tells you how to set WSL up the
first time.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE_REPO = "https://github.com/TimFelixBeyer/MIDI2ScoreTransformer"
CODE_COMMIT = "115432bda16ca16e0fec2e9465788f2ba369971f"
CKPT_URL = "https://github.com/TimFelixBeyer/MIDI2ScoreTransformer/releases/download/v0.0.1/MIDI2ScoreTF.ckpt"
CKPT_SHA256 = "7b8ec6e3da365b97443fb67a8f0b37d63997e93c152d665d43cb2011245db638"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"   # phrases are short; the CPU is enough
WSL_DISTRO = "Ubuntu-24.04"


def say(text: str) -> None:
    print(f"\n== {text}", flush=True)


def run(cmd: list, **kw) -> int:
    return subprocess.run([str(c) for c in cmd], **kw).returncode


# ---------------------------------------------------------------- Windows: hand over to WSL
def wsl_relay(argv: list, script: str = "evaluate.py") -> None:
    if not shutil.which("wsl"):
        sys.exit(wsl_help("WSL is not installed."))
    distros = subprocess.run(["wsl", "-l", "-q"], capture_output=True).stdout.decode("utf-16-le", "ignore")
    names = [d.strip().strip("\x00") for d in distros.splitlines() if d.strip().strip("\x00")]
    if WSL_DISTRO not in names:
        sys.exit(wsl_help(f"WSL has no {WSL_DISTRO} yet (found: {', '.join(names) or 'none'})."))
    repo = subprocess.run(["wsl", "-d", WSL_DISTRO, "wslpath", "-a", str(ROOT).replace("\\", "/")],
                          capture_output=True, text=True).stdout.strip()
    check = "command -v g++ >/dev/null && python3 -c 'import ensurepip' 2>/dev/null"
    if run(["wsl", "-d", WSL_DISTRO, "bash", "-lc", check]) != 0:
        sys.exit(wsl_help("Ubuntu in WSL still needs a compiler and Python's venv module.", setup_only=True))
    args = " ".join("'" + a.replace("'", "'\\''") + "'" for a in argv)
    say(f"Running inside WSL ({WSL_DISTRO})")
    sys.exit(run(["wsl", "-d", WSL_DISTRO, "bash", "-lc", f"cd '{repo}' && python3 {script} {args}"]))


def wsl_help(problem: str, setup_only: bool = False) -> str:
    steps = [] if setup_only else [
        f"  1. In PowerShell as administrator:  wsl --install -d {WSL_DISTRO}",
        "     Restart Windows when asked, then open Ubuntu from the Start menu once and choose a user name and password.",
    ]
    steps.append(f"  {1 if setup_only else 2}. In PowerShell:  wsl -d {WSL_DISTRO} -- sudo apt-get install -y python3-venv python3-dev g++ git")
    steps.append(f"  {2 if setup_only else 3}. Run this again:  python evaluate.py")
    return f"\n{problem}\nThe paper's MUSTER metric needs Linux, so on Windows this runs inside WSL. One-time setup:\n" + "\n".join(steps)


# ---------------------------------------------------------------- Linux / macOS
def venv_python(folder: Path) -> Path:
    return folder / "bin" / "python"


def model_python() -> str:
    """A Python from 3.10 to 3.12: the paper's pinned tokenizers has no wheels for 3.13+."""
    if (3, 10) <= sys.version_info[:2] <= (3, 12):
        return sys.executable
    for name in ("python3.12", "python3.11", "python3.10"):
        if shutil.which(name):
            return shutil.which(name)
    sys.exit("The model needs Python 3.10 to 3.12 (this is %d.%d). Install one, e.g. "
             "sudo apt-get install -y python3.12 python3.12-venv" % sys.version_info[:2])


def setup_env(folder: Path) -> Path:
    py = venv_python(folder)
    reqs = ROOT / "tools" / "eval" / "requirements.txt"
    stamp = folder / "requirements.sha256"
    digest = hashlib.sha256(reqs.read_bytes()).hexdigest()
    if py.exists() and stamp.exists() and stamp.read_text().strip() == digest:
        return py
    if not shutil.which("g++"):
        sys.exit("g++ is needed to build the MUSTER metric: install it (Ubuntu: sudo apt-get install -y g++).")
    if not py.exists():
        say(f"Creating the model virtualenv in {folder}")
        base = model_python()
        if run([base, "-m", "venv", folder]) != 0:
            sys.exit(f"Could not create a virtualenv with {base} (Ubuntu: sudo apt-get install -y python3-venv).")
    say("Installing the model and the paper's metrics (several minutes the first time)")
    run([py, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
    if run([py, "-m", "pip", "install", "--quiet", "torch", "--index-url", TORCH_CPU_INDEX]) != 0:
        print("The CPU-only PyTorch index failed; installing PyTorch from PyPI instead (larger download).")
        if run([py, "-m", "pip", "install", "--quiet", "torch"]) != 0:
            sys.exit("Installing PyTorch failed; see the messages above.")
    if run([py, "-m", "pip", "install", "--quiet", "-r", reqs]) != 0:
        sys.exit("Installing tools/eval/requirements.txt failed; see the messages above.")
    stamp.write_text(digest)
    return py


def fetch_code(dest: Path) -> Path:
    pkg = dest / "midi2scoretransformer"
    if (dest / ".git").exists():
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head == CODE_COMMIT:
            return pkg
    say("Fetching the paper's code at its pinned commit")
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        run(["git", "init", "-q", dest])
    if run(["git", "-C", dest, "fetch", "-q", "--depth", "1", CODE_REPO, CODE_COMMIT]) != 0 or \
            run(["git", "-C", dest, "checkout", "-q", "FETCH_HEAD"]) != 0:
        sys.exit(f"Could not fetch {CODE_REPO} at {CODE_COMMIT}.")
    return pkg


def fetch_checkpoint(dest: Path) -> Path:
    def ok(path: Path) -> bool:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest() == CKPT_SHA256
    if dest.exists() and ok(dest):
        return dest
    say("Downloading the released checkpoint (390 MB)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(CKPT_URL, tmp)
    if not ok(tmp):
        tmp.unlink()
        sys.exit("The downloaded checkpoint does not match the expected checksum.")
    tmp.replace(dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["dev", "heldout"], choices=["dev", "heldout", "reserve", "final"])
    ap.add_argument("--name", default="baseline", help="name of the variant being scored")
    ap.add_argument("--checkpoint", default=None, help="default: Beyer's released checkpoint")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--venv", default=str(Path.home() / ".venvs" / "midi2score-model"))
    args, extra = ap.parse_known_args()
    if os.name == "nt":
        wsl_relay(sys.argv[1:])
    py = setup_env(Path(args.venv))
    code = fetch_code(Path(args.data) / "_cache" / "baseline_code")
    ckpt = Path(args.checkpoint) if args.checkpoint else fetch_checkpoint(ROOT / "checkpoints" / "MIDI2ScoreTF.ckpt")
    for set_name in args.sets:
        say(f"Scoring {args.name} on {set_name}")
        if run([py, ROOT / "tools" / "eval" / "run_model.py", "--code", code, "--checkpoint", ckpt,
                "--data", args.data, "--set", set_name, "--name", args.name, *extra]) != 0:
            sys.exit(f"Scoring {set_name} failed; see above.")
    if args.name != "baseline":
        print(f"\nCompare with the baseline:  python tools/eval/compare.py --set heldout baseline {args.name}")


if __name__ == "__main__":
    main()

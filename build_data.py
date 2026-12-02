"""One command to build and review the phrase test set.

    python build_data.py                         # everything
    python build_data.py --pieces chopin_op9n2   # one piece first, to prove it works

It makes a virtualenv in .venv-data, installs what the data tools need (with
GPU PyTorch when an NVIDIA card is found), builds the phrases, writes the review
page and opens it. Run it again any time: finished steps are skipped, and
downloads and transcriptions are cached.

Extra arguments are passed to tools/build_phrases.py (--sets, --pieces,
--device, --mscore, --max-recordings). Needs Python 3.10+ and MuseScore 3 or 4.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"     # the RTX 5050 needs CUDA 12.8 or newer
TRANSKUN = "transkun==2.0.1"


def say(text: str) -> None:
    print(f"\n== {text}", flush=True)


def run(cmd: list, **kw) -> int:
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, **kw).returncode


def venv_python(folder: Path) -> Path:
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def setup(folder: Path) -> Path:
    py = venv_python(folder)
    if not py.exists():
        say(f"Creating the virtualenv {folder.name}")
        venv.EnvBuilder(with_pip=True).create(folder)
    reqs = ROOT / "tools" / "requirements.txt"
    stamp = folder / "requirements.sha256"
    digest = hashlib.sha256(reqs.read_bytes()).hexdigest()
    if stamp.exists() and stamp.read_text().strip() == digest:
        return py
    say("Installing the data tools (a few minutes the first time)")
    run([py, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
    if shutil.which("nvidia-smi"):
        print("NVIDIA GPU found: installing PyTorch for CUDA 12.8", flush=True)
        if run([py, "-m", "pip", "install", "--quiet", "torch", "torchaudio", "--index-url", TORCH_INDEX]) != 0:
            print("GPU PyTorch did not install; transcription will run on the CPU instead.", flush=True)
    else:
        print("No NVIDIA GPU found: transcription will run on the CPU (about half the length of the audio).",
              flush=True)
    if run([py, "-m", "pip", "install", "--quiet", "--prefer-binary", "-r", reqs]) != 0:
        sys.exit("Installing tools/requirements.txt failed; see the pip messages above.")
    # --no-deps skips ncls, which Transkun lists but only uses for training (see requirements.txt).
    if run([py, "-m", "pip", "install", "--quiet", "--no-deps", TRANSKUN]) != 0:
        sys.exit(f"Installing {TRANSKUN} failed; see the pip messages above.")
    check_imports(py)
    stamp.write_text(digest)
    return py


def check_imports(py: Path) -> None:
    """Load every compiled library once, so a blocked or broken one shows up now, not mid-build."""
    code = "import numpy, scipy, torch, torchaudio, music21, partitura, parangonar, verovio, mido, yt_dlp, transkun.transcribe"
    proc = subprocess.run([str(py), "-c", code], cwd=ROOT, capture_output=True, text=True)
    if proc.returncode == 0:
        return
    print(proc.stderr[-1500:])
    if "Application Control" in proc.stderr or "blocked" in proc.stderr.lower():
        sys.exit("\nWindows blocked one of the installed libraries (Smart App Control or an App Control policy).\n"
                 "See the README section 'If Windows blocks a library' in tools/README.md.")
    sys.exit("\nThe data tools installed but do not load; see the error above.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--venv", default=str(ROOT / ".venv-data"), help="virtualenv folder to create or reuse")
    ap.add_argument("--data", default=str(ROOT / "data"), help="output folder (default: data)")
    ap.add_argument("--no-open", action="store_true", help="do not open the review page in the browser")
    args, build_args = ap.parse_known_args()
    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10 or newer is needed; this is {sys.version.split()[0]}.")
    py = setup(Path(args.venv))

    if "--mscore" not in build_args:
        found = subprocess.run([str(py), "-c", "from tools.fetch.scores import find_mscore; print(find_mscore() or '')"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if not found:
            sys.exit("\nMuseScore was not found. Install MuseScore 4 from https://musescore.org/download "
                     "and run this again,\nor pass its location: python build_data.py --mscore PATH")
        print(f"MuseScore: {found}", flush=True)

    say("Building the phrases (scores, YouTube audio, Transkun, alignment)")
    if run([py, "-m", "tools.build_phrases", "--data", args.data, *build_args]) != 0:
        sys.exit("\nThe build stopped with an error (above). Fix it and run this again; finished work is kept.")

    say("Writing the review page")
    run([py, "-m", "tools.fixer.review", "--data", args.data])
    page = Path(args.data) / "review" / "index.html"
    report = Path(args.data) / "build_report.md"
    print(f"\nReport:      {report}\nReview page: {page}")
    print('After reviewing, download checks.json from the page and run:\n'
          f'  "{py}" -m tools.fixer.apply_checks checks.json --by "Your Name"')
    built = [p for p in Path(args.data).glob("*/*/performance.mid") if p.parts[-3] not in ("_cache", "review")]
    if not built:
        print("\nNo phrase was built. The report above says why for each piece.")
    if page.exists() and built and not args.no_open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()

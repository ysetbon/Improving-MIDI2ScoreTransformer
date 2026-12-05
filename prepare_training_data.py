"""One command to assemble the training data in the paper's training format.

    python prepare_training_data.py

1. ASAP, the paper's own training data: fetches Beyer's ASAP fork at the paper's commit
   and the ACPAS metadata, and runs the paper's chunker.py on its training split, which
   writes <performance>_chunks.json next to each performance MIDI.
2. Our training phrases: converts every clean phrase in data/train/ (built by
   `python build_data.py --manifest data/train_manifest.json --report-name train_report`)
   into the same layout in data/train_set/, leaving unclean ones out
   (tools/train_data/phrases_to_chunks.py says what "clean" means).

It ends with a summary of how much training data there is. It uses the same model
environment as evaluate.py, so on Windows it runs inside WSL.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import evaluate as ev

ROOT = Path(__file__).resolve().parent
ASAP_REPO = "https://github.com/TimFelixBeyer/asap-dataset"
ASAP_COMMIT = "8cba199e15931975542010a7ea2ff94a6fc9cbee"
ACPAS_REPO = "https://github.com/cheriell/ACPAS-dataset"

CHUNK_ASAP = r'''
import json, os, sys
sys.path.insert(0, ".")
from joblib import Parallel, delayed
import chunker
from dataset import ASAPDataset
chunker.annotations = json.load(open("data/asap-dataset/asap_annotations.json"))
q = ASAPDataset("./data/", "train")
todo, done, notes = [], 0, 0
for i in range(len(q.metadata)):
    m = q.metadata.iloc[i]["performance_MIDI_external"].replace("{ASAP}", "./data/asap-dataset")
    save = m.replace(".mid", "_chunks.json")
    if os.path.exists(save):
        done += 1
    else:
        todo.append((m, os.path.join(os.path.dirname(m), "xml_score.musicxml"), save))
print(f"{len(q.metadata)} training performances; {done} already chunked, {len(todo)} to go", flush=True)
Parallel(n_jobs=int(sys.argv[1]), backend="multiprocessing", verbose=5)(delayed(chunker.handle_file)(a, b, c) for a, b, c in todo)
ok = [m for m in q.metadata["performance_MIDI_external"]
      if os.path.exists(m.replace("{ASAP}", "./data/asap-dataset").replace(".mid", "_chunks.json"))]
print(f"ASAP: {len(ok)} of {len(q.metadata)} training performances have chunks "
      f"({q.metadata.piece_id.nunique()} pieces)")
'''


def git_at(url: str, commit: str | None, dest: Path) -> None:
    if (dest / ".git").exists():
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if commit is None or head == commit:
            return
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        ev.run(["git", "init", "-q", dest])
    ref = commit or "HEAD"
    if ev.run(["git", "-C", dest, "fetch", "-q", "--depth", "1", url, ref]) != 0 or \
            ev.run(["git", "-C", dest, "checkout", "-q", "FETCH_HEAD"]) != 0:
        sys.exit(f"Could not fetch {url} at {ref}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--venv", default=str(Path.home() / ".venvs" / "midi2score-model"))
    ap.add_argument("--jobs", type=int, default=2, help="worker processes for chunking (each needs ~2 GB of memory)")
    ap.add_argument("--skip-asap", action="store_true")
    args = ap.parse_args()
    if os.name == "nt":
        ev.wsl_relay(sys.argv[1:], script="prepare_training_data.py")
    py = ev.setup_env(Path(args.venv))
    data = Path(args.data).resolve()
    code_root = data / "_cache" / "baseline_code"
    code = ev.fetch_code(code_root)
    if not args.skip_asap:
        ev.say("Fetching ASAP (the paper's fork and commit) and the ACPAS metadata")
        git_at(ASAP_REPO, ASAP_COMMIT, code / "data" / "asap-dataset")
        acpas = data / "_cache" / "acpas"
        git_at(ACPAS_REPO, None, acpas)
        (code / "data" / "ACPAS-dataset").mkdir(parents=True, exist_ok=True)
        for f in ("metadata_R.csv", "metadata_S.csv"):
            (code / "data" / "ACPAS-dataset" / f).write_bytes((acpas / f).read_bytes())
        ev.say("Chunking ASAP's training split with the paper's chunker.py")
        if ev.run([py, "-c", CHUNK_ASAP, str(args.jobs)], cwd=code) != 0:
            sys.exit("Chunking ASAP failed; see above.")
    if (data / "train").exists():
        ev.say("Converting our training phrases")
        if ev.run([py, ROOT / "tools" / "train_data" / "phrases_to_chunks.py", "--code", code, "--data", data]) != 0:
            sys.exit("Converting the training phrases failed; see above.")
    else:
        print(f"\nNo {data / 'train'} yet: build the training phrases first "
              "(python build_data.py --manifest data/train_manifest.json --report-name train_report).")
    index = data / "train_set" / "index.json"
    if index.exists():
        kept = json.loads(index.read_text(encoding="utf-8"))["kept"]
        print(f"Our phrases: {len(kept)} clean training phrases from {len({k['piece'] for k in kept})} pieces.")


if __name__ == "__main__":
    main()

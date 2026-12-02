"""Write a fake performance MIDI for every piece (for a dry run without audio).

    python -m tools.tests.make_synthetic_performances OUT_DIR
    python -m tools.build_phrases --performance-dir OUT_DIR --data SOME_SCRATCH_DIR

Never build the real data/ folders from these: they are for testing the tools.
"""
import json
import sys
from pathlib import Path

from tools.align.midi import write_performance
from tools.align.musicxml import read_score
from tools.tests.synthetic import perform

ROOT = Path(__file__).resolve().parents[2]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for piece in json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))["pieces"]:
        full = read_score(str(ROOT / "data" / "_cache" / "scores" / f"{piece['id']}.musicxml"))
        notes, _ = perform(full, seed=7)
        write_performance(str(out / f"{piece['id']}.mid"), [(n.onset, n.offset, n.pitch, n.velocity) for n in notes])
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])

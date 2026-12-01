"""Leakage checks.

1. Test pieces must not be in ASAP. The Beyer & Dai checkpoint was trained,
   validated and tested on ASAP only (its dataset.py keeps `source == "ASAP"`),
   so ASAP is everything it has seen.
2. Training pieces must not be test pieces (data/test_pieces.txt).

    python -m tools.fetch.leakage                      # check the manifest against ASAP
    python -m tools.fetch.leakage --train "Chopin | Nocturne in E-flat major, Op. 9 No. 2"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ASAP's works per composer as catalogue numbers, read off tools/fetch/asap_pieces.txt.
# A composer who is in ASAP but missing here (Haydn) is reported for a check by hand.
ASAP_CATALOG = {
    "Bach": ["BWV 846", "BWV 848", "BWV 854", "BWV 856", "BWV 857", "BWV 858", "BWV 860", "BWV 862", "BWV 863",
             "BWV 864", "BWV 865", "BWV 866", "BWV 867", "BWV 868", "BWV 870", "BWV 873", "BWV 874", "BWV 875",
             "BWV 876", "BWV 880", "BWV 883", "BWV 884", "BWV 885", "BWV 887", "BWV 888", "BWV 889", "BWV 891",
             "BWV 892", "BWV 893", "BWV 971"],
    "Balakirev": ["Islamey"],
    "Beethoven": ["Op. 2", "Op. 7", "Op. 10", "Op. 13", "Op. 14", "Op. 22", "Op. 26", "Op. 27", "Op. 28", "Op. 31",
                  "Op. 53", "Op. 54", "Op. 57", "Op. 78", "Op. 81a", "Op. 90", "Op. 101", "Op. 106", "Op. 109",
                  "Op. 110", "Op. 111"],
    "Brahms": ["Op. 118"],
    "Chopin": ["Op. 10", "Op. 20", "Op. 23", "Op. 25", "Op. 31", "Op. 35", "Op. 38", "Op. 39", "Op. 47", "Op. 52",
               "Op. 53", "Op. 57", "Op. 58", "Op. 60"],
    "Debussy": ["Pour le piano", "Images, Book 1"],
    "Glinka": ["The Lark"],
    "Liszt": ["S. 161", "S. 171", "S. 145", "S. 141", "S. 244", "S. 514", "S. 178", "S. 139"],
    "Mozart": ["K. 475", "K. 310", "K. 331", "K. 332"],
    "Prokofiev": ["Op. 11"],
    "Rachmaninoff": ["Op. 23", "Op. 32"],
    "Ravel": ["Gaspard de la nuit", "Miroirs", "Pavane pour une infante defunte"],
    "Schubert": ["D. 899", "D. 935", "D. 780", "D. 664", "D. 894", "D. 760"],
    "Schumann": ["Op. 18", "Op. 16", "Op. 7"],
    "Scriabin": ["Op. 8", "Op. 53"],
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def asap_composers() -> set:
    lines = (Path(__file__).parent / "asap_pieces.txt").read_text(encoding="utf-8").splitlines()
    return {ln.split("/")[0] for ln in lines if ln and not ln.startswith("#")}


def check_against_asap(piece: dict) -> str | None:
    """Return a reason if the piece (or its whole opus) is in ASAP, else None."""
    composer, catalog = piece["composer"], piece.get("catalog", "")
    if composer not in asap_composers():
        return None
    if composer not in ASAP_CATALOG:
        return f"{composer} is in ASAP but has no catalogue list here: check by hand"
    if not catalog:
        return f"{composer} is in ASAP and the piece has no `catalog` to compare"
    if _norm(catalog) in {_norm(c) for c in ASAP_CATALOG[composer]}:
        return f"{composer} {catalog} is in ASAP"
    return None


def test_pieces() -> list:
    rows = []
    for line in (ROOT / "data" / "test_pieces.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            rows.append([c.strip() for c in line.split("|")])
    return rows


def check_training_piece(composer: str, work: str) -> list:
    """Test-set rows that share the composer and the work title (or its catalogue number)."""
    hits = []
    cat = re.search(r"(op\.?\s*\d+\w*|bwv\s*\d+|k\.?\s*\d+|l\.?\s*\d+|d\.?\s*\d+|hob\.?\s*\S+)", work.lower())
    for row in test_pieces():
        if _norm(row[0]) != _norm(composer):
            continue
        same_title = _norm(row[1]) in _norm(work) or _norm(work) in _norm(row[1])
        same_catalog = cat and _norm(cat.group(1)) in _norm(row[1])
        if same_title or same_catalog:
            hits.append(" | ".join(row))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.json"))
    ap.add_argument("--train", help='a candidate training piece: "Composer | Work"')
    args = ap.parse_args()
    if args.train:
        composer, work = [c.strip() for c in args.train.split("|", 1)]
        hits = check_training_piece(composer, work)
        for h in hits:
            print("TEST PIECE:", h)
        print("leak" if hits else "not a test piece")
        sys.exit(1 if hits else 0)
    bad = 0
    pieces = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["pieces"]
    for piece in pieces:
        reason = check_against_asap(piece)
        if reason:
            bad += 1
            print(f"LEAK {piece['id']}: {reason}")
    print(f"{len(pieces) - bad} of {len(pieces)} pieces are outside ASAP")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

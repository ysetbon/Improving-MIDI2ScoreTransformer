"""Build a manifest of extra held-out pieces from score collections not used so far.

    python -m tools.fetch.make_heldout_manifest --mirror data/_cache/mirror --out data/heldout2_manifest.json

Proposed 2026-12-05 (laptop): the held-out set has 27 phrases, too few to tell a real gain of
the size ft01 showed from luck. This adds pieces for a larger held-out set. The lead decides
whether they join data/heldout/; until then they are built into a separate data root.

Pieces come from DCML collections (pinned commits below) that no earlier manifest used. A
piece is left out when
  - its work (composer and catalogue number) is in ASAP (tools.fetch.leakage.check_against_asap),
  - its work is in data/test_pieces.txt (any set), or
  - its work is in a training manifest (data/train_manifest*.json): a whole work stays on one side.
Each kept piece gets --phrases 8-bar ranges spread over the piece (as the training manifest
places them) and up to three YouTube recordings whose titles name the catalogue number.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

from tools.align.musicxml import read_score
from tools.fetch import scores
from tools.fetch.find_recordings import search
from tools.fetch.leakage import _norm, check_against_asap, check_training_piece, test_pieces
from tools.fetch.make_train_manifest import phrase_ranges, pick_recordings

ROOT = Path(__file__).resolve().parents[2]
LICENSE = "CC BY-NC-SA 4.0"
# repo -> (commit, composer, catalogue for the whole collection or None, query stem, must-match patterns)
COLLECTIONS = {
    "DCMLab/schumann_kinderszenen": ("ee929c1556bc937fe1ea7303cac4476e37caa4d1", "Schumann", "Op. 15",
                                     "Schumann Kinderszenen Op 15", [r"op\.?\s*15\b|kinderszenen"]),
    "DCMLab/tchaikovsky_seasons": ("5af15033c5f9c282f38fcf71234b86349e61e8c3", "Tchaikovsky", "Op. 37a",
                                   "Tchaikovsky The Seasons Op 37a", [r"op\.?\s*37|seasons|saisons|времена"]),
    "DCMLab/dvorak_silhouettes": ("f228006fcd8696c809cfc8e701ed215cec3d07f1", "Dvorak", "Op. 8",
                                  "Dvorak Silhouettes Op 8", [r"op\.?\s*8\b|silhouet|siluety"]),
    "DCMLab/chopin_mazurkas": ("5931135e614985023b96de2a291c74b7ef90b287", "Chopin", None, "Chopin Mazurka", None),
    "DCMLab/debussy_childrens_corner": ("f4bf168540a369a360550c9136fe2954cc8402d5", "Debussy", "L. 113",
                                        "Debussy Children's Corner", [r"children'?s\s*corner"]),
    "DCMLab/debussy_suite_bergamasque": ("322ece590e536924308a551a69d9c1520248d3d5", "Debussy", "L. 75",
                                         "Debussy Suite bergamasque", [r"bergamasque"]),
    "DCMLab/debussy_deux_arabesques": ("acf40ce6ec0da1175c767bfaef4b5fde63f3d7e4", "Debussy", "L. 66",
                                       "Debussy Arabesque", [r"arabesque"]),
    "DCMLab/debussy_preludes": ("1d3d5d2fad9bc80029bce10aa8af486efe983b7f", "Debussy", None, "Debussy Prelude", None),
    "DCMLab/debussy_estampes": ("7fff184fb6a24eaeb9923c69fe5ae058db92f29a", "Debussy", "L. 100",
                                "Debussy Estampes", None),
    "DCMLab/bartok_bagatelles": ("c6221f6ecb4dbcd476e827f6bf8705bdcb15c8a9", "Bartok", "Op. 6",
                                 "Bartok 14 Bagatelles Op 6", None),
}
CHILDRENS_CORNER = ["Doctor Gradus ad Parnassum", "Jimbo's Lullaby", "Serenade for the Doll", "The Snow is Dancing",
                    "The Little Shepherd", "Golliwogg's Cakewalk"]


def rows(repo_dir: Path) -> list:
    csv.field_size_limit(10 ** 8)
    with open(repo_dir / "metadata.tsv", encoding="utf-8", newline="") as f:
        out = list(csv.DictReader(f, delimiter="\t"))
    for r in out:
        r["_name"] = r.get("piece") or r.get("fname")
    return out


def candidates(mirror: Path) -> list:
    out = []
    for repo, (commit, composer, catalog, query, must) in COLLECTIONS.items():
        d = mirror / repo.lower()
        for r in sorted(rows(d), key=lambda r: r["_name"]):
            name, path = r["_name"], f"MS3/{r['_name']}.mscx"
            if not (d / path).exists():
                continue
            mvt_no = r.get("movementNumber") or ""
            mvt = (r.get("movementTitle") or "").strip()
            if repo.endswith("chopin_mazurkas"):
                m = re.search(r"op(\d+)-(\d+)", name)
                if not m:          # posthumous mazurkas without an opus number: no reliable catalogue match
                    continue
                op, no = m.group(1), m.group(2)
                pid, cat = f"chopinmaz_op{op}n{no}", f"Op. {op}"
                work, movement = f"Mazurka Op. {op} No. {no}", ""
                q, mm = f"Chopin Mazurka Op {op} No {no} piano", [rf"op\.?\s*{op}\b", rf"(no\.?|n°|nr\.?|#)\s*{no}\b"]
            elif repo.endswith("childrens_corner"):
                k = int(re.search(r"-(\d+)_", name).group(1))
                pid, cat, work, movement = f"debussy_l113_{k}", catalog, "Children's Corner, L. 113", CHILDRENS_CORNER[k - 1]
                q, mm = f"{query} {movement} piano", must
            elif repo.endswith("arabesques"):
                k = int(re.search(r"-(\d+)_", name).group(1))
                pid, cat, work, movement = f"debussy_l66_{k}", catalog, "Deux arabesques, L. 66", f"Arabesque No. {k}"
                q, mm = f"Debussy Arabesque No {k} piano", must + [rf"(no\.?|n°|nr\.?|#)\s*{k}\b|{['premi', 'deuxi'][k - 1]}"]
            elif repo.endswith("debussy_preludes") or repo.endswith("debussy_estampes"):
                m = re.match(r"l(\d+)-(\d+)_[a-z]+_([a-z]+)", name)
                L, k, word = int(m.group(1)), int(m.group(2)), m.group(3)
                book = {117: "Preludes, Book 1", 123: "Preludes, Book 2", 100: "Estampes"}[L]
                pid, cat, work, movement = f"debussy_l{L}_{k}", f"L. {L}", f"{book}, L. {L}", f"No. {k} ({word})"
                q = f"Debussy {'Estampes' if L == 100 else 'Prelude'} {word} piano"
                mm = [rf"\b{word}"]
            elif repo.endswith("bartok_bagatelles"):
                k = int(re.search(r"n(\d+)", name).group(1))
                pid, cat, work, movement = f"bartok_op6n{k}", catalog, "14 Bagatelles, Op. 6", f"{k}. {mvt}"
                q, mm = f"{query} No {k} piano", [r"op\.?\s*6\b|bagatel", rf"(no\.?|n°|nr\.?|#)\s*{k}\b"]
            else:
                slug = repo.split("/")[1].split("_")[0]
                pid = f"{slug}_{re.sub(r'[^a-z0-9]+', '', name.lower())}"
                title = {"dvorak": "Silhouettes", "debussy": "Suite bergamasque"}.get(slug, r.get("workTitle") or "")
                cat, work, movement = catalog, f"{title}, {catalog}", f"{mvt_no}. {mvt}".strip(". ")
                q, mm = f"{query} {mvt} piano".replace("  ", " "), must
            out.append(dict(id=pid, set="heldout", composer=composer, work=work, movement=movement, catalog=cat,
                            score=dict(repo=repo, commit=commit, path=path, license=LICENSE),
                            query=q, must_match=mm))
    return out


def same_test_work(c: dict) -> bool:
    """Stricter than check_training_piece: also any test row (any set) of the same composer whose
    work names this piece's catalogue number (Op. 6 = op6, L. 75 = l75), however it is spaced."""
    if check_training_piece(c["composer"], c["work"]):
        return True
    compact = lambda s: re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())
    cat = compact(c["catalog"])
    for row in test_pieces():
        if compact(row[0]) == compact(c["composer"]) and re.search(rf"{cat}(?![0-9])", compact(row[1])):
            return True
    return False


def training_works() -> set:
    works = set()
    for f in (ROOT / "data").glob("train_manifest*.json"):
        for p in json.loads(f.read_text(encoding="utf-8"))["pieces"]:
            works.add((p["composer"].lower(), re.sub(r"[^a-z0-9]", "", (p.get("catalog") or p["work"]).lower())))
    return works


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mirror", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "heldout2_manifest.json"))
    ap.add_argument("--phrases", type=int, default=2, help="phrases per piece (the test set uses 2)")
    ap.add_argument("--no-search", action="store_true")
    args = ap.parse_args()
    mirror = Path(args.mirror)
    train = training_works()
    cands = candidates(mirror)
    print(f"{len(cands)} candidate pieces", flush=True)
    kept, why = [], {}
    for c in cands:
        key = (c["composer"].lower(), re.sub(r"[^a-z0-9]", "", c["catalog"].lower()))
        reason = (check_against_asap(c) or ("test work" if same_test_work(c) else None)
                  or ("training work" if key in train else None))
        if reason:
            why[reason.split(":")[0]] = why.get(reason.split(":")[0], 0) + 1
            continue
        try:
            full = read_score(str(scores.prepare(c, ROOT / "data" / "_cache" / "scores", mirror=mirror)))
        except Exception as e:
            why["score failed"] = why.get("score failed", 0) + 1
            print(f"  skip {c['id']}: score failed ({str(e)[:80]})")
            continue
        ranges = phrase_ranges(full, args.phrases)
        if not ranges:
            why["no clean 8-bar range"] = why.get("no clean 8-bar range", 0) + 1
            continue
        recs = []
        if not args.no_search:
            try:
                recs = pick_recordings(search(c["query"], 15), c["must_match"])
            except Exception as e:
                print(f"  search failed for {c['id']}: {e}")
            time.sleep(3)
            if not recs:
                why["no recording"] = why.get("no recording", 0) + 1
                continue
        c = dict(c, phrases=[dict(id=f"{c['id']}_h{i + 1}", measures=[a, b],
                                  bars=f"{full.measures[a].number}-{full.measures[b].number}")
                             for i, (a, b) in enumerate(ranges)], recordings=recs)
        c.pop("must_match")
        c.pop("query")
        kept.append(c)
        print(f"  {c['id']}: {len(ranges)} phrases, {len(recs)} recordings", flush=True)
        Path(args.out).write_text(json.dumps(dict(about=ABOUT, pieces=kept), indent=1, ensure_ascii=False), encoding="utf-8")
    Path(args.out).write_text(json.dumps(dict(about=ABOUT, pieces=kept), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"left out: {why}")
    print(f"{len(kept)} pieces, {sum(len(p['phrases']) for p in kept)} phrases -> {args.out}")


ABOUT = ("Proposed extra held-out pieces (2026-12-05, laptop): scores pinned to a commit, 8-bar phrase ranges "
         "(0-based measure indices, inclusive) and YouTube candidates. None is in ASAP, the test set or a training "
         "manifest. Built by tools/fetch/make_heldout_manifest.py into a separate data root until the lead decides.")


if __name__ == "__main__":
    sys.exit(main())

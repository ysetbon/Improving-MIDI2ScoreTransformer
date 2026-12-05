"""Build data/train_manifest.json: training pieces, their scores, phrase ranges and YouTube candidates.

    python -m tools.fetch.make_train_manifest --mirror /path/to/clones [--per-collection N] [--no-search]

Training pieces come from the same pinned score collections as the test set, with every
test work left out entirely: a work that has any movement in data/test_pieces.txt is
excluded as a whole, matched by source file and by catalogue number (labels in the
sources are not always right, so titles alone are not trusted).

For each piece: the score is converted, phrases of 8 full bars are placed every 8 bars
wherever tools.align.phrase.validate_range accepts them (no repeat or volta inside, no
tie into the first bar), up to --phrases per piece spread over the piece, and YouTube is
searched for recordings whose title names the catalogue number. Pieces with no such
recording are dropped: no recording is better than a doubtful one.

The search needs YouTube; the rest works offline from local clones (--mirror).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from tools.align.musicxml import read_score
from tools.align.phrase import full_bars, validate_range
from tools.fetch import scores
from tools.fetch.find_recordings import search
from tools.fetch.leakage import check_training_piece

ROOT = Path(__file__).resolve().parents[2]
SHA = {
    "craigsapp/scarlatti-keyboard-sonatas": "567731b13020802a422bd5aa49347ee3dac3ea25",
    "pl-wnifc/humdrum-chopin-first-editions": "95dfb105c1669c72d10b04088566154f12d3dc1c",
    "craigsapp/joplin": "ad0840eb97e89fac7e89a94325a3d7526b0dc200",
    "craigsapp/mozart-piano-sonatas": "0f1f49d914494f8461709b2a2642153bb240c6da",
    "DCMLab/grieg_lyric_pieces": "91a304563521f3f273b8c0aadec1ce2ede2d1384",
    "DCMLab/bach_en_fr_suites": "9cd6d362ed8246ed8edfc425944862ed88ddf1a5",
}
LICENSE = {"craigsapp": "CC BY-NC-SA 4.0", "DCMLab": "CC BY-NC-SA 4.0", "pl-wnifc": "CC BY 4.0"}
BAD_WORDS = re.compile(r"tutorial|synthesia|lesson|how to|easy|slow|guitar|harp\b|harpsichord|clavecin|cembalo|"
                       r"orchestra|violin|cello|flute|cover|remix|lofi|midi|organ|accordion|marimba|hour|playlist|"
                       r"complete|full album|analysis|masterclass|learn|beginner|arr\.|arrang|duet|4 hands|four hands|"
                       r"jazz|metal|music box|relax|sleep|study music|#shorts|karaoke|backing|quartet|trio|band|"
                       r"kalimba|animation|visuali[sz]|sheet music|score video|piano roll|reaction|lecture|chords",
                       re.I)


def kern_header(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("!!!"):
            key, _, value = line[3:].partition(":")
            out.setdefault(key.strip(), value.strip())
        elif line.startswith("**"):
            out["_spines"] = line.split("\t").count("**kern")
            break
    return out


def dcml_rows(repo_dir: Path) -> dict:
    lines = (repo_dir / "metadata.tsv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    return {row.split("\t")[0]: dict(zip(head, row.split("\t"))) for row in lines[1:]}


def candidates(mirror: Path, test_files: set, test_scarlatti: set) -> list:
    out = []

    def add(pid, composer, work, movement, catalog, repo, path, query, must):
        if (repo, path) in test_files:
            return
        out.append(dict(id=pid, set="train", composer=composer, work=work, movement=movement, catalog=catalog,
                        score=dict(repo=repo, commit=SHA[repo], path=path, license=LICENSE[repo.split("/")[0]]),
                        query=query, must_match=must))

    # Chopin first editions: one edition per piece, piano only (two kern spines).
    repo = "pl-wnifc/humdrum-chopin-first-editions"
    seen = set()
    genres = ["mazurka", "mazourka", "nocturne", "valse", "waltz", "polonaise", "impromptu", "etude", "étude",
              "prelude", "prélude", "ballade", "scherzo", "rondo", "berceuse", "barcarolle", "fantaisie", "bolero",
              "tarantelle", "ecossaise", "écossaise", "marche", "sonate", "variations", "allegro"]
    canon = {"mazourka": "Mazurka", "valse": "Waltz", "étude": "Etude", "prélude": "Prelude", "écossaise": "Ecossaise",
             "sonate": "Sonata"}
    for f in sorted((mirror / repo.lower() / "kern").glob("*.krn")):
        m = re.match(r"^(\d{3})(?:_\d+)?-", f.name)
        if not m or "piano" in f.name or "violin" in f.name or "violoncello" in f.name:
            continue
        opus = int(m.group(1))
        num_m = re.search(r"-(\d{3})(?:-[a-z-]+)?\.krn$", f.name)
        num = int(num_m.group(1)) if num_m else 1
        if (opus, num) in seen:
            continue
        h = kern_header(f)
        if h.get("_spines") != 2:
            continue
        otl = (h.get("OTL") or "").lower()
        genre = next((canon.get(g, g.capitalize()) for g in genres if g in otl), None)
        if genre is None:
            continue
        seen.add((opus, num))
        many = num_m is not None
        title = f"{genre} Op. {opus}" + (f" No. {num}" if many else "")
        add(f"chopin_op{opus}n{num}", "Chopin", title, "", f"Op. {opus}", repo, f"kern/{f.name}",
            f"Chopin {genre} Op {opus}" + (f" No {num}" if many else "") + " piano",
            [rf"op\.?\s*{opus}\b"] + ([rf"(no\.?|n°|nr\.?|#)\s*{num}\b"] if many else []))

    # Scarlatti (craigsapp edition), skipping every K number used in the test set.
    repo = "craigsapp/scarlatti-keyboard-sonatas"
    for f in sorted((mirror / repo.lower() / "kern").glob("*.krn")):
        k = int(re.search(r"K(\d+)", f.name).group(1))
        if k in test_scarlatti:
            continue
        h = kern_header(f)
        add(f"scarlatti_k{k}", "Scarlatti", (h.get("OTL") or f"Sonata K. {k}"), "", f"K. {k}", repo, f"kern/{f.name}",
            f"Scarlatti Sonata K {k} piano", [rf"\bk\.?\s*{k}\b|\bkk\.?\s*{k}\b"])

    # Joplin rags.
    repo = "craigsapp/joplin"
    for f in sorted((mirror / repo.lower() / "kern").glob("*.krn")):
        title = kern_header(f).get("OTL") or f.stem
        add(f"joplin_{f.stem}", "Joplin", title, "", title, repo, f"kern/{f.name}", f"Scott Joplin {title} piano",
            [re.escape(title.split()[0].lower())])

    # Mozart sonatas (whole sonatas used in the test set are skipped through test_files).
    repo = "craigsapp/mozart-piano-sonatas"
    for f in sorted((mirror / repo.lower() / "kern").glob("sonata*-[0-9].krn")):
        h = kern_header(f)
        kno = re.sub(r"<[^>]+>", "", h.get("SCT1", "")).replace("K", "").strip()
        kno = re.sub(r"^\d\s+", "", kno)
        mvt = int(f.stem.split("-")[1])
        if not re.match(r"^\d+$", kno):
            continue
        ordinal = {1: "1st", 2: "2nd", 3: "3rd"}.get(mvt, f"{mvt}th")
        add(f"mozart_k{kno}_{mvt}", "Mozart", f"{h.get('OTL', 'Piano Sonata')}, K. {kno}", f"{mvt}. movement",
            f"K. {kno}", repo, f"kern/{f.name}", f"Mozart Piano Sonata K {kno} {ordinal} movement",
            [rf"\bk\.?\s*v?\.?\s*{kno}\b"])

    # Grieg Lyric Pieces and Bach suites (DCML).
    for repo, prefix in (("DCMLab/grieg_lyric_pieces", "grieg"), ("DCMLab/bach_en_fr_suites", "bach")):
        meta = dcml_rows(mirror / repo.lower())
        for name, row in sorted(meta.items()):
            path = f"MS3/{name}.mscx"
            if not (mirror / repo.lower() / path).exists() or "Agrements" in name:
                continue
            work, number, mvt = row.get("workTitle", ""), row.get("workNumber", ""), row.get("movementTitle", "")
            if prefix == "grieg":
                op = re.search(r"\d+", number).group(0)
                no = int(row.get("movementNumber") or 0)
                add(f"grieg_op{op}n{no}", "Grieg", f"{work}, {number}", f"{no}. {mvt}", number, repo, path,
                    f"Grieg {mvt} Op {op} No {no} piano", [rf"op\.?\s*{op}\b"])
            else:
                bwv = re.search(r"BWV(\d+)", name).group(1)
                add(f"bach_bwv{bwv}_{name.split('_', 1)[1].lower()}", "Bach", f"{work}, BWV {bwv}", mvt, f"BWV {bwv}",
                    repo, path, f"Bach {work} BWV {bwv} {mvt} piano", [rf"bwv\.?\s*{bwv}\b"])
    return out


def phrase_ranges(full, n_max: int) -> list:
    ms = full.measures
    start = 1 if (ms[0].implicit or ms[0].number == "0") else 0
    good = []
    for m0 in range(start, len(ms) - 8, 8):
        m1 = m0 + 7
        if not validate_range(full, m0, m1) and full_bars(full, m0, m1) == 8:
            good.append((m0, m1))
    if len(good) <= n_max:
        return good
    step = len(good) / n_max
    return [good[int(i * step)] for i in range(n_max)]


def pick_recordings(rows: list, must: list, k: int = 3) -> list:
    out = []
    for r in rows:
        title = r.get("title") or ""
        if not r.get("duration") or not 40 <= r["duration"] <= 1500 or BAD_WORDS.search(title):
            continue
        if all(re.search(p, title, re.I) for p in must):
            out.append(dict(url=f"https://www.youtube.com/watch?v={r['id']}", title=title, channel=r.get("channel"),
                            duration_s=int(r["duration"])))
        if len(out) >= k:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mirror", required=True, help="folder holding local clones as <owner>/<repo> (lower case)")
    ap.add_argument("--out", default=str(ROOT / "data" / "train_manifest.json"))
    ap.add_argument("--per-collection", type=int, default=40, help="pieces kept per composer")
    ap.add_argument("--phrases", type=int, default=4, help="phrases per piece")
    ap.add_argument("--no-search", action="store_true", help="skip YouTube (recordings left empty)")
    ap.add_argument("--base", default=None, help="manifest whose pieces are reused (default: --out)")
    ap.add_argument("--extend", action="store_true",
                    help="also give reused pieces every other clean 8-bar range on the same grid, up to --phrases; "
                         "added phrases are named <piece>_m<first bar> so existing _t<n> ids keep their bars")
    args = ap.parse_args()
    mirror = Path(args.mirror)
    test = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))["pieces"]
    test_files = {(p["score"]["repo"], p["score"]["path"]) for p in test}
    test_scarlatti = {int(re.search(r"(\d+)", p["catalog"]).group(1)) for p in test if p["composer"] == "Scarlatti"}
    # Whole Mozart sonatas in the test set: skip every movement of the same sonata file.
    for p in test:
        if p["score"]["repo"] == "craigsapp/mozart-piano-sonatas":
            stem = Path(p["score"]["path"]).stem.split("-")[0]
            for f in (mirror / p["score"]["repo"].lower() / "kern").glob(f"{stem}-*.krn"):
                test_files.add((p["score"]["repo"], f"kern/{f.name}"))
    cands = candidates(mirror, test_files, test_scarlatti)
    print(f"{len(cands)} candidate pieces before leakage and range checks", flush=True)

    existing = {}
    base = Path(args.base or args.out)
    if base.exists():
        existing = {p["id"]: p for p in json.loads(base.read_text(encoding="utf-8"))["pieces"]}
    kept, per = [], {}
    for c in cands:
        if per.get(c["composer"], 0) >= args.per_collection:
            continue
        hits = check_training_piece(c["composer"], c["work"])
        if hits:
            print(f"  skip {c['id']}: same work as test piece {hits[0]}")
            continue
        if c["id"] in existing and existing[c["id"]].get("recordings"):
            p = existing[c["id"]]
            if args.extend:
                try:
                    full = read_score(str(scores.prepare(c, ROOT / "data" / "_cache" / "scores", mirror=mirror)))
                    have = {tuple(ph["measures"]) for ph in p["phrases"]}
                    extra = [dict(id=f"{c['id']}_m{full.measures[a].number}", measures=[a, b],
                                  bars=f"{full.measures[a].number}-{full.measures[b].number}")
                             for a, b in phrase_ranges(full, args.phrases) if (a, b) not in have]
                    p = dict(p, phrases=p["phrases"] + extra[:max(0, args.phrases - len(p["phrases"]))])
                    print(f"  {c['id']}: {len(p['phrases'])} phrases (reused, +{len(p['phrases']) - len(have)})", flush=True)
                except Exception as e:
                    print(f"  {c['id']}: kept as is, score failed ({str(e)[:80]})")
            kept.append(p)
            per[c["composer"]] = per.get(c["composer"], 0) + 1
            continue
        try:
            full = read_score(str(scores.prepare(c, ROOT / "data" / "_cache" / "scores", mirror=mirror)))
        except Exception as e:
            print(f"  skip {c['id']}: score failed ({str(e)[:80]})")
            continue
        ranges = phrase_ranges(full, args.phrases)
        if not ranges:
            print(f"  skip {c['id']}: no clean 8-bar range")
            continue
        recs = []
        if not args.no_search:
            try:
                recs = pick_recordings(search(c["query"], 15), c["must_match"])
            except Exception as e:
                print(f"  search failed for {c['id']}: {e}")
            time.sleep(3)
            if not recs:
                print(f"  skip {c['id']}: no recording title names the catalogue number")
                continue
        c = dict(c, phrases=[dict(id=f"{c['id']}_t{i + 1}", measures=[a, b],
                                  bars=f"{full.measures[a].number}-{full.measures[b].number}")
                             for i, (a, b) in enumerate(ranges)], recordings=recs)
        c.pop("must_match")
        kept.append(c)
        per[c["composer"]] = per.get(c["composer"], 0) + 1
        print(f"  {c['id']}: {len(ranges)} phrases, {len(recs)} recordings", flush=True)
        Path(args.out).write_text(json.dumps(dict(about=ABOUT, pieces=kept), indent=1, ensure_ascii=False), encoding="utf-8")
    Path(args.out).write_text(json.dumps(dict(about=ABOUT, pieces=kept), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(kept)} training pieces, {sum(len(p['phrases']) for p in kept)} phrases -> {args.out}")


ABOUT = ("Training pieces (never a test work): scores pinned to a commit, 8-bar phrase ranges (0-based measure "
         "indices, inclusive) and YouTube candidates whose titles name the catalogue number. Built by "
         "tools/fetch/make_train_manifest.py; phrases are built into data/train/ by tools/build_phrases.py.")


if __name__ == "__main__":
    sys.exit(main())

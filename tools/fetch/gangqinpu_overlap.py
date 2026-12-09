"""Which of our test pieces may be in DuET's training data?

DuET (Zeng & Wang 2026) was trained on the training split of Gangqinpu (17,773 score and
performance pairs from a sheet-music site, classical pieces included) plus ASAP's. Our test
pieces are all outside ASAP, so the open question is Gangqinpu. Its list of pieces is the
metadata file of the dataset on Hugging Face (Wayne42/gangqinpu, gangqinpu_meta_v1.0.0.csv,
with columns sample_id, split, title, composer, genre, ...). The dataset is gated: accept
its licence on the dataset page with a Hugging Face account, then download that file.

    python -m tools.fetch.gangqinpu_overlap --csv gangqinpu_meta_v1.0.0.csv
    python -m tools.fetch.gangqinpu_overlap --csv ... --write-exclude data/_eval/duet/exclude.txt

For every piece in data/test_pieces.txt it lists the Gangqinpu rows outside the test split
whose title and composer name the same composer and the same work (catalogue number, or a
nickname such as "Clair de lune"; Chinese names included). Rows in Gangqinpu's own test
split are not training data and are left out.

This is a search by name, so read the result as "may be" and "not found", never as proof:
  - a hit can be another piece with a similar name; the titles are printed for a look;
  - no hit can be a piece under a title this search does not know. A composer with many
    rows and no hit deserves a look by hand (the composer's row count is printed).
A phrase from a piece that may be in the training data does not count for DuET:
--write-exclude writes those piece ids for tools/eval/run_duet.py --exclude.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COMPOSERS = {
    "Scarlatti": ["scarlatti", "斯卡拉蒂"], "Bach": ["bach", "巴赫"], "Mozart": ["mozart", "莫扎特"],
    "Chopin": ["chopin", "肖邦", "萧邦"], "Schumann": ["schumann", "舒曼"], "Grieg": ["grieg", "格里格"],
    "Tchaikovsky": ["tchaikovsky", "tschaikowsky", "chaikovsky", "柴可夫斯基"], "Debussy": ["debussy", "德彪西"],
    "Joplin": ["joplin", "乔普林"], "Bartok": ["bartok", "bartók", "巴托克"],
    "Dvorak": ["dvorak", "dvořák", "德沃夏克", "德沃扎克"],
}
# Names a work goes by besides its catalogue number (lower case; matched after normalising).
NICKNAMES = {
    "clair de lune": ["clair de lune", "clairdelune", "月光"],
    "maple leaf rag": ["maple leaf", "枫叶"],
    "the entertainer": ["entertainer", "演艺人", "娱乐家"],
    "kinderszenen": ["kinderszenen", "scenes from childhood", "童年情景", "träumerei", "traumerei", "梦幻曲"],
    "the seasons": ["seasons", "四季", "barcarolle", "船歌"],
    "lyric pieces": ["lyric pieces", "lyrische", "抒情小品", "arietta", "小咏叹调"],
    "suite bergamasque": ["bergamasque", "贝加莫", "贝加马斯克", "passepied", "帕斯比叶"],
    "children's corner": ["children's corner", "childrens corner", "儿童园地", "golliwog", "黑娃娃"],
    "arabesque": ["arabesque", "阿拉伯风格曲", "阿拉贝斯克"],
    "preludes": ["la fille aux cheveux de lin", "亚麻色头发的少女", "cathédrale engloutie", "沉没的教堂"],
    "mikrokosmos": ["mikrokosmos", "小宇宙"], "for children": ["for children", "献给孩子们", "为孩子们"],
    "romanian folk dances": ["romanian folk dances", "罗马尼亚民间舞曲"],
    "humoresque": ["humoresque", "幽默曲"], "silhouettes": ["silhouettes", "剪影"],
    "op. 28 no. 15": ["raindrop", "雨滴"], "k. 545": ["sonata facile", "facile"],
}
CATALOG = re.compile(r"\b(op|bwv|k|kv|l|d|sz|bb|b)\.?\s*(\d+[a-z]?)(?:\s*,?\s*(?:no|nr|n)\.?\s*(\d+))?", re.I)


def norm(text: str) -> str:
    """Lower case, with everything but letters, digits and CJK characters removed."""
    return re.sub(r"[^a-z0-9À-ɏ一-鿿]+", "", (text or "").lower())


def work_keys(work: str, movement: str) -> list:
    """Normalised strings, any of which in a title names this work."""
    keys = []
    for kind, number, sub in CATALOG.findall(work):
        for k in (["k", "kv"] if kind.lower() in ("k", "kv") else [kind.lower()]):
            if sub:                                     # "Op. 9 No. 2", also written "Op.9-2"
                keys += [f"{k}{number}no{sub}", f"{k}{number}n{sub}", f"{k}{number}nr{sub}", f"{k}{number}{sub}"]
            else:                                       # a whole set counts: any number of "Op. 15"
                keys.append(f"{k}{number}")
    low = (work + " " + movement).lower()
    for name, aliases in NICKNAMES.items():
        if name in low or any(a in low for a in aliases if a.isascii()):
            keys += [norm(a) for a in aliases]
    if not keys:
        keys.append(norm(re.split(r"[,(]", work)[0]))
    return [k for k in dict.fromkeys(keys) if len(k) >= 2]


def has_key(text: str, key: str) -> bool:
    """`key` in `text`, and not as the start of a longer number (k1 must not match k10)."""
    for m in re.finditer(re.escape(key), text):
        if not (key[-1].isdigit() and text[m.end():m.end() + 1].isdigit()):
            return True
    return False


def piece_ids() -> dict:
    """(composer, work, movement) -> piece id, from the two test manifests."""
    out = {}
    for name in ("manifest.json", "heldout2_manifest.json"):
        path = ROOT / "data" / name
        if path.exists():
            for p in json.loads(path.read_text(encoding="utf-8"))["pieces"]:
                out[(p["composer"], p["work"], p.get("movement") or "-")] = p["id"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="Gangqinpu's metadata file (gangqinpu_meta_v1.0.0.csv)")
    ap.add_argument("--write-exclude", default=None, help="write the ids of the pieces that may be in the training data")
    args = ap.parse_args()
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("split") or "").lower() not in ("test",)]
    for r in rows:
        r["_text"] = norm(r.get("title", "")) + "|" + norm(r.get("composer", ""))
    print(f"{len(rows)} rows outside Gangqinpu's test split "
          f"({sum(1 for r in rows if (r.get('genre') or '').lower() == 'classical')} labelled classical).")
    for composer, names in COMPOSERS.items():
        n = sum(1 for r in rows if any(norm(a) in r["_text"] for a in names))
        print(f"  rows naming {composer}: {n}")

    ids, maybe, per_set = piece_ids(), [], {}
    for line in (ROOT / "data" / "test_pieces.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        composer, work, movement, set_name = [c.strip() for c in line.split("|")]
        names = [norm(a) for a in COMPOSERS.get(composer, [composer])]
        keys = work_keys(work, movement)
        hits = [r for r in rows if any(a in r["_text"] for a in names) and any(has_key(r["_text"], k) for k in keys)]
        per_set.setdefault(set_name, [0, 0])[1] += 1
        if not hits:
            continue
        per_set[set_name][0] += 1
        pid = ids.get((composer, work, movement))
        maybe.append(pid or f"# no id found for: {line}")
        print(f"\nMAY BE IN TRAINING DATA [{set_name}] {composer} | {work} | {movement}" + (f"  ({pid})" if pid else ""))
        for r in hits[:5]:
            print(f"    {r.get('sample_id')} [{r.get('split')}] {r.get('title')} / {r.get('composer')}")
        if len(hits) > 5:
            print(f"    ... and {len(hits) - 5} more")
    print()
    for set_name, (hit, total) in per_set.items():
        print(f"{set_name}: {hit} of {total} pieces may be in DuET's training data (by name)")
    if args.write_exclude:
        Path(args.write_exclude).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write_exclude).write_text(
            "# Pieces that may be in DuET's training data (tools/fetch/gangqinpu_overlap.py); their phrases do not count.\n"
            + "\n".join(maybe) + "\n", encoding="utf-8")
        print(f"Wrote {args.write_exclude}")
    sys.exit(0)


if __name__ == "__main__":
    main()

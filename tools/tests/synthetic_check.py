"""Run every phrase in the manifest against fake performances with a known answer.

    python -m tools.tests.synthetic_check [--seeds 2]

Needs the converted scores (python -m tools.build_phrases --scores-only).
A phrase counts as right when it is placed on one play-through of its own bars
(or of note-identical bars elsewhere in the piece) and at most two notes are
paired wrongly or left unpaired although they were played.
"""
import argparse
import collections
import json
import tempfile
import time
from pathlib import Path

from tools.align.musicxml import read_score
from tools.align.phrase import build_phrase
from tools.tests.synthetic import perform

ROOT = Path(__file__).resolve().parents[2]


def check_phrase(full, m0, m1, perf, sources):
    with tempfile.TemporaryDirectory() as tmp:
        res = build_phrase(full, m0, m1, "", Path(tmp), {}, perf=(perf, []))
    if not res.ok:
        return False, f"failed: {res.reason}"
    shift = res.window[0] - 0.5
    by_pitch = collections.defaultdict(list)
    for n, src in zip(perf, sources):
        by_pitch[n.pitch].append((n.onset, src))

    def source_of(t, pitch):
        best = min(by_pitch[pitch], key=lambda c: abs(c[0] - t), default=None)
        return best[1] if best and abs(best[0] - t) < 2e-3 else None

    q0 = full.measures[m0].start
    votes, judged = collections.Counter(), []
    for r in res.rows:
        if r["label"] == "insertion":
            continue
        bar = r["bar"] - 1
        rel = round(q0 + r["score_onset_q"] - full.measures[m0 + bar].start, 3)
        src = source_of(r["perf_onset_s"] + shift, r["score_pitch"]) if r["label"] == "match" else None
        place = None
        if src and abs(src[1] - rel) < 2e-3 and src[2] == r["score_pitch"]:
            place = (src[0] - bar, src[3])            # (first measure of the placement, play-through)
            votes[place] += 1
        judged.append((r["label"], bar, rel, r["score_pitch"], place))
    if not votes:
        return False, "no note was paired with its own performance note"
    where = votes.most_common(1)[0][0]
    played = {(src[0] - where[0], src[1], src[2]) for src in sources
              if src and src[3] == where[1] and 0 <= src[0] - where[0] <= m1 - m0}
    wrong = sum(1 for label, *_, place in judged if label == "match" and place != where)
    missed = sum(1 for label, bar, rel, pitch, _ in judged if label == "deletion" and (bar, rel, pitch) in played)
    kind = "own bars" if where[0] == m0 else f"identical bars at measure {where[0]}"
    return wrong + missed <= 2, (f"{kind} (play-through {where[1]}), wrong {wrong}, missed {missed} of "
                                 f"{res.stats['score_notes']}, match rate {res.stats['match_rate']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.json"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "_cache" / "scores"))
    args = ap.parse_args()
    pieces = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["pieces"]
    total = bad = 0
    passes = collections.Counter()
    t0 = time.time()
    for piece in pieces:
        full = read_score(str(Path(args.cache) / f"{piece['id']}.musicxml"))
        for seed in range(args.seeds):
            perf, sources = perform(full, seed)
            for ph in piece["phrases"]:
                ok, note = check_phrase(full, ph["measures"][0], ph["measures"][1], perf, sources)
                total += 1
                passes[note.split(" (")[0].split(" at ")[0]] += 1
                if not ok:
                    bad += 1
                    print(f"  PROBLEM {ph['id']} seed {seed}: {note}")
    print(f"{total - bad} of {total} synthetic phrase runs right ({time.time() - t0:.0f}s)")
    print("placements:", dict(passes))


if __name__ == "__main__":
    main()

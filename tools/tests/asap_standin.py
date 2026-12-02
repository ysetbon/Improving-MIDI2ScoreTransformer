"""Tooling test on real human performances (ASAP), never used as test data.

For a few ASAP pieces, cut phrases with the pipeline and compare the cut points
with ASAP's hand-annotated downbeats. ASAP is the baseline's training set, so
these pieces only check that locate / match / cut work.

    python -m tools.tests.asap_standin <dir with <piece>/score.musicxml, perf.mid, ann.txt>
"""
import sys
import tempfile
import time
from pathlib import Path

from tools.align.midi import read_performance
from tools.align.musicxml import read_score
from tools.align.phrase import build_phrase, validate_range


def downbeats(path):
    out = []
    for line in open(path, encoding="utf-8"):
        parts = line.strip().split("\t")
        if len(parts) >= 3 and parts[2].startswith("db"):
            out.append(float(parts[0]))
    return out


def main(root):
    worst = 0.0
    for piece in sorted(Path(root).iterdir()):
        if not (piece / "ann.txt").exists():
            continue
        full = read_score(str(piece / "score.musicxml"))
        perf = read_performance(str(piece / "perf.mid"))
        db = downbeats(piece / "ann.txt")
        pickup = 1 if full.measures[0].implicit or full.measures[0].number == "0" else 0
        first_repeat = next((m.index for m in full.measures if m.repeat_end or m.endings), len(full.measures))
        print(f"{piece.name}: {len(full.measures)} measures, {len(full.notes)} score notes, "
              f"{len(perf[0])} performance notes, pickup={pickup}, first repeat/volta at measure {first_repeat}")
        for m0 in (pickup, pickup + 8, pickup + 16, pickup + 24):
            m1 = m0 + 7
            if m1 + 1 >= first_repeat or m1 - pickup + 1 >= len(db):
                continue
            if validate_range(full, m0, m1):
                m0 += 1; m1 += 1
                if validate_range(full, m0, m1):
                    print(f"  bars {m0}-{m1}: skipped, {validate_range(full, m0, m1)}")
                    continue
            t = time.time()
            with tempfile.TemporaryDirectory() as tmp:
                res = build_phrase(full, m0, m1, "", Path(tmp), {}, perf=perf)
            if not res.ok:
                print(f"  bars {m0}-{m1}: FAILED {res.reason}")
                worst = 99
                continue
            e0 = res.window[0] + 0.03 - db[m0 - pickup]
            e1 = res.window[1] + 0.03 - db[m1 + 1 - pickup]
            worst = max(worst, abs(e0), abs(e1))
            s = res.stats
            print(f"  measures {m0}-{m1}: start off by {e0:+.2f}s, end off by {e1:+.2f}s | match {s['match_rate']:.2f} "
                  f"({s['matched']}/{s['score_notes']}), extra {s['insertions']}, conf {s['mean_confidence']:.2f}, "
                  f"low {s['low_confidence']}, cands {s['candidates']}, {time.time() - t:.1f}s")
    print(f"worst boundary error: {worst:.2f}s")


if __name__ == "__main__":
    main(sys.argv[1])

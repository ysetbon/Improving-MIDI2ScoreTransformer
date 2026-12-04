"""Paired comparison of two variants on one phrase set.

    python tools/eval/compare.py --set heldout baseline my_fix

Reads data/_eval/<name>/<set>.json for both, pairs the phrases, and for each of two
errors reports how many phrases each variant wins, the mean difference with its
standard error, and the totals. It never prints a per-phrase number, so it is safe on
held-out.

The two errors (both from the paper, both percentages, lower is better):
  MUSTER MeanER           pitch, missing, extra, onset and offset errors. MUSTER rescales
                          time first, so it does not see notes written at the wrong
                          note values (all halved or doubled).
  ScoreSim NoteDuration   share of matched notes whose written length is wrong. This is
                          the one that sees halved or doubled note values.

On one error, a variant "clearly wins" if it wins more phrases than it loses AND the mean
difference is below zero by more than two standard errors; "clearly loses" is the mirror.
Verdict: CLEAR WIN if it clearly wins on at least one error and clearly loses on neither.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIE = 1e-9


def load(data: Path, name: str, set_name: str) -> dict:
    path = data / "_eval" / name / f"{set_name}.json"
    if not path.exists():
        sys.exit(f"No results at {path}: run tools/eval/run_model.py --name {name} --set {set_name} first.")
    return json.loads(path.read_text(encoding="utf-8"))


METRICS = [("muster", "MeanER", 1.0), ("sim", "NoteDuration", 100.0)]


def per_phrase(result: dict, group: str, key: str, scale: float) -> dict:
    out = {}
    for r in result["phrases"]:
        v = (r.get(group) or {}).get(key)
        out[r["phrase"]] = 100.0 if v is None else v * scale    # a failed phrase counts as 100% error
    return out


def compare(ea: dict, eb: dict) -> dict:
    common = sorted(set(ea) & set(eb))
    diffs = [eb[p] - ea[p] for p in common]
    n = len(diffs)
    mean = sum(diffs) / n if n else float("nan")
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    b_wins = sum(1 for d in diffs if d < -TIE)
    a_wins = sum(1 for d in diffs if d > TIE)
    return dict(n=n, only_a=len(set(ea) - set(eb)), only_b=len(set(eb) - set(ea)), b_wins=b_wins, a_wins=a_wins,
                ties=n - b_wins - a_wins, mean_diff=mean, se=se,
                mean_a=sum(ea[p] for p in common) / n if n else float("nan"),
                mean_b=sum(eb[p] for p in common) / n if n else float("nan"),
                clear_win=b_wins > a_wins and mean < -2 * se,
                clear_loss=a_wins > b_wins and mean > 2 * se)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="reference variant, e.g. baseline")
    ap.add_argument("b", help="candidate variant")
    ap.add_argument("--set", required=True)
    ap.add_argument("--data", default=str(ROOT / "data"))
    args = ap.parse_args()
    a, b = load(Path(args.data), args.a, args.set), load(Path(args.data), args.b, args.set)
    print(f"{args.b} vs {args.a} on {args.set} (lower error is better)")
    wins = losses = 0
    for group, key, scale in METRICS:
        c = compare(per_phrase(a, group, key, scale), per_phrase(b, group, key, scale))
        print(f"\n  {group} {key}: {c['n']} paired phrases")
        if c["only_a"] or c["only_b"]:
            print(f"    warning: {c['only_a']} phrases only in {args.a}, {c['only_b']} only in {args.b} (left out)")
        print(f"    mean: {args.a} {c['mean_a']:.3f}, {args.b} {c['mean_b']:.3f}")
        print(f"    phrases won: {args.b} {c['b_wins']}, {args.a} {c['a_wins']}, tied {c['ties']}")
        print(f"    mean difference ({args.b} - {args.a}): {c['mean_diff']:+.3f} points, standard error {c['se']:.3f}")
        print("    " + ("clear win" if c["clear_win"] else "clear loss" if c["clear_loss"] else "no clear difference"))
        wins += c["clear_win"]
        losses += c["clear_loss"]
    print(f"\n  failed phrases: {args.a} {a['failed']}, {args.b} {b['failed']}")
    print("  VERDICT: " + (f"CLEAR WIN for {args.b}" if wins and not losses else "not a clear win"))


if __name__ == "__main__":
    main()

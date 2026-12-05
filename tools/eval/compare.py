"""Paired comparison of two variants on one phrase set.

    python tools/eval/compare.py --set heldout baseline my_fix
    python tools/eval/compare.py --set heldout --data data --data data/_heldout2 baseline my_fix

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

With several --data roots (held-out is data/heldout plus data/_heldout2/heldout since
2026-12-05, see results/lead.md), each root is reported on its own for the record, then
all phrases are pooled into one paired comparison, and the verdict is the pool's.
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


def report(label: str, name_a: str, name_b: str, pairs: list) -> tuple:
    """pairs: (result_a, result_b) per data root. Prints totals only; returns (clear wins, clear losses)."""
    print(f"\n{label}")
    wins = losses = 0
    for group, key, scale in METRICS:
        ea, eb = {}, {}
        for i, (a, b) in enumerate(pairs):     # prefix by root so phrase names never collide across roots
            ea.update({f"{i}:{k}": v for k, v in per_phrase(a, group, key, scale).items()})
            eb.update({f"{i}:{k}": v for k, v in per_phrase(b, group, key, scale).items()})
        c = compare(ea, eb)
        print(f"\n  {group} {key}: {c['n']} paired phrases")
        if c["only_a"] or c["only_b"]:
            print(f"    warning: {c['only_a']} phrases only in {name_a}, {c['only_b']} only in {name_b} (left out)")
        print(f"    mean: {name_a} {c['mean_a']:.3f}, {name_b} {c['mean_b']:.3f}")
        print(f"    phrases won: {name_b} {c['b_wins']}, {name_a} {c['a_wins']}, tied {c['ties']}")
        print(f"    mean difference ({name_b} - {name_a}): {c['mean_diff']:+.3f} points, standard error {c['se']:.3f}")
        print("    " + ("clear win" if c["clear_win"] else "clear loss" if c["clear_loss"] else "no clear difference"))
        wins += c["clear_win"]
        losses += c["clear_loss"]
    print(f"\n  failed phrases: {name_a} {sum(a['failed'] for a, _ in pairs)}, {name_b} {sum(b['failed'] for _, b in pairs)}")
    return wins, losses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="reference variant, e.g. baseline")
    ap.add_argument("b", help="candidate variant")
    ap.add_argument("--set", required=True)
    ap.add_argument("--data", action="append",
                    help="a data root (default: data); repeat it to pool roots, and the verdict is on the pool")
    args = ap.parse_args()
    args.data = args.data or [str(ROOT / "data")]
    pairs = [(load(Path(d), args.a, args.set), load(Path(d), args.b, args.set)) for d in args.data]
    print(f"{args.b} vs {args.a} on {args.set} (lower error is better)")
    if len(pairs) > 1:
        for d, pair in zip(args.data, pairs):
            report(f"-- part: {d} (for the record; the verdict is on the pool below)", args.a, args.b, [pair])
        wins, losses = report(f"-- pooled: {len(pairs)} data roots", args.a, args.b, pairs)
    else:
        wins, losses = report(f"-- {args.data[0]}", args.a, args.b, pairs)
    print("  VERDICT: " + (f"CLEAR WIN for {args.b}" if wins and not losses else "not a clear win"))


if __name__ == "__main__":
    main()

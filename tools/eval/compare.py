"""Paired comparison of two variants on one phrase set.

    python tools/eval/compare.py --set heldout baseline my_fix

Reads data/_eval/<name>/<set>.json for both, pairs the phrases, and reports how many
phrases each variant wins on the primary error (MUSTER MeanER, lower is better), the
mean error difference with its standard error, and the totals. It never prints a
per-phrase number, so it is safe on held-out.

A fix is a clear win only if it wins more phrases than it loses AND the mean
difference is below zero by more than two standard errors.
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


def compare(a: dict, b: dict) -> dict:
    ea = {r["phrase"]: r["error"] for r in a["phrases"]}
    eb = {r["phrase"]: r["error"] for r in b["phrases"]}
    common = sorted(set(ea) & set(eb))
    # A phrase the model fails on counts as a loss for that variant (error = 100%).
    diffs = [(100.0 if eb[p] is None else eb[p]) - (100.0 if ea[p] is None else ea[p]) for p in common]
    n = len(diffs)
    mean = sum(diffs) / n if n else float("nan")
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    return dict(n=n, only_a=len(set(ea) - set(eb)), only_b=len(set(eb) - set(ea)),
                b_wins=sum(1 for d in diffs if d < -TIE), a_wins=sum(1 for d in diffs if d > TIE),
                ties=sum(1 for d in diffs if abs(d) <= TIE), mean_diff=mean, se=se,
                clear_win=(sum(1 for d in diffs if d < -TIE) > sum(1 for d in diffs if d > TIE)) and mean < -2 * se)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="reference variant, e.g. baseline")
    ap.add_argument("b", help="candidate variant")
    ap.add_argument("--set", required=True)
    ap.add_argument("--data", default=str(ROOT / "data"))
    args = ap.parse_args()
    a, b = load(Path(args.data), args.a, args.set), load(Path(args.data), args.b, args.set)
    c = compare(a, b)
    print(f"{args.b} vs {args.a} on {args.set}: {c['n']} paired phrases (primary error: {a['primary_error']}, lower is better)")
    if c["only_a"] or c["only_b"]:
        print(f"  warning: {c['only_a']} phrases only in {args.a}, {c['only_b']} only in {args.b} (left out)")
    print(f"  phrases won: {args.b} {c['b_wins']}, {args.a} {c['a_wins']}, tied {c['ties']}")
    print(f"  mean error difference ({args.b} - {args.a}): {c['mean_diff']:+.3f} points, standard error {c['se']:.3f}")
    for name, r in ((args.a, a), (args.b, b)):
        print(f"  {name}: mean MeanER {r['aggregate']['muster.MeanER']:.3f}, failed phrases {r['failed']}")
    print("  verdict: " + ("CLEAR WIN for " + args.b if c["clear_win"] else "not a clear win"))


if __name__ == "__main__":
    main()

"""Record the human check decisions exported by the review page.

    python -m tools.fixer.apply_checks checks.json --by "Your Name"

Sets status (accepted / rejected), checked_by, checked_at and the note in each
phrase's check.json. Phrases without a decision are left untouched.
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checks")
    ap.add_argument("--by", required=True, help="who did the check")
    ap.add_argument("--data", default=str(ROOT / "data"))
    args = ap.parse_args()
    decisions = json.loads(Path(args.checks).read_text(encoding="utf-8"))
    folders = {p.parent.name: p for p in Path(args.data).glob("*/*/check.json") if p.parts[-3] not in ("_cache", "review")}
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    counts = {}
    for pid, d in sorted(decisions.items()):
        status = d.get("status")
        if status not in ("accepted", "rejected"):
            continue
        if pid not in folders:
            print(f"no phrase folder for {pid}")
            continue
        check = json.loads(folders[pid].read_text(encoding="utf-8"))
        check.update(status=status, checked_by=args.by, checked_at=now, check_note=d.get("note", ""))
        folders[pid].write_text(json.dumps(check, indent=2, ensure_ascii=False), encoding="utf-8")
        counts[(folders[pid].parts[-3], status)] = counts.get((folders[pid].parts[-3], status), 0) + 1
    for (name, status), n in sorted(counts.items()):
        print(f"{name}: {n} {status}")


if __name__ == "__main__":
    main()

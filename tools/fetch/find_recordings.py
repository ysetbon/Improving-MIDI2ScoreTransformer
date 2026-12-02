"""List YouTube candidates for a piece (search only, nothing is downloaded).

    python -m tools.fetch.find_recordings "Chopin Nocturne Op. 9 No. 2 piano" [-n 12]

Prints one JSON object per result: id, title, channel, duration (s), views.
The manifest's `recordings` lists were filled from this, then picked by hand.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys


def search(query: str, n: int = 12) -> list:
    cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--flat-playlist", "--dump-json", f"ytsearch{n}:{query}"]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
                         env=dict(os.environ, PYTHONUTF8="1"))
    rows = []
    for line in out.stdout.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows.append(dict(id=d.get("id"), title=d.get("title"), channel=d.get("channel") or d.get("uploader"),
                         duration=d.get("duration"), views=d.get("view_count")))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-n", type=int, default=12)
    args = ap.parse_args()
    for row in search(args.query, args.n):
        print(json.dumps(row, ensure_ascii=False))

"""Build the phrase test set described in data/manifest.json.

For every piece: check it is outside ASAP, fetch and convert the score, download
the first candidate recording, transcribe it with Transkun, then cut each phrase
out of score and performance at the same aligned points. If a phrase does not
align well, the next candidate recording is tried and the best one is kept.

    python -m tools.build_phrases                      # everything
    python -m tools.build_phrases --sets dev           # one set
    python -m tools.build_phrases --pieces chopin_op9n2 mozart_k545_1
    python -m tools.build_phrases --scores-only        # no downloads, just scores + range checks
    python -m tools.build_phrases --manifest data/train_manifest.json --report-name train_report   # training phrases

Output: data/<set>/<phrase id>/{performance.mid, score.musicxml, alignment.csv, check.json}
and data/build_report.md. Nothing under data/ is committed except the manifest.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from tools.align.midi import read_performance
from tools.align.musicxml import read_score
from tools.align.phrase import build_phrase, validate_range
from tools.fetch import recordings, scores
from tools.fetch.leakage import check_against_asap, check_training_piece

ROOT = Path(__file__).resolve().parents[1]


def tools_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def phrase_meta(piece: dict, phrase: dict, rec: dict, commit: str) -> dict:
    return dict(phrase=phrase["id"], piece=piece["id"], set=piece["set"], composer=piece["composer"],
                work=piece["work"], movement=piece["movement"], bars=phrase["bars"],
                score_source=piece["score"], recording=rec,
                transcriber=rec.get("transcriber", ""), tools_commit=commit)


def try_recording(piece, full, perf_path: Path, rec: dict, work_dir: Path, commit: str) -> list:
    """Build every phrase of the piece from one performance. Returns [(phrase, dir, check)]."""
    perf = read_performance(str(perf_path))
    out = []
    for phrase in piece["phrases"]:
        m0, m1 = phrase["measures"]
        folder = work_dir / phrase["id"]
        if folder.exists():
            shutil.rmtree(folder)
        build_phrase(full, m0, m1, str(perf_path), folder, phrase_meta(piece, phrase, rec, commit), perf=perf)
        out.append((phrase, folder, json.loads((folder / "check.json").read_text(encoding="utf-8"))))
    return out


def quality(built: list) -> tuple:
    oks = sum(1 for _, _, c in built if c["auto_status"] == "ok")
    rates = [c.get("stats", {}).get("match_rate", 0.0) for _, _, c in built]
    return oks, sum(rates) / max(1, len(rates))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.json"))
    ap.add_argument("--data", default=str(ROOT / "data"), help="output root")
    ap.add_argument("--sets", nargs="*", default=None, help="dev, heldout, reserve, train (default: all in the manifest)")
    ap.add_argument("--pieces", nargs="*", default=None, help="only these piece ids")
    ap.add_argument("--device", default="auto", help="Transkun device: auto, cuda or cpu")
    ap.add_argument("--mscore", default=None, help="path to the MuseScore executable (for .mscx scores)")
    ap.add_argument("--max-recordings", type=int, default=3, help="candidate recordings to try per piece")
    ap.add_argument("--scores-only", action="store_true", help="fetch/convert scores and check ranges, then stop")
    ap.add_argument("--performance-dir", default=None,
                    help="use <dir>/<piece id>.mid as the performance instead of downloading")
    ap.add_argument("--score-mirror", default=None, help="folder of local clones <owner>/<repo> of the score repos")
    ap.add_argument("--force", action="store_true", help="overwrite phrases a human has already checked")
    ap.add_argument("--report-name", default="build_report", help="report file name in the data folder")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):          # titles can hold characters a Windows console cannot print
        sys.stdout.reconfigure(errors="replace")

    data = Path(args.data)
    cache = data / "_cache"
    pieces = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["pieces"]
    if args.sets:
        pieces = [p for p in pieces if p["set"] in args.sets]
    if args.pieces:
        pieces = [p for p in pieces if p["id"] in args.pieces]
    commit = tools_commit()
    mirror = Path(args.score_mirror) if args.score_mirror else None
    report, t0 = [], time.time()

    for n, piece in enumerate(pieces, 1):
        print(f"[{n}/{len(pieces)}] {piece['id']} ({piece['set']})", flush=True)
        if piece["set"] == "train":     # training pieces may come from ASAP, but never from a test work
            hits = check_training_piece(piece["composer"], piece["work"])
            leak = f"same work as test piece {hits[0]}" if hits else None
        else:                           # test pieces must be outside everything the checkpoint saw
            leak = check_against_asap(piece)
        if leak:
            print(f"  SKIPPED, leakage: {leak}")
            report += [dict(phrase=ph["id"], set=piece["set"], status="leak", note=leak) for ph in piece["phrases"]]
            continue
        try:
            full = read_score(str(scores.prepare(piece, cache / "scores", args.mscore, mirror)))
        except Exception as e:
            print(f"  score failed: {e}")
            report += [dict(phrase=ph["id"], set=piece["set"], status="no score", note=str(e)[:200])
                       for ph in piece["phrases"]]
            continue
        problems = {ph["id"]: validate_range(full, *ph["measures"]) for ph in piece["phrases"]}
        for pid, why in problems.items():
            if why:
                print(f"  bad range for {pid}: {why}")
        if args.scores_only:
            report += [dict(phrase=ph["id"], set=piece["set"], status="range ok" if not problems[ph["id"]] else "bad range",
                            note="; ".join(problems[ph["id"]])) for ph in piece["phrases"]]
            continue

        if args.performance_dir:
            candidates = [dict(url="", title=f"local file {piece['id']}.mid", local=True)]
        else:
            candidates = piece["recordings"][:args.max_recordings]
        best = None
        for rec in candidates:
            try:
                if rec.get("local"):
                    perf_path = Path(args.performance_dir) / f"{piece['id']}.mid"
                    info = dict(rec, transcriber="none (performance MIDI supplied)")
                else:
                    wav, info = recordings.fetch_audio(rec["url"], cache / "audio")
                    perf_path = recordings.transcribe(wav, cache / "perf" / f"{piece['id']}__{recordings.video_id(rec['url'])}.mid",
                                                      args.device)
                    info = dict(info, transcriber=f"transkun {recordings.transkun_version()}")
                tag = recordings.video_id(rec["url"]) if rec.get("url") else "local"
                built = try_recording(piece, full, perf_path, info, cache / "build" / piece["id"] / tag, commit)
            except Exception as e:
                print(f"  recording failed ({rec.get('url') or rec.get('title')}): {e}")
                if not isinstance(e, RuntimeError):
                    traceback.print_exc()
                continue
            oks, rate = quality(built)
            print(f"  {rec.get('title') or rec.get('url')}: {oks}/{len(built)} phrases pass, mean match rate {rate:.2f}")
            if best is None or quality(built) > quality(best):
                best = built
            if oks == len(built):
                break
        if best is None:
            report += [dict(phrase=ph["id"], set=piece["set"], status="no recording", note="every candidate failed")
                       for ph in piece["phrases"]]
            continue

        for phrase, folder, check in best:
            dest = data / piece["set"] / phrase["id"]
            old = dest / "check.json"
            if old.exists() and json.loads(old.read_text(encoding="utf-8")).get("status") != "unchecked" and not args.force:
                print(f"  kept {dest} (already checked by a human; use --force to rebuild)")
                continue
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(folder, dest)
            s = check.get("stats", {})
            report.append(dict(phrase=phrase["id"], set=piece["set"], status=check["auto_status"], bars=phrase["bars"],
                               recording=check["recording"].get("url", ""), notes=s.get("score_notes", ""),
                               match_rate=s.get("match_rate", ""), extra=s.get("insertions", ""),
                               low_confidence=s.get("low_confidence", ""), note=check.get("reason", "")))

    write_report(data, report, time.time() - t0, args.scores_only, args.report_name)


def write_report(data: Path, report: list, seconds: float, scores_only: bool, name: str = "build_report") -> None:
    lines = ["# Phrase build report", "",
             f"{len(report)} phrases processed in {seconds / 60:.1f} min.", "",
             "`ok` = at least 90% of score notes matched and at most 20% extra performance notes. "
             "`needs_check` phrases and every low-confidence note still go through the human check.", ""]
    for name in sorted({r["set"] for r in report}):
        rows = [r for r in report if r["set"] == name]
        counts = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        lines += [f"## {name}: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())), ""]
        if scores_only:
            lines += ["| Phrase | Status | Note |", "| --- | --- | --- |"]
            lines += [f"| {r['phrase']} | {r['status']} | {r.get('note', '')} |" for r in rows]
        else:
            lines += ["| Phrase | Bars | Status | Score notes | Match rate | Extra notes | Low confidence | Recording |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            lines += [f"| {r['phrase']} | {r.get('bars', '')} | {r['status']} {r.get('note', '')} | {r.get('notes', '')} | "
                      f"{r.get('match_rate', '')} | {r.get('extra', '')} | {r.get('low_confidence', '')} | "
                      f"{r.get('recording', '')} |" for r in rows]
        lines.append("")
    data.mkdir(parents=True, exist_ok=True)
    (data / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    (data / f"{name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name in sorted({r["set"] for r in report}):
        rows = [r for r in report if r["set"] == name]
        print(f"{name}: " + ", ".join(f"{sum(1 for r in rows if r['status'] == s)} {s}"
                                      for s in sorted({r['status'] for r in rows})))
    print(f"report: {data / (name + '.md')}")


if __name__ == "__main__":
    sys.exit(main())

"""Turn built training phrases into the paper's training format.

    python tools/train_data/phrases_to_chunks.py --code PAPER_CODE --data data --out data/train_set

Runs in the model environment (the paper's tokenizer and music21 fork). For each phrase
folder in data/train/ that passes the cleanliness bar below, it writes

    <out>/<phrase id>/performance.mid
    <out>/<phrase id>/xml_score.musicxml
    <out>/<phrase id>/performance_chunks.json

in the same layout as ASAP after the paper's chunker.py: "midi" and "mxl" are lists of
beats, each a list of note indices into the tokenizer's own orderings
(MultistreamTokenizer.midi_to_list and .mxl_to_list). Beats are quarter notes of the
score; a performance note goes to the beat of the score note it was matched to, an
unmatched one to the beat of the nearest matched note in time.

Cleanliness bar (no human checked these phrases, so it is strict): automatic status ok,
at least 95% of score notes matched, at most 10% extra performance notes, and at least
97% agreement with parangonar; and (added 2026-12-05) mean alignment confidence at least 0.85,
at most 10% low-confidence notes, and a tempo within 0.5x to 2x of the median of the piece's
other clean phrases. Anything below is left out, not repaired.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import shutil
import sys
import warnings
from pathlib import Path

MIN_MATCH, MAX_EXTRA, MIN_AGREE = 0.95, 0.10, 0.97
# Added 2026-12-05 (laptop): alignment confidence and tempo sanity. Chosen by hand from the
# distribution over training phrases; they drop the 6% least certain of the phrases above.
MIN_MEAN_CONF, MAX_LOW_CONF_SHARE, TEMPO_RATIO = 0.85, 0.10, (0.5, 2.0)


def clean(check: dict, piece_tempo: float | None = None) -> str | None:
    s = check.get("stats") or {}
    why = clean_basic(check)
    if why:
        return why
    if s.get("mean_confidence", 1.0) < MIN_MEAN_CONF:
        return f"mean alignment confidence {s.get('mean_confidence')}"
    if s.get("low_confidence", 0) / max(s.get("matched", 1), 1) > MAX_LOW_CONF_SHARE:
        return f"low-confidence notes {s.get('low_confidence')} of {s.get('matched')}"
    if piece_tempo and s.get("seconds_per_quarter"):
        r = s["seconds_per_quarter"] / piece_tempo
        if not TEMPO_RATIO[0] <= r <= TEMPO_RATIO[1]:
            return f"tempo {r:.2f}x the piece's median (likely the wrong place in the recording)"
    return None


def clean_basic(check: dict) -> str | None:
    s = check.get("stats") or {}
    if check.get("auto_status") != "ok":
        return f"automatic status {check.get('auto_status')}"
    if s.get("match_rate", 0) < MIN_MATCH:
        return f"match rate {s.get('match_rate')}"
    if s.get("insertion_rate", 1) > MAX_EXTRA:
        return f"extra notes {s.get('insertion_rate')}"
    if s.get("parangonar_agreement", 1.0) < MIN_AGREE:
        return f"matcher agreement {s.get('parangonar_agreement')}"
    if check.get("status") == "rejected":
        return "rejected by a person"
    return None


def chunks_for(folder: Path, tokenizer, read_score, read_performance) -> dict:
    midi = tokenizer.midi_to_list(str(folder / "performance.mid"))
    mxl, _stream = tokenizer.mxl_to_list(str(folder / "score.musicxml"))
    ours_perf = read_performance(str(folder / "performance.mid"))[0]
    ours_score = read_score(str(folder / "score.musicxml")).notes

    # Our indices -> the tokenizer's indices, by (onset, pitch).
    midi_at = {}
    for i, n in enumerate(midi):
        midi_at.setdefault((round(n.start, 3), n.pitch), []).append(i)
    mxl_at = {}
    for i, n in enumerate(mxl):
        mxl_at.setdefault((round(float(n.offset), 3), n.pitch.midi), []).append(i)
    perf_to_midi = {k: midi_at.get((round(n.onset, 3), n.pitch), [None])[0] for k, n in enumerate(ours_perf)}
    score_to_mxl = {n.id: mxl_at.get((round(n.onset, 3), n.pitch), [None])[0] for n in ours_score}

    mxl_beat = [int(math.floor(float(n.offset) + 1e-6)) for n in mxl]
    midi_beat = [None] * len(midi)
    for row in csv.DictReader(open(folder / "alignment.csv", encoding="utf-8")):
        if row["label"] != "match":
            continue
        i = perf_to_midi.get(int(row["perf_index"]))
        j = score_to_mxl.get(row["score_id"])
        if i is not None and j is not None:
            midi_beat[i] = mxl_beat[j]
    known = [(midi[i].start, b) for i, b in enumerate(midi_beat) if b is not None]
    if len(known) < 0.9 * len(midi):
        raise ValueError(f"only {len(known)} of {len(midi)} performance notes map to score notes")
    times = [t for t, _ in known]
    for i, b in enumerate(midi_beat):
        if b is None:                    # nearest matched note in time
            k = bisect.bisect_left(times, midi[i].start)
            cands = [c for c in (k - 1, k) if 0 <= c < len(known)]
            nearest = min(cands, key=lambda c: abs(known[c][0] - midi[i].start))
            midi_beat[i] = known[nearest][1]
    for i in range(1, len(midi_beat)):   # keep beats in performance order
        midi_beat[i] = max(midi_beat[i], midi_beat[i - 1])
    n_beats = max(max(mxl_beat, default=0), max(midi_beat, default=0)) + 1
    out = {"midi": [[] for _ in range(n_beats)], "mxl": [[] for _ in range(n_beats)], "swapped": False}
    for i, b in enumerate(midi_beat):
        out["midi"][b].append(i)
    for j, b in enumerate(mxl_beat):
        out["mxl"][b].append(j)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, help="the paper's midi2scoretransformer package folder")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None, help="default: <data>/train_set")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    data = Path(args.data).resolve()
    out = Path(args.out).resolve() if args.out else data / "train_set"
    sys.path.insert(0, str(Path(args.code).resolve()))
    sys.path.insert(0, str(repo))
    warnings.filterwarnings("ignore")
    from tokenizer import MultistreamTokenizer
    from tools.align.midi import read_performance
    from tools.align.musicxml import read_score

    import statistics
    checks = {}
    for folder in sorted((data / "train").glob("*")):
        if (folder / "check.json").exists():
            checks[folder] = json.loads((folder / "check.json").read_text(encoding="utf-8"))
    tempos = {}
    for c in checks.values():
        if clean_basic(c) is None and (c.get("stats") or {}).get("seconds_per_quarter"):
            tempos.setdefault(c.get("piece"), []).append(c["stats"]["seconds_per_quarter"])
    piece_tempo = {p: statistics.median(v) for p, v in tempos.items() if len(v) >= 3}

    kept, dropped = [], {}
    for folder, check in checks.items():
        why = clean(check, piece_tempo.get(check.get("piece")))
        if why is None:
            try:
                chunks = chunks_for(folder, MultistreamTokenizer, read_score, read_performance)
            except Exception as e:
                why = f"conversion failed: {type(e).__name__}: {str(e)[:100]}"
        if why:
            dropped[folder.name] = why
            continue
        dest = out / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / "performance.mid", dest / "performance.mid")
        shutil.copyfile(folder / "score.musicxml", dest / "xml_score.musicxml")
        (dest / "performance_chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
        kept.append(dict(phrase=folder.name, piece=check.get("piece"), composer=check.get("composer"),
                         notes=check["stats"]["perf_notes"], beats=len(chunks["mxl"]),
                         recording=check.get("recording", {}).get("url", "")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps(dict(kept=kept, dropped=dropped), indent=1), encoding="utf-8")
    pieces = {k["piece"] for k in kept}
    print(f"{len(kept)} training phrases from {len(pieces)} pieces "
          f"({sum(k['notes'] for k in kept)} performance notes); {len(dropped)} left out -> {out}")


if __name__ == "__main__":
    main()

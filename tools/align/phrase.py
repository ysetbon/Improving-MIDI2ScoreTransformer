"""Build one phrase folder: score.musicxml, performance.mid, alignment.csv, check.json."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .align import Result, ScoreNote, align_phrase
from .midi import read_performance, write_performance
from .musicxml import Score, excerpt, read_score

FIELDS = ["label", "score_id", "bar", "score_onset_q", "score_pitch", "staff", "grace",
          "perf_index", "perf_onset_s", "perf_velocity", "confidence", "parangonar"]
# A phrase passes automatically above these; anything else is queued for the human check.
MIN_MATCH_RATE = 0.90
MAX_INSERTION_RATE = 0.20
MIN_AGREEMENT = 0.95      # share of pairs that parangonar's matcher makes the same way


def _nominal(time: str, fallback: float) -> float:
    try:
        beats, unit = time.split("/")
        return int(beats) * 4 / int(unit)
    except ValueError:
        return fallback


def full_bars(score: Score, m0: int, m1: int) -> int:
    """Bars of full length in the range (pickups and bars split by a repeat do not count)."""
    return sum(1 for m in score.measures[m0:m1 + 1]
               if m.end - m.start >= 0.9 * _nominal(m.time, m.end - m.start))


def validate_range(score: Score, m0: int, m1: int) -> list:
    """Reasons why measures m0..m1 make a poor phrase (empty list = fine)."""
    if m0 < 0 or m1 >= len(score.measures) or m0 > m1:
        return ["outside the score"]
    problems = []
    n_full = full_bars(score, m0, m1)
    if not 4 <= n_full <= 8:
        problems.append(f"{n_full} full bars (want 4 to 8)")
    if m1 - m0 + 1 - n_full > 2:
        problems.append("more than two partial bars")
    for m in score.measures[m0:m1 + 1]:
        if m.endings:
            problems.append(f"measure {m.index} is under a volta ending")
        if m.repeat_start and m.index != m0:
            problems.append(f"repeat starts inside the phrase at measure {m.index}")
        if m.repeat_end and m.index != m1:
            problems.append(f"repeat ends inside the phrase at measure {m.index}")
    if score.measures[m0].tie_in:
        problems.append("a note is tied in from the bar before the phrase")
    if len(score.notes_in(m0, m1)) < 12:
        problems.append("fewer than 12 notes")
    return problems


def score_notes_for(full: Score, phrase_xml: str, m0: int, m1: int):
    """Phrase notes (ids from the written excerpt) plus one context bar on each side."""
    core = read_score(phrase_xml)
    q0 = full.measures[m0].start
    notes = [ScoreNote(n.id, n.onset + q0, n.duration, n.pitch, "core", n.measure + 1, n.staff, n.grace)
             for n in core.notes]
    if m0 > 0:
        notes += [ScoreNote("", n.onset, n.duration, n.pitch, "prev") for n in full.notes_in(m0 - 1, m0 - 1)]
    if m1 + 1 < len(full.measures):
        notes += [ScoreNote("", n.onset, n.duration, n.pitch, "next") for n in full.notes_in(m1 + 1, m1 + 1)]
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes, (q0, full.measures[m1].end)


def cross_check(rows: list, members: list) -> dict:
    """Second opinion from parangonar's DualDTWNoteMatcher on the cut phrase.

    Marks each matched row "same", "different" or "none" (parangonar left the note
    unpaired) and halves the confidence of the ones it pairs differently.
    """
    try:
        import warnings
        import numpy as np
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import parangonar
    except Exception:
        return {}
    score_rows = [r for r in rows if r["label"] != "insertion"]
    sna = np.array([(r["score_onset_q"], 0.25, r["score_onset_q"], 0.25, int(r["score_onset_q"] * 480), 120,
                     r["score_pitch"], 1, r["score_id"], bool(r["grace"])) for r in score_rows],
                   dtype=[("onset_beat", "f4"), ("duration_beat", "f4"), ("onset_quarter", "f4"),
                          ("duration_quarter", "f4"), ("onset_div", "i4"), ("duration_div", "i4"),
                          ("pitch", "i4"), ("voice", "i4"), ("id", "U32"), ("is_grace", "?")])
    pna = np.array([(on, off - on, int(on * 960), int((off - on) * 960), p, v, 0, 0, str(i))
                    for i, (on, off, p, v) in enumerate(members)],
                   dtype=[("onset_sec", "f4"), ("duration_sec", "f4"), ("onset_tick", "i4"), ("duration_tick", "i4"),
                          ("pitch", "i4"), ("velocity", "i4"), ("track", "i4"), ("channel", "i4"), ("id", "U32")])
    try:
        import contextlib
        import io
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            theirs = {a["score_id"]: str(a["performance_id"])
                      for a in parangonar.DualDTWNoteMatcher()(sna, pna) if a["label"] == "match"}
    except Exception as e:                       # the cross-check is optional; never lose a phrase over it
        return dict(parangonar_error=f"{type(e).__name__}: {str(e)[:120]}")
    same = different = 0
    for r in score_rows:
        if r["label"] != "match":
            continue
        other = theirs.get(r["score_id"])
        if other is None:
            r["parangonar"] = "none"
        elif other == str(r["perf_index"]):
            r["parangonar"] = "same"
            same += 1
        else:
            r["parangonar"] = "different"
            r["confidence"] = round(r["confidence"] * 0.5, 3)
            different += 1
    return dict(parangonar_same=same, parangonar_different=different,
                parangonar_agreement=round(same / max(1, same + different), 3))


def tempo_guess(full: Score, perf_notes) -> float:
    """Rough seconds per quarter: score note density over performance note density."""
    total_q = full.measures[-1].end - full.measures[0].start
    span = max(perf_notes[-1].onset - perf_notes[0].onset, 1.0)
    return (len(full.notes) / total_q) / (len(perf_notes) / span)


def build_phrase(full: Score, m0: int, m1: int, perf_path: str, out_dir: Path, meta: dict,
                 perf=None) -> Result:
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "score.musicxml"
    excerpt(full.path, str(xml_path), m0, m1)
    notes, q_core = score_notes_for(full, str(xml_path), m0, m1)
    perf_notes, pedal = perf if perf is not None else read_performance(perf_path)
    result = align_phrase(notes, perf_notes, pedal, q_core, tempo_guess(full, perf_notes),
                          q_piece0=full.measures[0].start)
    check = dict(meta, measures=[m0, m1], status="unchecked", checked_by=None, checked_at=None)
    if not result.ok:
        check.update(auto_status="failed", reason=result.reason)
    else:
        write_performance(str(out_dir / "performance.mid"), result.members, result.pedal)
        result.stats.update(cross_check(result.rows, result.members))
        confs = [r["confidence"] for r in result.rows if r["label"] == "match"]
        result.stats["low_confidence"] = sum(1 for c in confs if c < 0.5)
        with open(out_dir / "alignment.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
            w.writeheader()
            w.writerows(result.rows)
        s = result.stats
        passed = (s["match_rate"] >= MIN_MATCH_RATE and s["insertion_rate"] <= MAX_INSERTION_RATE
                  and s.get("parangonar_agreement", 1.0) >= MIN_AGREEMENT)
        flags = [dict(type="unmatched_score_note", score_id=r["score_id"], bar=r["bar"]) for r in result.rows
                 if r["label"] == "deletion"]
        flags += [dict(type="extra_performance_note", perf_index=r["perf_index"], pitch=r["score_pitch"])
                  for r in result.rows if r["label"] == "insertion"]
        flags += [dict(type="matchers_disagree" if r.get("parangonar") == "different" else "low_confidence",
                       score_id=r["score_id"], bar=r["bar"], confidence=r["confidence"])
                  for r in result.rows if r["label"] == "match" and r["confidence"] < 0.5]
        check.update(auto_status="ok" if passed else "needs_check", stats=s,
                     recording_window_s=[round(result.window[0], 3), round(result.window[1], 3)], flags=flags)
    with open(out_dir / "check.json", "w", encoding="utf-8") as f:
        json.dump(check, f, indent=2, ensure_ascii=False)
    return result

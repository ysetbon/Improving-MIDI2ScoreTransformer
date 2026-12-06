"""Beats and bar lines for the Phrase Aligner, from DuET (Zeng & Wang 2026).

    PYTHON tools/app/duet_bars.py performance.mid        (PYTHON: a Python with DuET installed)

Prints one JSON object: the time signature DuET wrote most often, and the time in seconds
of every beat (as read from the MIDI file, the way DuET reads it), with the index of the
beat that starts bar 1. tools/app/server.py runs this when the page asks for DuET's bar
lines; it needs nothing from this repository, so any virtualenv with DuET runs it.

DuET writes a score: every performance note gets a place in quarter notes. The beats come
from that. Each score position that has notes gets the earliest performance onset among
them; a beat with no note on it is placed in proportion between its neighbours in score
time. The Aligner holds one time signature and one bar length, so a phrase where DuET
changes meter keeps the most common one; the reply says so.

On dev (results/lead.md, 2026-12-06) DuET put 89% of bar lines within 70 ms, against 49%
for Beyer's checkpoint; its usual mistake is bars half as long as written, which the
page's "Beats ÷2" fixes. The weights (Hugging Face Wayne42/DuET) are CC BY-NC 4.0.
"""
from __future__ import annotations

import bisect
import contextlib
import io
import json
import sys
import tempfile
import warnings
from collections import Counter
from fractions import Fraction
from pathlib import Path

MODEL_ID = "Wayne42/DuET"


def beat_unit(meter: str):
    """(beats per bar, quarter notes per beat) for a meter written n/d."""
    n, d = (int(x) for x in meter.split("/"))
    q = Fraction(4, d)
    if d == 8 and n in (6, 9, 12):              # compound: the beat is a dotted quarter
        return n // 3, q * 3
    return n, q


def beats_from_score(onset_q, perf_t, grace, bar_starts, bar_lengths, meters):
    """Beat times from DuET's score: see the module docstring."""
    meter = Counter(meters).most_common(1)[0][0]
    num, bq = beat_unit(meter)
    bar_q = num * bq
    # anchors: score position -> earliest performance onset among the notes there
    at = {}
    for q, t, g in zip(onset_q, perf_t, grace):
        if g:
            continue
        key = Fraction(q).limit_denominator(96)
        at[key] = min(t, at.get(key, t))
    if len(at) < 2:
        raise ValueError("DuET placed fewer than two notes, too few to find beats.")
    qs = sorted(at)
    ts = [at[q] for q in qs]
    # tempo between anchors must run forward; drop an anchor that would make time go back
    keep_q, keep_t = [qs[0]], [ts[0]]
    for q, t in zip(qs[1:], ts[1:]):
        if t > keep_t[-1] + 1e-3:
            keep_q.append(q)
            keep_t.append(t)
    if len(keep_q) < 2:
        raise ValueError("DuET's score does not move forward in time.")
    qs, ts = keep_q, keep_t

    def time_at(q):
        i = bisect.bisect_left(qs, q)
        if i < len(qs) and qs[i] == q:
            return ts[i]
        lo, hi = (0, 1) if i == 0 else (len(qs) - 2, len(qs) - 1) if i >= len(qs) else (i - 1, i)
        return ts[lo] + float(q - qs[lo]) / float(qs[hi] - qs[lo]) * (ts[hi] - ts[lo])

    # bar 1 is the first bar of full length in the most common meter (an earlier short bar is a pickup)
    starts = [Fraction(s).limit_denominator(96) for s in bar_starts]
    lengths = [Fraction(x).limit_denominator(96) for x in bar_lengths]
    first_full = next((s for s, ln, m in zip(starts, lengths, meters) if m == meter and ln == bar_q), starts[0])
    lo_q, hi_q = qs[0], qs[-1]
    k0 = int((lo_q - first_full) // bq) - 1     # one beat before the first note, one after the last
    k1 = int((hi_q - first_full) // bq) + 2
    grid = [first_full + k * bq for k in range(k0, k1 + 1)]
    beats = [time_at(q) for q in grid]
    for i in range(1, len(beats)):              # keep the beats strictly increasing at the ends
        if beats[i] <= beats[i - 1] + 0.05:
            beats[i] = beats[i - 1] + 0.05
    bar_one = (-k0) % num                       # grid[-k0] is first_full; any beat a whole bar away is a bar line too
    return dict(meter=meter, num=num, beat_quarters=float(bq), beats=beats, bar_one=bar_one,
                meters_found=sorted(set(meters)), bars=len(starts))


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    midi = Path(sys.argv[1])
    import numpy as np
    from duet import DuET
    from duet.midi import read_performance_midi

    log = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        warnings.simplefilter("ignore")
        model = DuET.from_pretrained(MODEL_ID)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "duet"
            model.transcribe(str(midi), str(out))
            z = np.load(out / "score.npz", allow_pickle=False)
            records = json.loads((out / "notes.json").read_text())
            perf = read_performance_midi(midi)
    onsets = [float(t) for t in perf["ref_onset"]]
    notes = z["notes"]
    if len(records) != len(notes):
        raise SystemExit("DuET's notes.json and score.npz disagree on the number of notes.")
    result = beats_from_score([float(q) for q in notes[:, 1]], [onsets[r["input_id"]] for r in records],
                              [bool(d == 0) for d in notes[:, 2]], z["bar_starts"], z["bar_lengths"],
                              [str(m) for m in z["meters"]])
    result.update(first_onset=min(onsets), model=MODEL_ID, device=str(model.device),
                  weights_sha256=model.metadata.get("weights_sha256", ""))
    print(json.dumps(result))


if __name__ == "__main__":
    main()

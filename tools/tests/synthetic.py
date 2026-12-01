"""Fake performances made from a score, with a known answer.

The score is played through with its repeats, a wandering tempo, timing jitter,
a few dropped notes and a few wrong extra notes. Because the true note pairing
is known, this measures how often the aligner finds the first pass of a phrase
and pairs its notes correctly. It checks the tooling, not the model.
"""
from __future__ import annotations

import numpy as np

from tools.align.midi import PerfNote
from tools.align.musicxml import Score


def unfold(score: Score) -> list:
    """Measure indices in played order (simple repeats and first/second endings)."""
    ms = score.measures
    order, i, start, second_pass, guard = [], 0, 0, False, 0
    while i < len(ms) and guard < 10 * len(ms):
        guard += 1
        m = ms[i]
        if m.repeat_start and not second_pass:
            start = i
        if second_pass and m.endings and "2" not in m.endings:
            i += 1
            continue
        order.append(i)
        if m.repeat_end:
            if not second_pass:
                second_pass, i = True, start
                continue
            second_pass, start = False, i + 1
        i += 1
    return order


def perform(score: Score, seed: int = 0, spq: float = 0.55, drop: float = 0.03, extra: float = 0.02,
            jitter: float = 0.015, lead: float = 2.0):
    """Return (performance notes, sources).

    sources[i] says where performance note i came from: (measure index, onset
    inside the measure in quarters, pitch, play-through number of that measure),
    or None for a wrong extra note.
    """
    rng = np.random.default_rng(seed)
    ms = score.measures
    by_measure = {}
    for n in score.notes:
        by_measure.setdefault(n.measure, []).append(n)
    notes, times_played = [], {}
    t, rate = lead, spq
    for mi in unfold(score):
        m = ms[mi]
        rate = float(np.clip(rate * np.exp(rng.normal(0, 0.03)), 0.7 * spq, 1.4 * spq))   # tempo drift
        times_played[mi] = times_played.get(mi, 0) + 1
        played = set()
        for n in by_measure.get(mi, []):
            key = (round(n.onset - m.start, 3), n.pitch)
            if key in played:                      # two voices on one notehead: one key press
                continue
            played.add(key)
            if rng.random() < drop:
                continue
            onset = t + (n.onset - m.start) * rate + rng.normal(0, jitter) - (0.06 if n.grace else 0.0)
            dur = max(0.05, max(n.duration, 0.2) * rate * rng.uniform(0.6, 1.1))
            notes.append(([onset, onset + dur, n.pitch, int(rng.integers(40, 100))],
                          (mi, key[0], n.pitch, times_played[mi])))
            if rng.random() < extra:
                wrong = n.pitch + int(rng.choice([-12, -2, -1, 1, 2, 12]))
                notes.append(([onset + rng.normal(0, 0.02), onset + dur, wrong, int(rng.integers(30, 70))], None))
        t += (m.end - m.start) * rate
    notes.sort(key=lambda x: (x[0][0], x[0][2]))
    return [PerfNote(i, *n) for i, (n, _) in enumerate(notes)], [src for _, src in notes]

"""Find a score phrase inside a performance, match its notes, and cut the performance.

Three stages:

1. locate   subsequence DTW between piano rolls of the score excerpt (plus one
            bar of context on each side) and the whole performance. Several
            candidate positions are kept, because a phrase can come back in a
            repeat or in a varied form.
2. match    notes are paired pitch by pitch, in order, close to the time the
            DTW path predicts; the time map is then refined from the matches
            and the pairing is redone with a tighter tolerance.
3. choose   the earliest candidate whose match rate is within a hair of the
            best one wins (so the first pass of a repeat is taken).

Every match gets a confidence from its timing residual against its neighbours.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HOP = 0.05            # seconds per performance frame
MAX_CANDIDATES = 10
BEND = 0.15           # extra DTW cost for a step that stretches or squeezes time
STIFF_BEND = 0.5      # retry with this when the first time map squeezes a stretch of music to a point
TEMPO_FACTORS = (0.6, 0.75, 0.93, 1.15, 1.43)


@dataclass
class ScoreNote:
    id: str
    onset: float      # quarters, in full-score time
    duration: float
    pitch: int
    role: str         # "prev", "core" or "next"
    measure: int = 0  # 1-based bar inside the phrase (core notes)
    staff: int = 1
    grace: bool = False


@dataclass
class Result:
    ok: bool
    reason: str = ""
    rows: list = field(default_factory=list)      # alignment rows, see build_rows
    members: list = field(default_factory=list)   # performance notes kept in the phrase
    pedal: list = field(default_factory=list)     # sustain-pedal events kept in the phrase
    window: tuple = (0.0, 0.0)                    # (start, end) in recording seconds
    stats: dict = field(default_factory=dict)


def _roll(onsets, durations, pitches, hop, n_frames, max_frames):
    roll = np.zeros((n_frames, 88), dtype=np.float32)
    for on, dur, p in zip(onsets, durations, pitches):
        if not 21 <= p <= 108:
            continue
        a = int(round(on / hop))
        if a < 0 or a >= n_frames:
            continue
        b = min(max(a + 1, int(round((on + dur) / hop))), a + max_frames)
        roll[a:b, p - 21] += 1.0          # sounding
        roll[a:a + 2, p - 21] += 2.0      # onset emphasis
    norm = np.linalg.norm(roll, axis=1, keepdims=True)
    return roll / np.maximum(norm, 1e-9)


def _subsequence_dtw(cost, bend=BEND):
    """Accumulated cost for matching all rows against any stretch of columns.

    Steps that stretch or squeeze time (anything but the diagonal) pay BEND extra,
    so that runs of identical chords are not collapsed onto each other.
    """
    n, m = cost.shape
    acc = np.empty((n, m), dtype=np.float64)
    acc[0] = cost[0]
    for i in range(1, n):
        prev = acc[i - 1]
        diag = np.concatenate(([np.inf], prev[:-1]))
        enter = np.minimum(diag, prev + bend) + cost[i]          # arrive from the row above
        run = np.cumsum(cost[i] + bend, dtype=np.float64)        # then slide along the row
        acc[i] = run + np.minimum.accumulate(enter - run)
    return acc


def _backtrack(acc, cost, end, bend=BEND):
    i, j = acc.shape[0] - 1, end
    path = [(i, j)]
    while i > 0:
        options = [(acc[i - 1, j] + bend, i - 1, j)]
        if j > 0:
            options.append((acc[i - 1, j - 1], i - 1, j - 1))
            options.append((acc[i, j - 1] + bend, i, j - 1))
        _, i, j = min(options)
        path.append((i, j))
    return path[::-1]


def _candidates(acc):
    """End columns of the best few placements, at least half a phrase apart."""
    last = acc[-1]
    n = acc.shape[0]
    picked = []
    for j in np.argsort(last):
        if len(picked) >= MAX_CANDIDATES:
            break
        if all(abs(int(j) - p) > n // 2 for p in picked):
            picked.append(int(j))
    return picked


def _pitch_matching(score_notes, predicted, perf_notes, tol):
    """Order-preserving pairing per pitch. Returns {score position: perf position}."""
    pairs = {}
    by_pitch_s, by_pitch_p = {}, {}
    for k, n in enumerate(score_notes):
        by_pitch_s.setdefault(n.pitch, []).append(k)
    for k, n in enumerate(perf_notes):
        by_pitch_p.setdefault(n.pitch, []).append(k)
    for pitch, s_idx in by_pitch_s.items():
        p_idx = by_pitch_p.get(pitch, [])
        if not p_idx:
            continue
        s_idx = sorted(s_idx, key=lambda k: predicted[k])
        a, b = len(s_idx), len(p_idx)
        dp = np.zeros((a + 1, b + 1))
        dp[1:, 0] = np.arange(1, a + 1) * tol
        move = np.zeros((a + 1, b + 1), dtype=np.int8)     # 1 pair, 2 skip score, 3 skip perf
        move[1:, 0] = 2
        move[0, 1:] = 3
        for x in range(1, a + 1):
            tau = predicted[s_idx[x - 1]]
            for y in range(1, b + 1):
                d = abs(perf_notes[p_idx[y - 1]].onset - tau)
                pair = dp[x - 1, y - 1] + d if d <= tol else np.inf
                skip_s = dp[x - 1, y] + tol
                skip_p = dp[x, y - 1]
                dp[x, y], move[x, y] = min((pair, 1), (skip_s, 2), (skip_p, 3))
        x, y = a, b
        while x > 0 or y > 0:
            mv = move[x, y]
            if mv == 1:
                pairs[s_idx[x - 1]] = p_idx[y - 1]
                x, y = x - 1, y - 1
            elif mv == 2:
                x -= 1
            else:
                y -= 1
    return pairs


def _refined_map(score_notes, perf_notes, pairs, base):
    """Time map = DTW map plus the interpolated residual of the matched onset groups."""
    groups = {}
    for s, p in pairs.items():
        groups.setdefault(round(score_notes[s].onset, 6), []).append(perf_notes[p].onset)
    qs = np.array(sorted(groups))
    if len(qs) == 0:
        return base, qs, np.array([])
    resid = np.array([np.median(groups[q]) for q in qs]) - base(qs)
    return (lambda q: base(q) + np.interp(q, qs, resid)), qs, resid


def _rescue(score_notes, perf_notes, pairs, predicted, spq):
    """Pair leftover score notes with a same-pitch performance note lying between the
    matched onsets just before and just after them (rubato can push a note far from
    where a smooth tempo predicts it, but not past its neighbours)."""
    used = set(pairs.values())
    groups = {}
    for s, p in pairs.items():
        groups.setdefault(round(score_notes[s].onset, 6), []).append(perf_notes[p].onset)
    reach = max(1.5, 4 * spq)
    changed = True
    while changed:
        changed = False
        todo = sorted((k for k in range(len(score_notes)) if k not in pairs), key=lambda k: score_notes[k].onset)
        for s in todo + todo[::-1]:          # forwards, then backwards so rescued notes anchor their neighbours
            if s in pairs:
                continue
            q = round(score_notes[s].onset, 6)
            earlier = [g for g in groups if g < q]
            later = [g for g in groups if g > q]
            lo = max(groups[max(earlier)]) - 0.05 if earlier else None
            hi = min(groups[min(later)]) + 0.05 if later else None
            if q in groups:
                lo = max(lo if lo is not None else -np.inf, min(groups[q]) - 0.2)
                hi = min(hi if hi is not None else np.inf, max(groups[q]) + 0.2)
            if lo is None and hi is None:
                continue
            lo = hi - reach if lo is None else lo
            hi = lo + reach if hi is None else hi
            options = [k for k, n in enumerate(perf_notes)
                       if k not in used and n.pitch == score_notes[s].pitch and lo <= n.onset <= hi]
            if options:
                k = min(options, key=lambda k: abs(perf_notes[k].onset - predicted[s]))
                pairs[s] = k
                used.add(k)
                groups.setdefault(q, []).append(perf_notes[k].onset)
                changed = True
    return pairs


def _anchor_map(score_notes, perf_notes, pairs, base):
    """Straight lines between the matched anchor onsets (the DTW map only outside them)."""
    groups = {}
    for s, p in pairs.items():
        groups.setdefault(round(score_notes[s].onset, 6), []).append(perf_notes[p].onset)
    qs = np.array(sorted(groups))
    ts = np.maximum.accumulate(np.array([np.median(groups[q]) for q in qs]))

    def mapped(q):
        q = np.asarray(q, dtype=float)
        t = np.interp(q, qs, ts)
        t = np.where(q < qs[0], base(q) + (ts[0] - base(qs[0])), t)
        return np.where(q > qs[-1], base(q) + (ts[-1] - base(qs[-1])), t)
    return mapped


def _match_candidate(all_notes, perf_notes, path, q_start, hop_q, spq):
    path = np.array(path)
    frames = np.unique(path[:, 0])
    cols = np.array([path[path[:, 0] == f, 1].mean() for f in frames])
    q_pts = q_start + frames * hop_q
    t_pts = np.maximum.accumulate(cols * HOP)

    def base(q):
        q = np.asarray(q, dtype=float)
        t = np.interp(q, q_pts, t_pts)
        t = np.where(q > q_pts[-1], t_pts[-1] + (q - q_pts[-1]) * spq, t)
        return np.where(q < q_pts[0], t_pts[0] + (q - q_pts[0]) * spq, t)

    lo, hi = t_pts[0] - 3.0, t_pts[-1] + 3.0
    local = [n for n in perf_notes if lo <= n.onset <= hi]
    if not local:
        return None
    # Two voices sharing one notehead (same onset and pitch) are one key press.
    first, twin_of = {}, {}
    for k, n in enumerate(all_notes):
        key = (round(n.onset, 6), n.pitch)
        if key in first:
            twin_of[k] = first[key]
        else:
            first[key] = k
    uniq_idx = [k for k in range(len(all_notes)) if k not in twin_of]
    score_notes = [all_notes[k] for k in uniq_idx]

    q_all = np.array([n.onset for n in score_notes])
    pairs = _pitch_matching(score_notes, base(q_all), local, max(0.25, 0.5 * spq))
    refined, _, _ = _refined_map(score_notes, local, pairs, base)
    tol = max(0.15, 0.4 * spq)
    pairs = _pitch_matching(score_notes, refined(q_all), local, tol)

    # Repeated chords can be paired one repetition off, and such a slip is self-consistent.
    # Notes whose pitch does not come back nearby cannot slip, so when there are enough of
    # them the time map is rebuilt from those alone and everything is paired again.
    gap_q = 2 * tol / spq
    by_pitch = {}
    for k, n in enumerate(score_notes):
        by_pitch.setdefault(n.pitch, []).append(n.onset)
    anchors = {k for k, n in enumerate(score_notes)
               if all(abs(n.onset - o) >= gap_q or abs(n.onset - o) < 1e-9 for o in by_pitch[n.pitch])}
    anchor_pairs = {k: p for k, p in pairs.items() if k in anchors}
    groups_all = len({round(n.onset, 6) for n in score_notes})
    groups_anchor = len({round(score_notes[k].onset, 6) for k in anchor_pairs})
    if groups_anchor >= max(4, 0.15 * groups_all):
        again = _pitch_matching(score_notes, _anchor_map(score_notes, local, anchor_pairs, base)(q_all), local, tol)
        if len(again) >= 0.97 * len(pairs):
            pairs = again
    refined, _, _ = _refined_map(score_notes, local, pairs, base)
    pairs = _rescue(score_notes, local, pairs, refined(q_all), spq)

    pairs = {uniq_idx[a]: p for a, p in pairs.items()}
    for k, twin in twin_of.items():
        if twin in pairs:
            pairs[k] = pairs[twin]
    refined, qs, resid = _refined_map(all_notes, local, pairs, base)
    core = [k for k, n in enumerate(all_notes) if n.role == "core"]
    rate = sum(1 for k in core if k in pairs) / max(1, len(core))
    return dict(pairs=pairs, local=local, base=base, refined=refined, qs=qs, resid=resid,
                rate=rate, start=t_pts[0])


def _confidence(score_notes, cand, spq):
    """Timing residual of each match against a map built from the other onset groups."""
    conf = {}
    qs, resid, base = cand["qs"], cand["resid"], cand["base"]
    sigma = max(0.08, 0.3 * spq)
    for s, p in cand["pairs"].items():
        q = round(score_notes[s].onset, 6)
        keep = qs != q
        if keep.sum() >= 2:
            expected = float(base(q)) + float(np.interp(q, qs[keep], resid[keep]))
        else:
            expected = float(cand["refined"](q))
        r = abs(cand["local"][p].onset - expected)
        conf[s] = float(np.exp(-0.5 * (r / sigma) ** 2))
    return conf


def align_phrase(score_notes, perf_notes, pedal, q_core, spq_guess, q_piece0=0.0, min_start_fraction=0.75):
    """Locate and match one phrase.

    score_notes: ScoreNote list covering the phrase and its context bars.
    q_core: (start, end) of the phrase in full-score quarters.
    spq_guess: rough seconds per quarter for the whole performance.
    q_piece0: full-score time of the first bar of the piece.
    """
    if not perf_notes or not any(n.role == "core" for n in score_notes):
        return Result(False, "no notes")
    q_ctx0 = min(n.onset for n in score_notes)
    q_ctx1 = max(max(n.onset + max(n.duration, 0.25) for n in score_notes), q_core[1])
    perf_end = max(n.offset for n in perf_notes)
    m = int(perf_end / HOP) + 2
    perf_roll = _roll([n.onset for n in perf_notes], [n.offset - n.onset for n in perf_notes],
                      [n.pitch for n in perf_notes], HOP, m, int(2.0 / HOP))

    def choose(cands):
        # Identical music can come back (a repeat, a reprise): take the earliest placement whose
        # match rate is close to the best. The start-time bound rules out look-alike phrases
        # that come earlier in the score.
        top = max(c["rate"] for c in cands)
        return min((c for c in cands if c["rate"] >= top - 0.05), key=lambda c: c["start"])

    search = (score_notes, perf_notes, perf_roll, q_ctx0, q_ctx1, spq_guess, q_piece0, min_start_fraction)
    candidates = _search(*search, bend=BEND)
    if not candidates:
        return Result(False, "phrase not found in the performance")
    chosen = choose(candidates)
    # Runs of identical chords can be squeezed onto one chord, which is cheaper for the DTW
    # than following a free tempo. If that happened, search again with costlier bends.
    # The retry wins only if it matches more notes.
    if _collapsed(chosen, q_ctx0, q_ctx1):
        stiff = _search(*search, bend=STIFF_BEND)
        if stiff and choose(stiff)["rate"] > chosen["rate"]:
            chosen = choose(stiff)
            candidates += stiff
    return _cut(score_notes, chosen, pedal, q_core, len(candidates))


def _collapsed(cand, q0, q1, span=2.0):
    """True if the time map gives some `span` quarters less than a fifth of the expected time."""
    qs = np.arange(q0, max(q0, q1 - span) + 1e-9, 0.25)
    if len(qs) == 0:
        return False
    gained = cand["base"](qs + span) - cand["base"](qs)
    return bool(np.min(gained) < 0.2 * span * cand["spq"])


def _search(score_notes, perf_notes, perf_roll, q_ctx0, q_ctx1, spq_guess, q_piece0, min_start_fraction, bend):
    """Shortlist placements with subsequence DTW at a few tempi, then note-match each one."""
    scored = []
    for factor in TEMPO_FACTORS:
        spq = spq_guess * factor
        hop_q = HOP / spq
        n_frames = int((q_ctx1 - q_ctx0) / hop_q) + 1
        if n_frames < 8 or n_frames > 4000:
            continue
        score_roll = _roll([n.onset - q_ctx0 for n in score_notes], [max(n.duration, 0.25) for n in score_notes],
                           [n.pitch for n in score_notes], hop_q, n_frames, int(2.0 / HOP))
        cost = 1.0 - score_roll @ perf_roll.T
        silent_s = ~score_roll.any(axis=1)
        silent_p = ~perf_roll.any(axis=1)
        cost[np.ix_(silent_s, silent_p)] = 0.3
        acc = _subsequence_dtw(cost, bend)
        for end in _candidates(acc):
            scored.append((acc[-1, end] / n_frames, end, acc, cost, hop_q))
    scored.sort(key=lambda s: s[0])

    # The context bars can differ between passes (a repeat sends the music elsewhere),
    # so the DTW cost only shortlists placements; the note match rate decides.
    candidates, seen = [], []
    for cost_n, end, acc, cost, hop_q in scored:
        if len(candidates) >= MAX_CANDIDATES:
            break
        path = _backtrack(acc, cost, end, bend)
        start_t = path[0][1] * HOP
        if any(abs(start_t - s) < 1.0 for s in seen):
            continue
        seen.append(start_t)
        local_spq = max((path[-1][1] - path[0][1]) * HOP, 0.5) / (q_ctx1 - q_ctx0)
        # The performance cannot reach this phrase before playing what precedes it.
        if start_t < min_start_fraction * local_spq * (q_ctx0 - q_piece0) - 2.0:
            continue
        cand = _match_candidate(score_notes, perf_notes, path, q_ctx0, hop_q, local_spq)
        if cand:
            cand["spq"] = local_spq
            candidates.append(cand)
    return candidates


def _cut(score_notes, cand, pedal, q_core, n_candidates):
    pairs, local, refined, spq = cand["pairs"], cand["local"], cand["refined"], cand["spq"]
    conf = _confidence(score_notes, cand, spq)
    role_of_perf = {p: score_notes[s].role for s, p in pairs.items()}
    core_on = [local[p].onset for s, p in pairs.items() if score_notes[s].role == "core"]
    if not core_on:
        return Result(False, "no phrase note was matched")
    next_q = [n.onset for n in score_notes if n.role == "next"]
    has_next = bool(next_q)
    b0 = min(core_on) - 0.03
    predicted_end = float(refined(q_core[1]))
    if has_next:
        # Cut at the first note of the following bar when it was matched; otherwise at
        # the predicted bar line (any later matched note of that bar caps it).
        downbeat = [local[p].onset for s, p in pairs.items()
                    if score_notes[s].role == "next" and score_notes[s].onset <= min(next_q) + 1e-6]
        later = [local[p].onset for s, p in pairs.items() if score_notes[s].role == "next"]
        b1 = (min(downbeat) if downbeat else min(later + [predicted_end + 0.15 * spq])) - 0.03
        b1 = max(b1, max(core_on) + 0.02)
    else:
        b1 = max(n.offset for n in local) + 0.5

    members = []
    for k, n in enumerate(local):
        role = role_of_perf.get(k)
        if role == "core" or (role is None and b0 <= n.onset < b1):
            members.append(k)
    shift = b0 - 0.5                       # first note lands 0.5 s into the file
    new_index = {k: i for i, k in enumerate(members)}
    out_notes = [(local[k].onset - shift, min(local[k].offset, b1 if has_next else local[k].offset) - shift,
                  local[k].pitch, local[k].velocity) for k in members]
    out_notes = [(on, max(off, on + 0.02), p, v) for on, off, p, v in out_notes]
    state = 0
    for t, v in pedal:
        if t <= b0:
            state = v
    out_pedal = [(0.0, state)] + [(t - shift, v) for t, v in pedal if b0 < t < b1] + [(b1 - shift, 0)]

    rows = []
    q0 = q_core[0]
    matched_perf = set()
    for s, n in enumerate(score_notes):
        if n.role != "core":
            continue
        row = dict(label="deletion", score_id=n.id, bar=n.measure, score_onset_q=round(n.onset - q0, 4),
                   score_pitch=n.pitch, staff=n.staff, grace=int(n.grace),
                   perf_index="", perf_onset_s="", perf_velocity="", confidence=0.0)
        if s in pairs:
            p = pairs[s]
            matched_perf.add(p)
            row.update(label="match", perf_index=new_index[p], perf_onset_s=round(local[p].onset - shift, 4),
                       perf_velocity=local[p].velocity, confidence=round(conf[s], 3))
        rows.append(row)
    for k in members:
        if k not in matched_perf:
            rows.append(dict(label="insertion", score_id="", bar="", score_onset_q="", score_pitch=local[k].pitch,
                             staff="", grace="", perf_index=new_index[k],
                             perf_onset_s=round(local[k].onset - shift, 4),
                             perf_velocity=local[k].velocity, confidence=0.0))
    n_core = sum(1 for n in score_notes if n.role == "core")
    n_match = sum(1 for r in rows if r["label"] == "match")
    n_ins = sum(1 for r in rows if r["label"] == "insertion")
    confs = [r["confidence"] for r in rows if r["label"] == "match"]
    stats = dict(score_notes=n_core, matched=n_match, deletions=n_core - n_match, insertions=n_ins,
                 perf_notes=len(members), match_rate=round(n_match / max(1, n_core), 3),
                 insertion_rate=round(n_ins / max(1, len(members)), 3),
                 mean_confidence=round(float(np.mean(confs)), 3) if confs else 0.0,
                 low_confidence=sum(1 for c in confs if c < 0.5),
                 seconds_per_quarter=round(float(spq), 3), candidates=n_candidates)
    return Result(True, "", rows, out_notes, out_pedal, (float(b0), float(b1)), stats)

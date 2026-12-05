"""Rule: re-choose the metric level (the scale of the written note values).

Two parts: `rescale()` rewrites the model's tokens at 2x or 0.5x note values, and
`prior_scale()` decides whether to, by asking which reading (as written, doubled,
halved) looks most like real notation of the same performance: its tempo in seconds per
quarter together with its note density per quarter, scored against the same two numbers
measured on true scores of ASAP training pieces (metric_prior.json). The written reading
is kept unless another is more likely by more than MARGIN (log density).

An earlier version let the model itself judge the readings by likelihood; the model always
prefers its first choice, so that is kept only as `choose()` for the record (results/rules.md).

The baseline often writes a phrase at half the right note values: it puts a bar line at
only every other real bar line, so each of its bars holds two real bars and every note
gets half its value. The music sounds the same; the notation is wrong.

This rule builds two more readings of the model's own output, with every onset and
duration doubled (each bar split in two) and halved (pairs of bars merged), scores all
three with the model itself (teacher-forced log-likelihood of the output tokens given the
performance), and keeps the most likely one. It changes nothing else, uses no training,
and runs at output time.

Token layout (Beyer & Dai's tokenizer, PARAMS there): per note, "offset" is the position
inside its bar in 1/24 quarters (0..144) and "duration" is in 1/24 quarters (0..96).
"downbeat" is 0 except on the first note of a new bar, where it is 1 + 24 * (length in
quarters of the bar that just ended). The very first note has 0.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SCALES = (1.0, 2.0, 0.5)
PRIOR_PATH = __import__("pathlib").Path(__file__).with_name("metric_prior.json")
_PRIOR = None
MAX = {"offset": 144, "duration": 96, "downbeat": 145}


def _indices(y: dict) -> dict:
    return {k: y[k][0].argmax(-1).clone() for k in ("offset", "duration", "downbeat")}


def _rebuild(y: dict, idx: dict) -> dict:
    out = {k: v.clone() for k, v in y.items()}
    for k, ix in idx.items():
        out[k] = F.one_hot(ix.clamp(0, y[k].shape[-1] - 1), num_classes=y[k].shape[-1]).unsqueeze(0).to(y[k].dtype)
    return out


def bars(idx: dict) -> list:
    """(first note, last note + 1, length in 1/24 quarters) for each bar, in note order.

    A bar's length is written on the first note of the next bar; the last bar is
    assumed as long as the one before it.
    """
    n = len(idx["offset"])
    starts = [0] + [i for i in range(1, n) if int(idx["downbeat"][i]) > 0]
    lengths = [int(idx["downbeat"][i]) - 1 for i in starts[1:]]
    lengths.append(lengths[-1] if lengths else 96)
    ends = starts[1:] + [n]
    # The model sometimes restarts the offsets at the top of a bar without writing a bar
    # line (its generate() only half enforces one). Such a drop of half a bar or more
    # starts a bar of the same length.
    out = []
    for s, e, length in zip(starts, ends, lengths):
        cut = s
        for i in range(s + 1, e):
            if int(idx["offset"][i]) + length / 2 <= int(idx["offset"][i - 1]):
                out.append((cut, i, length))
                cut = i
        out.append((cut, e, length))
    return out


def rescale(y: dict, scale: float, why: list | None = None) -> dict | None:
    """The same notes at `scale` times their written values, with bars re-cut so each keeps its length.

    Doubling splits every bar in two; halving merges bars in pairs. Returns None if the
    result does not fit the token grid; `why`, if given, receives the reason.
    """
    def refuse(reason):
        if why is not None:
            why.append(reason)
        return None

    if scale == 1.0:
        return y
    idx = _indices(y)
    n = len(idx["offset"])
    if n == 0:
        return refuse("does not fit the token grid")
    segs = bars(idx)
    off, dur, db = idx["offset"].clone(), idx["duration"].clone(), torch.zeros_like(idx["downbeat"])
    if scale == 2.0:
        carry = None                       # length to write on the next bar's first note
        for k, (s, e, length) in enumerate(segs):
            last = k == len(segs) - 1
            if s > 0:
                db[s] = carry + 1
            late = [i for i in range(s, e) if int(idx["offset"][i]) * 2 >= length]
            if late:
                split = late[0]
                if any(int(idx["offset"][i]) * 2 < length for i in range(split, e)):
                    return refuse("notes out of order around the new bar line")
                if split > s:
                    db[split] = length + 1
                elif s > 0:                # empty first half: the bar before absorbs it as a longer bar
                    if carry + length > MAX["downbeat"] - 1:
                        return refuse("empty first half and the bar before would be too long")
                    db[s] = carry + length + 1
                carry = length
            else:
                carry = 2 * length         # nothing in the second half: one long bar
                if carry > MAX["downbeat"] - 1 and not last:     # the last bar's length is never written
                    return refuse("bar with an empty second half would be too long")
            for i in range(s, e):
                o = int(idx["offset"][i]) * 2
                o = o - length if o >= length else o
                if o >= length or o > MAX["offset"]:
                    return refuse("a note lies past the end of its bar")
                off[i] = o
            dur[s:e] = (dur[s:e] * 2).clamp(max=MAX["duration"])
    elif scale == 0.5:
        pending = None
        for k, (s, e, length) in enumerate(segs):
            first = k % 2 == 0
            if first:
                if s > 0:
                    db[s] = pending + 1
                shift, pair_len = 0, length
            else:
                shift = segs[k - 1][2]
                pair_len = segs[k - 1][2] + length
            for i in range(s, e):
                o = int(off[i]) + shift
                if o % 2:
                    return refuse("would need 1/48-quarter resolution")
                off[i] = o // 2
            if any(int(d) % 2 for d in dur[s:e]):
                return refuse("does not fit the token grid")
            dur[s:e] = dur[s:e] // 2
            pending = pair_len // 2 if not first else length // 2
            if not first and pair_len % 2:
                return refuse("does not fit the token grid")
            if first and k == len(segs) - 1 and length % 2:
                return refuse("does not fit the token grid")
    else:
        raise ValueError(scale)
    return _rebuild(y, dict(offset=off, duration=dur, downbeat=db))


@torch.no_grad()
def log_likelihood(model, x: dict, y: dict) -> float:
    """Sum over notes and output streams of log p(token | performance, earlier tokens)."""
    target = {k: v for k, v in y.items() if k != "pad"}
    target["pad"] = y["pad"].squeeze(-1).long() if y["pad"].ndim == 3 else y["pad"].long()
    logits = model.forward(x, target)
    total = 0.0
    for k, v in target.items():
        if k == "pad" or k not in logits:
            continue
        lp = F.log_softmax(logits[k].float(), dim=-1)
        total += float((lp * v.float()).sum())
    return total


def choose(model, x: dict, y: dict) -> tuple:
    """The most likely of the original, doubled and halved readings: (tokens, scale, scores)."""
    n = x["pitch"].shape[0]                                 # infer() pads its output to the chunk length
    xb = {k: v.unsqueeze(0) for k, v in x.items()}          # unbatched tokenizer output
    yb = {k: v[:n].unsqueeze(0) for k, v in y.items()}      # unbatched infer() output, real notes only
    xb = {k: v.to(model.device) for k, v in xb.items()}
    yb = {k: v.to(model.device) for k, v in yb.items()}
    scores = {}
    candidates = {}
    for s in SCALES:
        cand = rescale(yb, s)
        if cand is None:
            continue
        candidates[s] = cand
        scores[s] = log_likelihood(model, xb, cand)
    best = max(scores, key=scores.get)
    out = {k: v[0].cpu() for k, v in candidates[best].items()}
    return out, best, scores


def _prior():
    global _PRIOR
    if _PRIOR is None:
        import json
        import numpy as np
        doc = json.loads(PRIOR_PATH.read_text())
        pts = np.array(doc["points"], dtype=float)
        mu, sd = pts.mean(0), pts.std(0)
        _PRIOR = ((pts - mu) / sd, mu, sd, doc["bandwidth"])
    return _PRIOR


def prior_logp(spq: float, onsets_per_q: float) -> float:
    """Log kernel density of (log spq, log onsets per quarter) under the ASAP prior."""
    import math
    import numpy as np
    z_pts, mu, sd, bw = _prior()
    z = (np.array([math.log(spq), math.log(onsets_per_q)]) - mu) / sd
    d2 = ((z_pts - z) ** 2).sum(1) / (2 * bw * bw)
    return float(np.log(np.exp(-d2).mean() + 1e-300))


def reading_features(onsets_q: list, perf_onsets_s: list) -> tuple:
    """(seconds per quarter, distinct onsets per quarter) of a written reading."""
    q = sorted({round(o, 4) for o in onsets_q})
    t = sorted(perf_onsets_s)
    span_q, span_s = (q[-1] - q[0]) if len(q) > 1 else 0.0, (t[-1] - t[0]) if len(t) > 1 else 0.0
    if span_q <= 0 or span_s <= 0:
        return None, None
    return span_s / span_q, len(q) / span_q


def prior_scale(onsets_q: list, perf_onsets_s: list, margin: float) -> tuple:
    """The scale (1, 2 or 0.5) to apply to the written note values, and the log-density gain."""
    spq, dens = reading_features(onsets_q, perf_onsets_s)
    if spq is None:
        return 1.0, 0.0
    base = prior_logp(spq, dens)
    best, gain = 1.0, 0.0
    for s in (2.0, 0.5):                      # doubling the note values halves spq and density
        g = prior_logp(spq / s, dens / s) - base
        if g > margin and g > gain:
            best, gain = s, g
    return best, gain

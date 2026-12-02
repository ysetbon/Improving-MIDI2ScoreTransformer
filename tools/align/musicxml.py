"""Minimal MusicXML reader and bar-range excerpter.

Everything is measured in quarter notes. Measures are addressed by their
0-based index in document order (not by printed number, which repeats under
volta endings and is 0 for a pickup).
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction

STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Child order inside <attributes> required by the MusicXML schema.
ATTR_ORDER = ["divisions", "key", "time", "staves", "part-symbol", "instruments",
              "clef", "staff-details", "transpose", "directive", "measure-style"]


@dataclass
class Note:
    id: str
    part: int
    measure: int          # index of the measure holding the note's onset
    onset: float          # quarters from the start of the score
    duration: float       # quarters, ties merged; 0 for grace notes
    pitch: int            # MIDI number
    staff: int
    voice: str
    grace: bool


@dataclass
class Measure:
    index: int
    number: str
    start: float
    end: float
    implicit: bool = False
    repeat_start: bool = False
    repeat_end: bool = False
    endings: list = field(default_factory=list)   # volta numbers touching this bar
    time: str = ""                                # time signature in force
    tie_in: bool = False                          # a note is tied in from the previous bar
    n_onsets: int = 0


@dataclass
class Score:
    path: str
    notes: list
    measures: list

    def notes_in(self, m0: int, m1: int):
        return [n for n in self.notes if m0 <= n.measure <= m1]


def _text(el, tag, default=None):
    c = el.find(tag)
    return c.text.strip() if c is not None and c.text else default


def _pitch(note_el):
    p = note_el.find("pitch")
    if p is None:
        return None
    return (12 * (int(_text(p, "octave")) + 1) + STEP[_text(p, "step")]
            + int(round(float(_text(p, "alter", "0")))))


def read_score(path: str) -> Score:
    root = ET.parse(path).getroot()
    if root.tag != "score-partwise":
        raise ValueError(f"{path}: only score-partwise MusicXML is supported")
    parts = root.findall("part")
    n_meas = len(parts[0].findall("measure"))
    raw = []                       # (part, measure index, onset in measure, dur, pitch, staff, voice, grace, ties)
    lengths = [Fraction(0)] * n_meas
    meta = [dict(number="", implicit=False, rs=False, re=False, endings=[], time="") for _ in range(n_meas)]

    for pi, part in enumerate(parts):
        divisions = Fraction(1)
        time = ""
        for mi, meas in enumerate(part.findall("measure")):
            if mi >= n_meas:
                break
            if pi == 0:
                meta[mi]["number"] = meas.get("number", "")
                meta[mi]["implicit"] = meas.get("implicit") == "yes"
            pos = Fraction(0)
            last_onset = Fraction(0)
            reach = Fraction(0)
            for el in meas:
                if el.tag == "attributes":
                    d = _text(el, "divisions")
                    if d:
                        divisions = Fraction(d)
                    t = el.find("time")
                    if t is not None and t.find("beats") is not None:
                        time = f"{_text(t, 'beats')}/{_text(t, 'beat-type')}"
                elif el.tag == "barline":
                    rep = el.find("repeat")
                    if rep is not None:
                        key = "rs" if rep.get("direction") == "forward" else "re"
                        meta[mi][key] = True
                    end = el.find("ending")
                    if end is not None and end.get("number") not in meta[mi]["endings"]:
                        meta[mi]["endings"].append(end.get("number"))
                elif el.tag == "backup":
                    pos -= Fraction(_text(el, "duration", "0")) / divisions
                elif el.tag == "forward":
                    pos += Fraction(_text(el, "duration", "0")) / divisions
                    reach = max(reach, pos)
                elif el.tag == "note":
                    grace = el.find("grace") is not None
                    dur = Fraction(0) if grace else Fraction(_text(el, "duration", "0")) / divisions
                    chord = el.find("chord") is not None
                    onset = last_onset if chord else pos
                    visible = el.get("print-object") != "no" and el.find("cue") is None
                    pitch = _pitch(el)
                    if pitch is not None and visible:
                        ties = {t.get("type") for t in el.findall("tie")}
                        raw.append((pi, mi, onset, dur, pitch, int(_text(el, "staff", "1")),
                                    _text(el, "voice", "1"), grace, ties))
                    if not chord:
                        last_onset = pos
                        pos += dur
                        reach = max(reach, pos)
            lengths[mi] = max(lengths[mi], reach)
            if pi == 0:
                meta[mi]["time"] = time

    starts, t = [], Fraction(0)
    for ln in lengths:
        starts.append(t)
        t += ln
    measures = [Measure(i, meta[i]["number"], float(starts[i]), float(starts[i] + lengths[i]),
                        meta[i]["implicit"], meta[i]["rs"], meta[i]["re"], meta[i]["endings"], meta[i]["time"])
                for i in range(n_meas)]

    notes, open_ties = [], {}      # (part, pitch) -> Note awaiting its tie stop
    raw.sort(key=lambda r: (starts[r[1]] + r[2], r[0], r[4]))
    for pi, mi, onset, dur, pitch, staff, voice, grace, ties in raw:
        absolute = starts[mi] + onset
        key = (pi, pitch)
        if "stop" in ties and key in open_ties:
            head = open_ties[key]
            head.duration = float(absolute + dur) - head.onset
            if absolute == starts[mi]:
                measures[mi].tie_in = True
            if "start" not in ties:
                del open_ties[key]
            continue
        note = Note(f"n{len(notes)}", pi, mi, float(absolute), float(dur), pitch, staff, voice, grace)
        notes.append(note)
        if "start" in ties:
            open_ties[key] = note
    for m in measures:
        m.n_onsets = sum(1 for n in notes if n.measure == m.index)
    return Score(path, notes, measures)


def _leading_attributes(meas):
    """The <attributes> element that precedes any music in a measure, if present."""
    for el in meas:
        if el.tag == "attributes":
            return el
        if el.tag in ("note", "backup", "forward"):
            return None
    return None


def _state_before(measures, m0):
    """Divisions, key, time, staves and clefs in force at the start of measure m0."""
    state = {}
    for meas in measures[:m0]:
        for attrs in meas.iter("attributes"):
            for el in attrs:
                key = (el.tag, el.get("number", "")) if el.tag in ("clef", "key", "staff-details") else (el.tag, "")
                if el.tag in ATTR_ORDER:
                    state[key] = el
    return state


SPANNER_STARTS = {"wedge": ("crescendo", "diminuendo"), "octave-shift": ("up", "down"),
                  "dashes": ("start",), "bracket": ("start",)}


def _drop_dangling_spanners(measures) -> None:
    """Remove hairpins, octave lines, dashes and brackets whose other end is outside the excerpt."""
    def remove(meas, direction, dtype):
        direction.remove(dtype)
        if not direction.findall("direction-type"):
            meas.remove(direction)

    open_ends = {}
    for meas in measures:
        for direction in meas.findall("direction"):
            for dtype in direction.findall("direction-type"):
                for el in list(dtype):
                    if el.tag not in SPANNER_STARTS:
                        continue
                    key = (el.tag, el.get("number", "1"))
                    if el.get("type") in SPANNER_STARTS[el.tag]:
                        open_ends[key] = (meas, direction, dtype)
                    elif el.get("type") == "stop":
                        if key in open_ends:
                            del open_ends[key]
                        elif direction in list(meas) and dtype in list(direction):
                            remove(meas, direction, dtype)
    for meas, direction, dtype in open_ends.values():
        if direction in list(meas) and dtype in list(direction):
            remove(meas, direction, dtype)


def excerpt(path_in: str, path_out: str, m0: int, m1: int) -> None:
    """Write measures m0..m1 (inclusive, document order) as a standalone MusicXML file."""
    tree = ET.parse(path_in)
    root = tree.getroot()
    for part in root.findall("part"):
        measures = part.findall("measure")
        state = _state_before(measures, m0)
        keep = measures[m0:m1 + 1]
        for meas in measures:
            if meas not in keep:
                part.remove(meas)

        first = keep[0]
        lead = _leading_attributes(first)
        if lead is not None:
            for el in lead:
                key = (el.tag, el.get("number", "")) if el.tag in ("clef", "key", "staff-details") else (el.tag, "")
                state[key] = el
            position = list(first).index(lead)
            first.remove(lead)
        else:
            position = 0
            for i, el in enumerate(first):
                if el.tag in ("note", "backup", "forward", "direction", "harmony", "barline"):
                    position = i
                    break
        merged = ET.Element("attributes")
        for tag in ATTR_ORDER:
            for (t, num), el in sorted(state.items(), key=lambda kv: kv[0][1]):
                if t == tag:
                    merged.append(copy.deepcopy(el))
        first.insert(position, merged)

        open_ties, open_slurs = set(), set()
        for i, meas in enumerate(keep):
            meas.set("number", str(i + 1))
            if not (m0 == 0 and i == 0):
                meas.attrib.pop("implicit", None)
            for bar in meas.findall("barline"):
                for tag in ("repeat", "ending"):
                    for el in bar.findall(tag):
                        bar.remove(el)
                if len(bar) == 0 or (i < len(keep) - 1 and _text(bar, "bar-style") in ("light-heavy", "heavy-light")):
                    meas.remove(bar)
            for note in meas.findall("note"):
                pitch = _pitch(note)
                notations = note.findall("notations")
                for tie in note.findall("tie"):
                    if tie.get("type") == "stop" and pitch not in open_ties:
                        note.remove(tie)
                        for nt in notations:
                            for td in nt.findall("tied"):
                                if td.get("type") == "stop":
                                    nt.remove(td)
                for tie in note.findall("tie"):
                    if tie.get("type") == "stop":
                        open_ties.discard(pitch)
                for tie in note.findall("tie"):
                    if tie.get("type") == "start":
                        open_ties.add(pitch)
                for nt in notations:
                    for sl in nt.findall("slur"):
                        num = sl.get("number", "1")
                        if sl.get("type") == "start":
                            open_slurs.add(num)
                        elif num in open_slurs:
                            if sl.get("type") == "stop":
                                open_slurs.discard(num)
                        else:
                            nt.remove(sl)
                    if len(nt) == 0:
                        note.remove(nt)

        # Ties and slurs still open at the end have no partner inside the excerpt.
        for meas in reversed(keep):
            for note in reversed(meas.findall("note")):
                pitch = _pitch(note)
                if pitch in open_ties and any(t.get("type") == "start" for t in note.findall("tie")):
                    open_ties.discard(pitch)
                    for tie in note.findall("tie"):
                        if tie.get("type") == "start":
                            note.remove(tie)
                    for nt in note.findall("notations"):
                        for td in nt.findall("tied"):
                            if td.get("type") == "start":
                                nt.remove(td)
                        if len(nt) == 0:
                            note.remove(nt)
                for nt in note.findall("notations"):
                    for sl in nt.findall("slur"):
                        if sl.get("type") == "start" and sl.get("number", "1") in open_slurs:
                            open_slurs.discard(sl.get("number", "1"))
                            nt.remove(sl)
                    if len(nt) == 0:
                        note.remove(nt)

        _drop_dangling_spanners(keep)

    for credit in root.findall("credit"):
        root.remove(credit)
    ET.indent(tree)
    with open(path_out, "wb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n'
                b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
                b'"http://www.musicxml.org/dtds/partwise.dtd">\n')
        tree.write(f, encoding="UTF-8", xml_declaration=False)

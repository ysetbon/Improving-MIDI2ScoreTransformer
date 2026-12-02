"""Read and write performance MIDI as plain note lists (seconds)."""
from __future__ import annotations

from dataclasses import dataclass

import mido


@dataclass
class PerfNote:
    index: int
    onset: float
    offset: float
    pitch: int
    velocity: int


def read_performance(path: str):
    """Return (notes sorted by onset, sustain-pedal events as (time, value))."""
    mid = mido.MidiFile(path)
    notes, pedal, active, t = [], [], {}, 0.0
    for msg in mid:                      # iterating a MidiFile yields delta times in seconds
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active.setdefault(msg.note, []).append((t, msg.velocity))
        elif msg.type in ("note_off", "note_on"):
            if active.get(msg.note):
                onset, vel = active[msg.note].pop(0)
                notes.append([onset, max(t, onset + 0.01), msg.note, vel])
        elif msg.type == "control_change" and msg.control == 64:
            pedal.append((t, msg.value))
    for pitch, pending in active.items():
        for onset, vel in pending:
            notes.append([onset, max(t, onset + 0.01), pitch, vel])
    notes.sort(key=lambda n: (n[0], n[2]))
    return [PerfNote(i, *n) for i, n in enumerate(notes)], pedal


def write_performance(path: str, notes, pedal=()) -> None:
    """notes: iterable of (onset, offset, pitch, velocity) in seconds."""
    tpq, tempo = 480, 500000
    to_tick = lambda s: int(round(s * 1e6 / tempo * tpq))
    events = []
    for onset, offset, pitch, vel in notes:
        events.append((to_tick(onset), 1, mido.Message("note_on", note=int(pitch), velocity=int(vel))))
        events.append((max(to_tick(offset), to_tick(onset) + 1), 0, mido.Message("note_off", note=int(pitch), velocity=0)))
    for time, value in pedal:
        events.append((to_tick(time), 2, mido.Message("control_change", control=64, value=int(value))))
    events.sort(key=lambda e: (e[0], e[1]))
    track = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=tempo, time=0),
                            mido.Message("program_change", program=0, time=0)])
    last = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    mid = mido.MidiFile(ticks_per_beat=tpq)
    mid.tracks.append(track)
    mid.save(path)

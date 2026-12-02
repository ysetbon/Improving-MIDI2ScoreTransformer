"""Download each piece's score at a pinned commit and convert it to MusicXML.

Humdrum (.krn) files are converted with converter21 + music21 (pure Python).
MuseScore (.mscx) files need the MuseScore command line (pass --mscore or set
the MSCORE environment variable). Nothing here is ever committed: outputs go
to data/_cache/scores/.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
MSCORE_NAMES = ["mscore", "mscore3", "musescore3", "musescore", "mscore4portable", "MuseScore4.exe",
                "MuseScore3.exe", "mscore4", "musescore4"]
MSCORE_PATHS = [r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
                r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe",
                "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
                "/Applications/MuseScore 3.app/Contents/MacOS/mscore"]


def find_mscore(explicit: str | None = None) -> str | None:
    for cand in [explicit, os.environ.get("MSCORE")]:
        if cand and (shutil.which(cand) or Path(cand).exists()):
            return shutil.which(cand) or cand
    for name in MSCORE_NAMES:
        if shutil.which(name):
            return shutil.which(name)
    for path in MSCORE_PATHS:
        if Path(path).exists():
            return path
    return None


def download(piece: dict, cache: Path, mirror: Path | None = None) -> Path:
    src = piece["score"]
    dest = cache / f"{piece['id']}{Path(src['path']).suffix}"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    local = mirror / src["repo"].lower() / src["path"] if mirror else None
    if local and local.exists():          # a local clone of the score repo, used when offline
        shutil.copyfile(local, dest)
        return dest
    url = RAW.format(repo=src["repo"], commit=src["commit"], path=src["path"])
    with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def kern_to_musicxml(src: Path, dest: Path) -> None:
    import converter21
    import music21
    converter21.register()
    music21.converter.parse(str(src), format="humdrum").write("musicxml", str(dest))


def mscx_to_musicxml(src: Path, dest: Path, mscore: str) -> None:
    env = dict(os.environ)
    if sys.platform.startswith("linux") and not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
        env.setdefault("QT_QPA_PLATFORM", "offscreen")      # headless Linux
    # -f lets an older MuseScore read a file saved by a newer 3.x release.
    proc = subprocess.run([mscore, "-f", "-o", str(dest), str(src)], env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if not dest.exists() or dest.stat().st_size == 0:
        raise RuntimeError(f"MuseScore could not convert {src}: {proc.stderr[-400:]}")


def normalize(path: Path) -> None:
    """Fix conversion artefacts in place.

    converter21 pads a pickup bar to full length with invisible rests. Trailing
    invisible rests are removed from every voice, so a pickup bar is as long as
    its notes, and <backup> durations are rebuilt to land on the same position.
    Editorial warning marks are dropped.
    """
    tree = ET.parse(path)
    root = tree.getroot()
    for part in root.findall("part"):
        divisions = Fraction(1)
        nominal = None
        for mi, meas in enumerate(part.findall("measure")):
            for attrs in meas.iter("attributes"):
                if attrs.find("divisions") is not None:
                    divisions = Fraction(attrs.find("divisions").text)
                t = attrs.find("time")
                if t is not None and t.find("beats") is not None:
                    try:
                        nominal = Fraction(int(t.find("beats").text) * 4, int(t.find("beat-type").text))
                    except ValueError:
                        nominal = None
            for d in meas.findall("direction"):
                words = [w.text or "" for w in d.iter("words")]
                if words and all(w.strip() in ("", "\u26a0") for w in words) and d.find("sound") is None \
                        and all(c.tag == "words" for dt in d.findall("direction-type") for c in dt):
                    meas.remove(d)

            def hidden_rest(el):
                return el.tag == "note" and el.find("rest") is not None and el.get("print-object") == "no"

            # Split the bar into runs separated by <backup>; strip trailing hidden rests from each run.
            children = list(meas)
            drop, run = set(), []
            for el in children + [None]:
                if el is None or el.tag == "backup":
                    for prev in reversed(run):
                        if hidden_rest(prev):
                            drop.add(prev)
                        elif prev.tag in ("note", "forward"):
                            break
                    run = []
                else:
                    run.append(el)
            if not drop:
                continue
            pos_old = pos_new = reach = Fraction(0)
            for el in children:
                if el.tag == "note":
                    dur = Fraction(0)
                    if el.find("grace") is None and el.find("chord") is None and el.find("duration") is not None:
                        dur = Fraction(el.find("duration").text)
                    pos_old += dur
                    if el in drop:
                        meas.remove(el)
                    else:
                        pos_new += dur
                        reach = max(reach, pos_new)
                elif el.tag == "forward":
                    pos_old += Fraction(el.find("duration").text)
                    pos_new += Fraction(el.find("duration").text)
                elif el.tag == "backup":
                    target = pos_old - Fraction(el.find("duration").text)
                    pos_old = target
                    delta = pos_new - target
                    if delta > 0:
                        el.find("duration").text = str(int(delta))
                    else:
                        idx = list(meas).index(el)
                        meas.remove(el)
                        if delta < 0:
                            fwd = ET.Element("forward")
                            ET.SubElement(fwd, "duration").text = str(int(-delta))
                            meas.insert(idx, fwd)
                    pos_new = target
            if mi == 0 and nominal is not None and reach / divisions < nominal:
                meas.set("implicit", "yes")
    ET.indent(tree)
    tree.write(path, encoding="UTF-8", xml_declaration=True)


def strip_annotations(path: Path) -> None:
    """Remove chord-symbol and lyric elements (the DCML scores carry harmony labels there)."""
    tree = ET.parse(path)
    removed = 0
    for parent in tree.getroot().iter():
        for child in list(parent):
            if child.tag in ("harmony", "lyric", "figured-bass"):
                parent.remove(child)
                removed += 1
    if removed:
        ET.indent(tree)
        tree.write(path, encoding="UTF-8", xml_declaration=True)


def prepare(piece: dict, cache: Path, mscore: str | None = None, mirror: Path | None = None) -> Path:
    """Return the path of the piece's full-score MusicXML, building it if needed."""
    dest = cache / f"{piece['id']}.musicxml"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    src = download(piece, cache, mirror)
    tmp = dest.with_suffix(".tmp.musicxml")
    if src.suffix == ".krn":
        kern_to_musicxml(src, tmp)
        normalize(tmp)
    elif src.suffix == ".mscx":
        exe = find_mscore(mscore)
        if not exe:
            raise RuntimeError("MuseScore not found: pass --mscore PATH or set MSCORE (needed for .mscx scores)")
        mscx_to_musicxml(src, tmp, exe)
    else:
        raise ValueError(f"unsupported score format: {src.suffix}")
    strip_annotations(tmp)
    tmp.replace(dest)
    return dest

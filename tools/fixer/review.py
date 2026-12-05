"""Make a review page for the human check of the built phrases.

    python -m tools.fixer.review                 # writes data/review/index.html
    python -m tools.fixer.review --sets dev

For each phrase the page shows the score excerpt, an alignment picture (score
notes on top, performance notes below, a line for every match), the flagged
notes, and buttons to hear the performance and the score. Accept or reject each
phrase, download checks.json, then record the decisions with

    python -m tools.fixer.apply_checks checks.json --by "Your Name"

The page works offline. It shows inputs and ground truth only, never model
output, so reviewing held-out phrases here does not break the held-out rule.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

from tools.align.midi import read_performance
from tools.align.musicxml import read_score

ROOT = Path(__file__).resolve().parents[2]
W, LANE, GAP = 1000, 130, 70

COLORS = dict(ok="var(--ok)", low="var(--low)", differ="var(--differ)", bad="var(--bad)")


def pitch_name(midi: int) -> str:
    return "C C# D D# E F F# G G# A A# B".split()[midi % 12] + str(midi // 12 - 1)


def render_score(xml: Path, svg: Path) -> bool:
    try:
        import verovio
    except ImportError:
        return False
    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit()
    tk.setOptions(dict(pageWidth=2200, pageHeight=60000, adjustPageHeight=True, scale=38, header="none",
                       footer="none", breaks="auto", pageMarginTop=30, pageMarginBottom=30,
                       pageMarginLeft=40, pageMarginRight=40, svgViewBox=True))
    if not tk.loadFile(str(xml)):
        return False
    svg.write_text(tk.renderToSVG(1), encoding="utf-8")
    return True


def alignment_svg(score_notes: list, perf_notes: list, rows: list) -> str:
    """Two piano rolls joined by a line per matched note."""
    by_id = {n.id: n for n in score_notes}
    pitches = [n.pitch for n in score_notes] + [n.pitch for n in perf_notes]
    lo, hi = min(pitches) - 1, max(pitches) + 1
    q1 = max(n.onset + max(n.duration, 0.1) for n in score_notes)
    t0 = min(n.onset for n in perf_notes) - 0.05
    t1 = max(n.offset for n in perf_notes)
    sx = lambda q: q / q1 * W
    px = lambda t: (t - t0) / (t1 - t0) * W
    y = lambda pitch, top: top + 3 + (hi - pitch) / (hi - lo) * (LANE - 10)
    kind = {}
    for r in rows:
        if r["label"] == "match":
            state = "differ" if r.get("parangonar") == "different" else "low" if float(r["confidence"]) < 0.5 else "ok"
            kind[("s", r["score_id"])] = state
            kind[("p", int(r["perf_index"]))] = state
        elif r["label"] == "deletion":
            kind[("s", r["score_id"])] = "bad"
        else:
            kind[("p", int(r["perf_index"]))] = "bad"
    out = [f'<svg viewBox="0 0 {W} {2 * LANE + GAP}" role="img" aria-label="alignment">',
           f'<rect class="lane" x="0" y="0" width="{W}" height="{LANE}"/>',
           f'<rect class="lane" x="0" y="{LANE + GAP}" width="{W}" height="{LANE}"/>']
    for r in rows:
        if r["label"] != "match":
            continue
        s, p = by_id[r["score_id"]], perf_notes[int(r["perf_index"])]
        state = kind[("s", r["score_id"])]
        out.append(f'<line x1="{sx(s.onset):.1f}" y1="{y(s.pitch, 0) + 2:.1f}" x2="{px(p.onset):.1f}" '
                   f'y2="{y(p.pitch, LANE + GAP) + 2:.1f}" stroke="{COLORS[state]}" '
                   f'stroke-opacity="{0.9 if state != "ok" else 0.28}" stroke-width="{1.4 if state != "ok" else 0.7}"/>')
    for n in score_notes:
        state = kind.get(("s", n.id), "ok")
        out.append(f'<rect x="{sx(n.onset):.1f}" y="{y(n.pitch, 0):.1f}" width="{max(3, sx(max(n.duration, 0.1)) - 1):.1f}" '
                   f'height="4" fill="{COLORS[state]}"/>')
    for i, n in enumerate(perf_notes):
        state = kind.get(("p", i), "bad")
        out.append(f'<rect x="{px(n.onset):.1f}" y="{y(n.pitch, LANE + GAP):.1f}" '
                   f'width="{max(3, px(n.offset) - px(n.onset) - 1):.1f}" height="4" fill="{COLORS[state]}"/>')
    out.append(f'<text x="4" y="12">score</text><text x="4" y="{LANE + GAP + 12}">performance</text></svg>')
    return "".join(out)


def hint(check: dict) -> tuple:
    """A plain-language first guess from the automatic numbers: (class, text)."""
    s = check.get("stats") or {}
    m, x = s.get("match_rate", 0), s.get("insertion_rate", 1)
    low = s.get("low_confidence", 0) / max(s.get("matched", 1), 1)
    pct = f"{m:.0%} of the score's notes were found in the recording, {x:.0%} extra notes"
    if check.get("auto_status") == "failed":
        return "bad", "Probably reject: the recording could not be lined up with the score at all."
    if m >= 0.95 and x <= 0.10 and low <= 0.10:
        return "good", f"Probably fine ({pct}). Play it once to confirm it is the same music."
    if m < 0.80 or x > 0.25:
        return "bad", f"Probably reject ({pct}). Accept only if it clearly sounds right."
    return "warn", f"Listen carefully ({pct}). Accept only if the music clearly matches the score."


def phrase_block(folder: Path, out_dir: Path, example: str | None = None) -> str | None:
    check_path = folder / "check.json"
    if not check_path.exists():
        return None
    check = json.loads(check_path.read_text(encoding="utf-8"))
    pid = check.get("phrase", folder.name)
    title = html.escape(f"{check.get('composer', '')}: {check.get('work', '')}"
                        + (f", {check['movement']}" if check.get("movement") else ""))
    kind, text = hint(check)
    open_tag = (f'<section class="phrase example">' if example
                else f'<section class="phrase" id="{pid}" data-id="{pid}">')
    head = (open_tag + (f'<div class="explain">{example}</div>' if example else "")
            + f'<h2>{html.escape(pid)} '
            f'<span class="tag {check.get("auto_status")}">{check.get("auto_status")}</span>'
            f'<span class="tag human">{html.escape(check.get("status", "unchecked"))}</span></h2>'
            f'<p class="what">{title}, bars {html.escape(str(check.get("bars", "")))}</p>'
            f'<p class="hint {kind}">{html.escape(text)}</p>')
    if check.get("auto_status") == "failed" or not (folder / "alignment.csv").exists():
        return head + f'<p>Alignment failed: {html.escape(check.get("reason", ""))}</p></section>'
    rows = list(csv.DictReader(open(folder / "alignment.csv", encoding="utf-8")))
    score_notes = read_score(str(folder / "score.musicxml")).notes
    perf_notes, _ = read_performance(str(folder / "performance.mid"))
    s = check["stats"]
    rec = check.get("recording", {})
    link = (f'<a href="{html.escape(rec["url"])}">{html.escape(rec.get("title") or rec["url"])}</a>'
            if rec.get("url") else html.escape(rec.get("title", "")))
    window = check.get("recording_window_s", [0, 0])
    facts = (f'<p class="facts">{s["matched"]} of {s["score_notes"]} score notes matched · {s["insertions"]} extra '
             f'performance notes · {s["low_confidence"]} low-confidence · matchers agree on '
             f'{s.get("parangonar_agreement", "n/a")} · recording {link}, {window[0]:.1f}–{window[1]:.1f} s</p>')
    flags = []
    for r in rows:
        name = pitch_name(int(r["score_pitch"]))
        where = f'{name} in bar {r["bar"]}, {r["score_onset_q"]} quarter notes into the phrase'
        if r["label"] == "deletion":
            flags.append(f"<li>Score note with no performance note: {where}</li>")
        elif r["label"] == "insertion":
            flags.append(f'<li>Extra performance note: {name} at {r["perf_onset_s"]} s</li>')
        elif r.get("parangonar") == "different":
            flags.append(f"<li>The two matchers pair this note differently: {where}</li>")
        elif float(r["confidence"]) < 0.5:
            flags.append(f'<li>Low confidence ({r["confidence"]}): {where}</li>')
    svg_name = f"{pid}.svg"
    score_img = (f'<img class="score" loading="lazy" src="{svg_name}" alt="score excerpt">'
                 if render_score(folder / "score.musicxml", out_dir / svg_name)
                 else '<p class="what">Score image unavailable: pip install verovio</p>')
    spq = s.get("seconds_per_quarter", 0.5)
    play = dict(perf=[[round(n.onset, 3), round(n.offset, 3), n.pitch, n.velocity] for n in perf_notes],
                score=[[round(n.onset * spq, 3), round((n.onset + max(n.duration, 0.25)) * spq, 3), n.pitch, 70]
                       for n in score_notes])
    return (head + facts + score_img + alignment_svg(score_notes, perf_notes, rows)
            + f'<details><summary>{len(flags)} flagged notes</summary><ul>{"".join(flags)}</ul></details>'
            + f'<div class="controls"><button data-play="perf">Play performance</button>'
              f'<button data-play="score">Play score</button><button data-play="stop">Stop</button>'
              + ("" if example else
                 f'<label><input type="radio" name="d-{pid}" value="accepted"> Accept</label>'
                 f'<label><input type="radio" name="d-{pid}" value="rejected"> Reject</label>'
                 f'<input type="text" class="note" placeholder="Note (optional)" aria-label="Note for {pid}">')
              + '</div>'
            + f'<script type="application/json" class="notes">{json.dumps(play)}</script></section>')


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Phrase review</title><style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1c1b19;--dim:#66625c;--line:#d9d6cf;--ok:#51606e;--low:#b86e00;--differ:#a3248f;--bad:#c62828;--lane:#f0eee9}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--card:#1f1f1c;--ink:#ecebe7;--dim:#a19d95;--line:#3a3935;--ok:#9fb0c0;--low:#f0a640;--differ:#e879d6;--bad:#ff6b6b;--lane:#262623}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
header h1{font-size:17px;margin:0 auto 0 0}main{max-width:1100px;margin:0 auto;padding:16px}
.phrase{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:0 0 18px}
h2{font-size:16px;margin:0;display:flex;gap:8px;align-items:center;flex-wrap:wrap}h3{margin:26px 0 10px}
.what,.facts{margin:2px 0 8px;color:var(--dim)}.facts a{color:inherit}
.tag{font-size:12px;font-weight:500;border:1px solid var(--line);border-radius:10px;padding:0 8px;color:var(--dim)}
.tag.needs_check,.tag.failed{color:var(--bad);border-color:var(--bad)}
.score{display:block;width:100%;background:#fff;border-radius:4px;margin:6px 0}
svg{display:block;width:100%;height:auto;margin:6px 0}svg .lane{fill:var(--lane)}svg text{font-size:11px;fill:var(--dim)}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:8px}
button{font:inherit;padding:4px 12px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--dim)}.note{flex:1;min-width:160px;font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
.key span{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px}
.hint{margin:4px 0 8px;padding:6px 10px;border-radius:6px;font-weight:500}
.hint.good{background:color-mix(in srgb,#2e7d32 14%,transparent);color:#2e7d32}
.hint.warn{background:color-mix(in srgb,var(--low) 16%,transparent);color:var(--low)}
.hint.bad{background:color-mix(in srgb,var(--bad) 14%,transparent);color:var(--bad)}
@media (prefers-color-scheme:dark){.hint.good{color:#7bd17f}}
.guide{background:var(--card);border:2px solid var(--ok);border-radius:8px;padding:14px 18px;margin:0 0 18px}
.guide h2{font-size:18px;margin:0 0 6px}.guide ol{margin:6px 0;padding-left:22px}.guide li{margin:3px 0}
.example{border:2px dashed var(--dim);opacity:.97}
.explain{font-size:15px;padding:8px 12px;margin:-4px 0 10px;border-radius:6px;background:var(--lane)}
.explain b{font-size:16px}
</style></head><body><header><h1>Phrase review</h1><span id="count"></span>
<button id="save">Download checks.json</button></header><main>
__GUIDE__
<p class="what key">Each phrase: the score excerpt, then score notes (top) joined to performance notes (bottom).
<span style="background:var(--ok)"></span>matched<span style="background:var(--low)"></span>low confidence
<span style="background:var(--differ)"></span>matchers disagree<span style="background:var(--bad)"></span>unmatched.
Decisions are kept in this browser until you download them.</p>
__BODY__
</main><script>
const KEY='phrase-review-v1';let saved={};try{saved=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
let ctx=null,live=[];
function stop(){live.forEach(o=>{try{o.stop()}catch(e){}});live=[]}
function play(notes){stop();ctx=ctx||new AudioContext();const t0=ctx.currentTime+0.1,first=Math.min(...notes.map(n=>n[0]));
 for(const [on,off,p,v] of notes){const o=ctx.createOscillator(),g=ctx.createGain(),a=t0+on-first,d=Math.max(0.12,off-on);
  o.type='triangle';o.frequency.value=440*Math.pow(2,(p-69)/12);g.gain.setValueAtTime(0,a);
  g.gain.linearRampToValueAtTime(0.02+0.10*v/127,a+0.01);g.gain.exponentialRampToValueAtTime(0.0008,a+d+0.25);
  o.connect(g).connect(ctx.destination);o.start(a);o.stop(a+d+0.3);live.push(o)}}
function store(){try{localStorage.setItem(KEY,JSON.stringify(saved))}catch(e){}
 const all=document.querySelectorAll('.phrase[data-id]').length,done=Object.values(saved).filter(d=>d.status).length;
 document.getElementById('count').textContent=done+' of '+all+' decided'}
document.querySelectorAll('.phrase').forEach(sec=>{const id=sec.dataset.id,data=sec.querySelector('.notes');
 const notes=data?JSON.parse(data.textContent):null;
 sec.querySelectorAll('button[data-play]').forEach(b=>b.onclick=()=>b.dataset.play==='stop'?stop():play(notes[b.dataset.play]));
 if(!id)return;const note=sec.querySelector('.note');if(saved[id]){const r=sec.querySelector('input[value="'+saved[id].status+'"]');if(r)r.checked=true;if(note)note.value=saved[id].note||''}
 sec.querySelectorAll('input[type=radio]').forEach(r=>r.onchange=()=>{saved[id]={...(saved[id]||{}),status:r.value};store()});
 if(note)note.oninput=()=>{saved[id]={...(saved[id]||{}),note:note.value};store()}});
document.getElementById('save').onclick=()=>{const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(saved,null,1)],{type:'application/json'}));a.download='checks.json';a.click()};
store();
</script></body></html>"""


GUIDE = """<div class="guide"><h2>What to do here (about 20 seconds per phrase)</h2>
<p>Every phrase below was made by a computer: it found a recording on YouTube, turned the sound into notes,
and cut out the bars that should match the printed score. Sometimes it picks the wrong recording or the
wrong bars. Your job is only to catch those mistakes. You do not need to read music well.</p>
<ol>
<li><b>Read the coloured line</b> under the title. <span class="hint good">Green</span> means the computer is
fairly sure, <span class="hint warn">orange</span> means listen carefully, <span class="hint bad">red</span> means it is
probably wrong.</li>
<li><b>Press "Play performance"</b> (the notes taken from the recording), then <b>"Play score"</b> (the printed
notes, played evenly). They will not sound identical: a pianist speeds up and slows down. Ask only:
<i>is it the same tune, the same notes, in the same order?</i></li>
<li><b>Look at the picture</b>: the top strip is the score, the bottom strip is the recording, and each grey line
joins a note to its partner. Mostly grey, evenly slanted lines = good. Lots of red marks or crossing lines = bad.</li>
<li>Click <b>Accept</b> if it is clearly the same music. Click <b>Reject</b> if it is a different piece, the
wrong passage, or a mess. <b>When unsure, reject</b>: a missing phrase costs little, a wrong one spoils the test.</li>
<li>When finished, press <b>Download checks.json</b> at the top and tell Claude where the file is.
Your clicks are remembered in this browser if you stop halfway.</li>
</ol>
<p>The two examples below are practice phrases from the training data (not part of the check). They have no
buttons to click.</p></div>"""


def flag_count(folder: Path) -> int:
    """Notes drawn red, orange or purple on the page (unmatched, low confidence, matchers disagree)."""
    f = folder / "alignment.csv"
    if not f.exists():
        return 10 ** 6
    return sum(1 for r in csv.DictReader(open(f, encoding="utf-8"))
               if r["label"] != "match" or r.get("parangonar") == "different" or float(r["confidence"]) < 0.5)


GROUPS = [(0, 0, "No coloured marks at all: quickest to check"),
          (1, 5, "A few coloured marks (1 to 5)"),
          (6, 10 ** 7, "Many coloured marks (6 or more): most likely to be wrong")]


def pick_examples(train: Path) -> tuple:
    """A clear accept and a clear reject from the training phrases (never a test phrase)."""
    good = bad = None
    for folder in sorted(train.glob("*")):
        f = folder / "check.json"
        if not f.exists() or not (folder / "alignment.csv").exists():
            continue
        c = json.loads(f.read_text(encoding="utf-8"))
        s = c.get("stats") or {}
        n = s.get("score_notes", 0)
        if 25 <= n <= 70 and c.get("auto_status") == "ok" and s.get("match_rate", 0) >= 0.99                 and s.get("insertion_rate", 1) <= 0.03 and s.get("low_confidence", 9) == 0 and good is None:
            good = folder
        if 25 <= n <= 100 and 0.25 <= s.get("match_rate", 1) <= 0.6 and s.get("insertion_rate", 0) >= 0.4 and bad is None:
            bad = folder
        if good and bad:
            break
    return good, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--sets", nargs="*", default=["dev", "heldout", "reserve"])
    ap.add_argument("--examples-from", default=str(ROOT / "data" / "train"),
                    help="training phrases to take the two worked examples from (never test phrases)")
    args = ap.parse_args()
    data = Path(args.data)
    out_dir = data / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    body, n = [], 0
    good, bad = pick_examples(Path(args.examples_from))
    guide = GUIDE
    if good:
        guide += phrase_block(good, out_dir, example=(
            "<b>Example: clearly ACCEPT.</b> The line is green; nearly every score note found its partner in the "
            "recording; the picture is a neat fan of grey lines; and the two play buttons give the same tune."))
    if bad:
        guide += phrase_block(bad, out_dir, example=(
            "<b>Example: clearly REJECT.</b> The line is red; only about half of the score notes were found and there "
            "are many extra notes (red marks); the lines cross all over; and \"Play performance\" sounds like "
            "different music from \"Play score\". This is the wrong passage or the wrong recording."))
    guide += "<h3>Now the phrases to check</h3>"
    for name in args.sets:
        folders = sorted(p for p in (data / name).glob("*") if p.is_dir()) if (data / name).exists() else []
        if not folders:
            continue
        body.append(f"<h3>{html.escape(name)}: {len(folders)} phrases, fewest coloured marks first</h3>")
        counted = sorted((flag_count(f), f.name, f) for f in folders)
        for lo, hi, label in GROUPS:
            group = [f for c, _, f in counted if lo <= c <= hi]
            if not group:
                continue
            body.append(f"<h3>{label}: {len(group)} phrases</h3>")
            for folder in group:
                block = phrase_block(folder, out_dir)
                if block:
                    body.append(block)
                    n += 1
    (out_dir / "index.html").write_text(PAGE.replace("__GUIDE__", guide).replace("__BODY__","\n".join(body)), encoding="utf-8")
    print(f"{n} phrases: open {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()

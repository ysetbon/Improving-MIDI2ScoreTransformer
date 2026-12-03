"""Numbers for the phrase check: one line per phrase, worst signs first.

    python -m tools.fixer.audit data/dev data/reserve

Columns: match rate, extra performance notes (of which octave/unison doubles of a
matched note, and how many fall before/after the matched notes), agreement with
parangonar, low-confidence matches, backward time steps, local tempo spread
(95th/5th percentile; above ~2.5 means the time map bends hard), seconds per
quarter, match rate of the first and last bar, and bars under 75% matched.
The page from tools.fixer.review shows the same phrases visually.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.align.musicxml import read_score  # noqa: E402
from tools.align.midi import read_performance  # noqa: E402


def audit(folder):
    c = json.loads((folder/"check.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(folder/"alignment.csv", encoding="utf-8")))
    sc = read_score(str(folder/"score.musicxml"))
    perf, pedal = read_performance(str(folder/"performance.mid"))
    s = c["stats"]
    nbars = len(sc.measures)
    # per-bar match rate
    per = {}
    for r in rows:
        if r["label"] in ("match","deletion"):
            b = int(r["bar"]); per.setdefault(b,[0,0]); per[b][1]+=1
            if r["label"]=="match": per[b][0]+=1
    bar_rate = {b: m/t for b,(m,t) in per.items()}
    # onset groups: score onset -> median perf onset
    groups = {}
    for r in rows:
        if r["label"]=="match" and r["grace"]!="1":
            groups.setdefault(float(r["score_onset_q"]), []).append(float(r["perf_onset_s"]))
    qs = sorted(groups); ts=[st.median(groups[q]) for q in qs]
    back = sum(1 for a,b in zip(ts,ts[1:]) if b < a-0.08)
    # local tempo (sec per quarter) between consecutive groups at least 0.5q apart
    rates=[]
    for i in range(len(qs)-1):
        j=i+1
        while j<len(qs) and qs[j]-qs[i]<1.0: j+=1
        if j<len(qs) and ts[j]>ts[i]: rates.append((ts[j]-ts[i])/(qs[j]-qs[i]))
    rates.sort()
    spread = (rates[int(0.95*(len(rates)-1))]/rates[int(0.05*(len(rates)-1))]) if len(rates)>4 else 0
    # edges: unmatched perf notes before first / after last matched note
    matched_t=[float(r["perf_onset_s"]) for r in rows if r["label"]=="match"]
    ins=[r for r in rows if r["label"]=="insertion"]
    ins_t=[float(r["perf_onset_s"]) for r in ins]
    before=sum(1 for t in ins_t if t < min(matched_t)-0.05)
    after=sum(1 for t in ins_t if t > max(matched_t)+0.05)
    # insertions that are octave/unison doubles of a matched note within 60 ms (transcription artefacts)
    mt=[(float(r["perf_onset_s"]),int(r["score_pitch"])) for r in rows if r["label"]=="match"]
    dbl=sum(1 for r in ins if any(abs(float(r["perf_onset_s"])-t)<0.06 and (int(r["score_pitch"])-p)%12==0 for t,p in mt))
    # expected duration from tempo vs actual span
    total_q = sc.measures[-1].end - sc.measures[0].start
    span = max(n.offset for n in perf) - min(n.onset for n in perf)
    weak_bars=[b for b,r in sorted(bar_rate.items()) if r<0.75 and per[b][1]>=3]
    return dict(id=c["phrase"], set=c.get("set"), auto=c["auto_status"], bars=c["bars"], n=s["score_notes"],
                match=s["match_rate"], ins=s["insertions"], ins_rate=s["insertion_rate"], agree=s.get("parangonar_agreement"),
                low=s["low_confidence"], spq=s["seconds_per_quarter"], back=back, spread=round(spread,2),
                first=round(bar_rate.get(1,0),2), last=round(bar_rate.get(max(bar_rate),0),2), weak=weak_bars,
                before=before, after=after, dbl=dbl, span=round(span,1), qn=round(total_q,1),
                rec=c["recording"].get("title","")[:60], url=c["recording"].get("url",""), timesig=sc.measures[min(1,nbars-1)].time,
                nperf=len(perf))

def main():
    folders = [f for arg in sys.argv[1:] for f in sorted(Path(arg).glob("*")) if (f / "check.json").exists()]
    if not folders:
        sys.exit("usage: python -m tools.fixer.audit data/dev [data/reserve ...]")
    failed = [f for f in folders if not (f / "alignment.csv").exists()]
    for f in failed:
        print(f"{f.name:26s} FAILED: {json.loads((f / 'check.json').read_text(encoding='utf-8')).get('reason', '')}")
    out = [audit(f) for f in folders if f not in failed]
    out.sort(key=lambda a: (a["match"] - 0.01 * a["ins"] - 0.02 * len(a["weak"])))
    for a in out:
        print(f"{a['id']:26s} {a['auto'][:5]:5s} m={a['match']:.2f} ins={a['ins']:2d}({a['dbl']:2d}dbl,{a['before']}b/{a['after']}a) "
              f"agr={a['agree']} low={a['low']:2d} back={a['back']} spr={a['spread']:5.2f} spq={a['spq']:.2f} "
              f"first={a['first']} last={a['last']} weak={a['weak']}")


if __name__ == "__main__":
    main()

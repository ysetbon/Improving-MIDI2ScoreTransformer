"""Stand-in phrase folders cut from ASAP, for testing the evaluation tools. Never test data.

    python -m tools.tests.asap_phrases ASAP_DIR OUT_DIR

Writes OUT_DIR/dev/<piece>_p<n>/ in the layout of data/dev/ (performance.mid,
score.musicxml, alignment.csv, check.json), up to three 8-bar phrases from the start of
each piece, cut with the same pipeline as the real phrases. Phrases the pipeline itself
calls ok are marked accepted so that the evaluation tools read them, but nobody has checked
them: use them to see that a tool runs, and at most as a rough preview, never as a result.

The pieces are the ones of the paper's ASAP test split that ASAP's repository holds
(Beyer & Dai's TEST_PIECE_IDS through ACPAS's metadata). Beyer's checkpoint never trained on
them, and DuET's authors say they kept the same works out of DuET's training. ASAP_DIR is a
clone of https://github.com/fosfrancesco/asap-dataset; the first performance of each piece
(by file name) is used.
"""
import json
import shutil
import sys
from pathlib import Path

from tools.align.midi import read_performance
from tools.align.musicxml import read_score
from tools.align.phrase import build_phrase, validate_range

PIECES = {
    "asap_bach_fugue846": "Bach/Fugue/bwv_846",
    "asap_beethoven_op14n2_1": "Beethoven/Piano_Sonatas/10-1",
    "asap_chopin_ballade1": "Chopin/Ballades/1",
    "asap_debussy_reflets": "Debussy/Images_Book_1/1_Reflets_dans_lEau",
    "asap_haydn_sonata31_1": "Haydn/Keyboard_Sonatas/31-1",
    "asap_liszt_gondoliera": "Liszt/Annees_de_pelerinage_2/1_Gondoliera",
    "asap_mozart_k332_1": "Mozart/Piano_Sonatas/12-1",
    "asap_rachmaninoff_op23n4": "Rachmaninoff/Preludes_op_23/4",
    "asap_schubert_d899n1": "Schubert/Impromptu_op.90_D.899/1",
    "asap_schumann_arabeske": "Schumann/Arabeske",
    "asap_scriabin_op8n11": "Scriabin/Etudes_op_8/11",
}


def main(asap: Path, out: Path) -> None:
    for pid, rel in PIECES.items():
        folder = asap / rel
        perfs = sorted(p for p in folder.glob("*.mid") if p.name != "midi_score.mid")
        if not perfs or not (folder / "xml_score.musicxml").exists():
            print(f"{pid}: not in {asap} (sparse clone?)")
            continue
        full = read_score(str(folder / "xml_score.musicxml"))
        perf = read_performance(str(perfs[0]))
        pickup = 1 if full.measures[0].implicit or full.measures[0].number == "0" else 0
        first_repeat = next((m.index for m in full.measures if m.repeat_end or m.endings), len(full.measures))
        k = 0
        for m0 in (pickup, pickup + 8, pickup + 16):
            m1 = m0 + 7
            if m1 + 1 >= first_repeat or validate_range(full, m0, m1):
                continue
            target = out / "dev" / f"{pid}_p{k + 1}"
            res = build_phrase(full, m0, m1, "", target, dict(piece=pid, source="ASAP stand-in", performance=perfs[0].name),
                               perf=perf)
            if not res.ok:
                print(f"{pid} measures {m0}-{m1}: not placed ({res.reason})")
                shutil.rmtree(target, ignore_errors=True)
                continue
            k += 1
            check = json.loads((target / "check.json").read_text(encoding="utf-8"))
            if check["auto_status"] == "ok":       # a phrase that aligned badly stays unchecked, so the tools skip it
                check.update(status="accepted", check_note="stand-in for tool tests; not checked by a person")
            (target / "check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
            s = res.stats
            print(f"{target.name}: measures {m0}-{m1}, match {s['match_rate']:.2f}, extra {s['insertions']}, "
                  f"automatic verdict {check['auto_status']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

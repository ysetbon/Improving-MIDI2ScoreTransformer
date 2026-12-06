"""Check the Phrase Aligner's local server: it serves the page, saves and reopens a session,
and refuses names and requests it should not accept.

    python -m tools.tests.aligner_app_check

Uses a temporary folder and a free port; touches nothing under data/.
"""
import base64
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

from tools.app.server import Duet, serve

MIDI = b"MThd" + bytes([0, 0, 0, 6, 0, 0, 0, 1, 1, 0xE0]) + b"MTrk" + bytes([0, 0, 0, 4, 0, 0xFF, 0x2F, 0])


def call(base, path, body=None, headers=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(base + path, data=data, headers=headers or ({} if body is None else {"Content-Type": "application/json"}))
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "aligner"
        httpd = serve(folder, 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            status, page = call(base, "/")
            assert status == 200 and b"Phrase Aligner" in page, "the page is served"
            status, info = call(base, "/api/info")
            assert status == 200 and json.loads(info) == dict(app="phrase-aligner", model=False, save_dir=str(folder),
                                                              duet="off"), info

            b64 = base64.b64encode(MIDI).decode()
            session = dict(app="phrase-aligner", version=1, name="My phrase.mid", notes=[], orig=[], beats=[0, 0.5],
                           source=dict(name="My phrase.mid", b64=b64))
            status, out = call(base, "/api/save", dict(name="My_phrase", session=session, midi=b64))
            assert status == 200, out
            saved = folder / "My_phrase"
            assert (saved / "aligned.mid").read_bytes() == MIDI and (saved / "performance.mid").read_bytes() == MIDI
            assert json.loads((saved / "session.json").read_text(encoding="utf-8"))["name"] == "My phrase.mid"

            status, out = call(base, "/api/sessions")
            assert status == 200 and [s["name"] for s in json.loads(out)["sessions"]] == ["My_phrase"], out
            status, out = call(base, "/api/session?name=My_phrase")
            assert status == 200 and json.loads(out)["app"] == "phrase-aligner"

            # refused: names that leave the folder, things that are not sessions or MIDI, other sites
            for bad in ("../evil", "a/b", "..", "", ".hidden", "x" * 200):
                status, _ = call(base, "/api/save", dict(name=bad, session=session))
                assert status == 400, f"name {bad!r} must be refused, got {status}"
            assert not (Path(tmp) / "evil").exists()
            assert call(base, "/api/session?name=..%2F..%2Fetc")[0] == 400
            assert call(base, "/api/session?name=nothing")[0] == 404
            assert call(base, "/api/save", dict(name="x", session=dict(app="other")))[0] == 400
            assert call(base, "/api/save", dict(name="x", session=session, midi="bm90IG1pZGk="))[0] == 400
            assert call(base, "/api/save", b"{}", {"Content-Type": "text/plain"})[0] == 415
            assert call(base, "/api/save", dict(name="x", session=session),
                        {"Content-Type": "application/json", "Origin": "https://example.com"})[0] == 403
            assert call(base, "/", headers={"Host": "evil.example"})[0] == 403
            assert call(base, "/nothing")[0] == 404
            assert call(base, "/api/duet", dict(midi=b64))[0] == 503, "no DuET: refused, page keeps its own beats"
            assert sorted(p.name for p in folder.iterdir()) == ["My_phrase"], "nothing else was written"
        finally:
            httpd.shutdown()
            httpd.server_close()
        check_duet(Path(tmp), b64)
    print("aligner app: all checks passed")


# Stand-ins for tools/app/duet_bars.py: called as `python fake.py <script> <midi>`.
FAKE_OK = """import json, sys
assert open(sys.argv[2], 'rb').read(4) == b'MThd'
print('loading weights')
print(json.dumps(dict(meter='3/4', num=3, beat_quarters=1.0, beats=[0.0, 0.5, 1.0, 1.5], bar_one=1, first_onset=0.5)))
"""
FAKE_FAIL = "import sys\nsys.stderr.write('Traceback...\\nValueError: no notes\\n')\nsys.exit(1)\n"


def check_duet(tmp: Path, b64: str):
    """The /api/duet plumbing, with stand-ins for DuET: the reply passes through, a failure is reported,
    a non-MIDI body is refused, and the temporary MIDI file is cleaned up."""
    for name, code in (("ok", FAKE_OK), ("fail", FAKE_FAIL)):
        (tmp / f"fake_{name}.py").write_text(code)
        folder = tmp / f"aligner_{name}"
        httpd = serve(folder, 0, Duet([sys.executable, str(tmp / f"fake_{name}.py")]))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            assert json.loads(call(base, "/api/info")[1])["duet"] == "ready"
            status, out = call(base, "/api/duet", dict(midi=b64))
            if name == "ok":
                assert status == 200 and json.loads(out)["meter"] == "3/4" and json.loads(out)["bar_one"] == 1, out
            else:
                assert status == 502 and b"no notes" in out, out
            assert call(base, "/api/duet", dict(midi="bm90IG1pZGk="))[0] == 400
            assert call(base, "/api/duet", dict(midi=b64), {"Content-Type": "application/json",
                                                             "Origin": "https://example.com"})[0] == 403
            assert list(folder.iterdir()) == [], "the temporary MIDI file is removed"
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    main()

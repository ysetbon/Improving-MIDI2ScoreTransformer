"""The Phrase Aligner: a local web page for lining a MIDI performance up with its bar lines.

    python aligner.py                 # opens http://127.0.0.1:8765 in the browser

The page (tools/app/index.html) does all the editing in the browser. This server only
serves it and keeps what you save, one folder per phrase under data/aligner/ (never
committed):

    data/aligner/<name>/session.json     everything needed to carry on later
    data/aligner/<name>/aligned.mid      notes on the grid, your tempo kept, one track per hand
    data/aligner/<name>/performance.mid  the MIDI file you opened, untouched

The model is not connected yet (GET /api/info says "model": false). When it is, it will
read performance.mid plus the bar lines and hands from session.json.

Bar lines from DuET (optional). If a Python with DuET installed is found, the page gets a
"Bar lines from DuET" button and uses DuET for the bar lines of every MIDI file it opens
(POST /api/duet runs tools/app/duet_bars.py on it). Found automatically: ~/.venvs/duet,
or on Windows ~/.venvs/duet inside the default WSL distribution. Otherwise pass
--duet "COMMAND" (the Python to run, with any prefix, e.g. "wsl -d Ubuntu-24.04 --
/root/.venvs/duet/bin/python"), or --duet off. Without DuET the page finds beats itself,
as before. DuET's weights are CC BY-NC 4.0 (non-commercial use only).

Standard library only, so any Python 3.9+ runs it. It listens on this computer only.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PureWindowsPath
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
PAGE = Path(__file__).resolve().parent / "index.html"
DUET_SCRIPT = Path(__file__).resolve().parent / "duet_bars.py"
DUET_TIMEOUT = 600
MAX_BODY = 32 * 1024 * 1024
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
WSL_DUET = ["wsl", "-e", "sh", "-c", 'exec "$HOME/.venvs/duet/bin/python" "$@"', "sh"]


class BadRequest(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def safe_name(name) -> str:
    """A folder name made only of letters, digits, dot, dash and underscore, or a BadRequest."""
    if not isinstance(name, str) or not NAME.match(name) or ".." in name:
        raise BadRequest("The name may only use letters, digits, dots, dashes and underscores.")
    return name


def decode_midi(text, what: str) -> bytes:
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise BadRequest(f"The {what} is not valid base64.")
    if data[:4] != b"MThd":
        raise BadRequest(f"The {what} is not a MIDI file.")
    return data


def save(folder: Path, body: dict) -> Path:
    name = safe_name(body.get("name"))
    session = body.get("session")
    if not isinstance(session, dict) or session.get("app") != "phrase-aligner":
        raise BadRequest("That is not a Phrase Aligner session.")
    midi = decode_midi(body["midi"], "aligned MIDI") if body.get("midi") else None
    source = (session.get("source") or {}).get("b64")
    performance = decode_midi(source, "performance MIDI") if source else None
    dest = folder / name
    dest.mkdir(parents=True, exist_ok=True)
    session["saved_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    (dest / "session.json").write_text(json.dumps(session), encoding="utf-8")
    if midi:
        (dest / "aligned.mid").write_bytes(midi)
    if performance:
        (dest / "performance.mid").write_bytes(performance)
    return dest


def find_duet() -> list | None:
    """The command that runs a Python with DuET installed, or None. See the module docstring."""
    env = os.environ.get("PHRASE_ALIGNER_DUET")
    if env:
        return None if env.lower() == "off" else shlex.split(env, posix=os.name != "nt")
    for py in (Path.home() / ".venvs" / "duet" / "bin" / "python",
               Path.home() / ".venvs" / "duet" / "Scripts" / "python.exe"):
        if py.exists():
            return [str(py)]
    if os.name == "nt" and shutil.which("wsl"):
        try:
            probe = subprocess.run(["wsl", "-e", "sh", "-c", 'test -x "$HOME/.venvs/duet/bin/python"'],
                                   capture_output=True, timeout=60)
            if probe.returncode == 0:
                return list(WSL_DUET)
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def to_wsl(path: Path) -> str:
    """C:\\Users\\x -> /mnt/c/Users/x, for a command run inside WSL."""
    p = PureWindowsPath(path)
    return "/mnt/" + p.drive.rstrip(":").lower() + "/" + "/".join(p.parts[1:])


class Duet:
    """Runs tools/app/duet_bars.py, one phrase at a time. state: checking, ready or off."""

    def __init__(self, command=None, find: bool = False):
        self.command, self.lock = command, threading.Lock()
        self.state = "checking" if find else ("ready" if command else "off")
        if find:
            threading.Thread(target=self._find, daemon=True).start()

    def _find(self):
        self.command = find_duet()
        self.state = "ready" if self.command else "off"
        print("DuET found: the page will use it for bar lines." if self.command else
              "DuET not found: the page finds beats itself (see --duet).", flush=True)

    def run(self, midi: bytes, folder: Path) -> dict:
        if self.state != "ready":
            raise BadRequest("DuET is not set up on this computer (see tools/README.md)." if self.state == "off"
                             else "Still looking for DuET; try again in a moment.", 503)
        wsl = Path(self.command[0]).name.lower() in ("wsl", "wsl.exe")
        with self.lock:
            work = folder / "_duet"
            work.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                path = Path(tmp) / "performance.mid"
                path.write_bytes(midi)
                args = [to_wsl(DUET_SCRIPT), to_wsl(path)] if wsl else [str(DUET_SCRIPT), str(path)]
                try:
                    done = subprocess.run(self.command + args, capture_output=True, timeout=DUET_TIMEOUT)
                except subprocess.TimeoutExpired:
                    raise BadRequest(f"DuET took longer than {DUET_TIMEOUT // 60} minutes and was stopped.", 504)
                except OSError as e:
                    raise BadRequest(f"Could not start DuET: {e}", 502)
            try:
                work.rmdir()
            except OSError:
                pass
        out =done.stdout.decode("utf-8", "replace").strip().splitlines()
        if done.returncode != 0 or not out:
            err = [ln for ln in done.stderr.decode("utf-8", "replace").strip().splitlines() if ln.strip()]
            raise BadRequest("DuET failed: " + (err[-1] if err else f"exit code {done.returncode}"), 502)
        try:
            result = json.loads(out[-1])
        except ValueError:
            raise BadRequest("DuET's reply could not be read.", 502)
        if not isinstance(result, dict) or len(result.get("beats") or []) < 2:
            raise BadRequest("DuET found too few beats in this phrase.", 502)
        return result


def sessions(folder: Path) -> list:
    found = [p for p in folder.glob("*/session.json") if NAME.match(p.parent.name)]
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [dict(name=p.parent.name,
                 saved_at=datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds"))
            for p in found]


def make_handler(folder: Path, duet: Duet):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PhraseAligner/1"

        def log_message(self, fmt, *args):          # one quiet line per save is enough; see do_POST
            pass

        def own_host(self) -> bool:
            """Only answer requests addressed to this computer by name: stops another site
            from reaching the server through a made-up host name."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost")

        def reply(self, status: int, payload, content_type: str = "application/json") -> None:
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            try:
                if not self.own_host():
                    raise BadRequest("Open the page at http://127.0.0.1 on this computer.", 403)
                url = urlparse(self.path)
                if url.path in ("/", "/index.html"):
                    return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/api/info":
                    try:
                        shown = folder.relative_to(ROOT).as_posix()
                    except ValueError:
                        shown = str(folder)
                    return self.reply(200, dict(app="phrase-aligner", model=False, save_dir=shown, duet=duet.state))
                if url.path == "/api/sessions":
                    return self.reply(200, dict(sessions=sessions(folder)))
                if url.path == "/api/session":
                    name = safe_name((parse_qs(url.query).get("name") or [""])[0])
                    path = folder / name / "session.json"
                    if not path.exists():
                        raise BadRequest(f"There is no saved session called {name}.", 404)
                    return self.reply(200, path.read_bytes())
                raise BadRequest("Not found.", 404)
            except BadRequest as e:
                self.reply(e.status, dict(error=str(e)))

        def do_POST(self):
            try:
                if not self.own_host():
                    raise BadRequest("Open the page at http://127.0.0.1 on this computer.", 403)
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).hostname not in ("127.0.0.1", "localhost"):
                    raise BadRequest("Saving is only allowed from the page itself.", 403)
                # A JSON content type cannot be sent by another site's form or simple request.
                if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                    raise BadRequest("Send JSON.", 415)
                route = urlparse(self.path).path
                if route not in ("/api/save", "/api/duet"):
                    raise BadRequest("Not found.", 404)
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    raise BadRequest("Bad Content-Length.")
                if length <= 0 or length > MAX_BODY:
                    raise BadRequest("The session is empty or too large to save.", 413)
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    raise BadRequest("The session is not valid JSON.")
                if not isinstance(body, dict):
                    raise BadRequest("The session is not valid JSON.")
                if route == "/api/duet":
                    result = duet.run(decode_midi(body.get("midi"), "performance MIDI"), folder)
                    print(f"DuET: {result.get('meter')}, {len(result['beats'])} beats", flush=True)
                    return self.reply(200, result)
                dest = save(folder, body)
                try:
                    shown = dest.relative_to(ROOT).as_posix()
                except ValueError:
                    shown = str(dest)
                print(f"saved {shown}", flush=True)
                self.reply(200, dict(folder=shown))
            except BadRequest as e:
                self.reply(e.status, dict(error=str(e)))

    return Handler


def serve(folder: Path, port: int, duet: Duet | None = None) -> ThreadingHTTPServer:
    """Start listening on this computer only. Port 0 picks a free port (used by the check).
    Without a Duet, the DuET button stays off."""
    folder.mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(folder, duet or Duet()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data", default=str(ROOT / "data" / "aligner"), help="where sessions are saved")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    ap.add_argument("--duet", default="auto",
                    help='bar lines from DuET: "auto" (look for it), "off", or the command that runs a Python with DuET')
    args = ap.parse_args()
    if args.duet == "auto":
        duet = Duet(find=True)
    elif args.duet == "off":
        duet = Duet()
    else:
        duet = Duet(shlex.split(args.duet, posix=os.name != "nt"))
    try:
        httpd = serve(Path(args.data), args.port, duet)
    except OSError as e:
        sys.exit(f"Could not listen on port {args.port} ({e}). Is the aligner already running? "
                 f"Try: python aligner.py --port {args.port + 1}")
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"Phrase Aligner is running at {url}\nSessions are saved in {args.data}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_open:
        threading.Timer(0.4, webbrowser.open, [url]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()

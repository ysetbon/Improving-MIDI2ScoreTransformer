"""One command to open the Phrase Aligner.

    python aligner.py

It opens a page in your browser where you load a MIDI performance, line it up with its
bar lines (beats, note starts, note lengths, hands), and save the result. Nothing to
install: it uses only Python's standard library. Saved phrases go to data/aligner/.

See tools/app/server.py for the options (--port, --data, --no-open).
"""
from tools.app.server import main

if __name__ == "__main__":
    main()

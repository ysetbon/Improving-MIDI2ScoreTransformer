# data/

Phrase pairs live here, but are never committed (see `.gitignore`).

```
dev/        25 phrases: Fable reads outputs and errors
heldout/    25 phrases: only the total score is ever reported
final/      ~20 phrases: run once, at the end
train/      fine-tuning phrases, never from a test piece
```

Each phrase is a folder holding `performance.mid`, `score.musicxml`, `alignment` (note matches) and `check.json` (who checked it and when).

`test_pieces.txt` lists every piece in dev, held-out and final, one per line. Check every new training piece against it before use.

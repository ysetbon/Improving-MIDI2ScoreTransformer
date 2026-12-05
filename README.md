# Improving MIDI2ScoreTransformer

The goal is to beat the Beyer & Dai (ISMIR 2024) MIDI2ScoreTransformer checkpoint at turning piano performance MIDI into a score, starting with short phrases (4 to 8 bars) from pieces it has never seen.

The work starts from Beyer's released checkpoint rather than training from zero. A Claude Fable 5.2 session runs the research with sub-agents, as the Yaniv contest did, and a local RTX 5050 Laptop GPU (8 GB) does the training.

## Success test

- On **25 held-out phrases**, our version has the lower error on most phrases **and** the lower average error.
- Scoring uses the paper's own metrics and evaluation code, so the numbers compare directly with theirs.
- Short phrases come first because they are fast to build, check and debug. Whole pieces and the full ASAP test split come after.

## Starting point

| Piece | What it is | Role |
| --- | --- | --- |
| Model | MIDI2ScoreTransformer, Beyer & Dai, ISMIR 2024 | The baseline to beat, and the weights we fine-tune |
| GPU | NVIDIA GeForce RTX 5050 Laptop, 8 GB | Fine-tuning with mixed precision, small batches and gradient accumulation. It needs a PyTorch build for CUDA 12.8 or newer (`cu128`). |
| Fable 5.2 (high effort) | A lead session plus sub-agents sharing [`BRIEF.md`](BRIEF.md) | Builds data, reads errors, writes rules, starts runs, keeps the log |
| Training | Gradient descent on the local GPU | The only thing that changes the transformer's weights |

In Yaniv the net was small enough to write every weight by hand. A transformer's millions of weights don't each mean anything readable, so that can't work here. Fable improves everything around the weights instead: the data, the decoding rules and the fine-tuning recipe.

## Phrase data pipeline

Each phrase is a pair: a real performance MIDI and its correct score in MusicXML, aligned note by note.

1. **Pick pieces outside ASAP**, and outside anything else the checkpoint trained on (check the paper's data list).
2. **Get the performance.** There are two tracks:
    - *Clean:* Disklavier MIDI from MAESTRO, for pieces ASAP doesn't cover. It is real playing with no transcription errors, so it makes the best first test set.
    - *Messy:* public-domain recordings transcribed to MIDI with Transkun. This is closer to real use, but it adds transcription errors.
3. **Get the score.** Convert the IMSLP PDF to MusicXML with Audiveris (OMR). Where a clean MuseScore or kern file exists, prefer it, because OMR makes mistakes.
4. **Align the notes** between performance and score with parangonar (partitura handles reading and writing). Each match gets a confidence.
5. **Cut into phrases** of 4 to 8 bars at bar lines or phrase endings, cutting score and performance at the same aligned points.
6. **Human check.** Only the low-confidence spots go to the fixing UI. A phrase enters the dataset only once it passes.

At 10 phrases a day, 50 phrases take about a week.

## Test set and baseline

Split the 50 phrases by **piece**, never by phrase, so no piece lands on both sides.

| Set | Phrases | Who sees what |
| --- | --- | --- |
| Dev | 25 | Fable sees every output and every error, and works from them |
| Held-out | 25 (27 built); since 2026-12-05 plus 56 from 39 more pieces, 83 pooled (`results/lead.md`) | Fable sees only the total score, never the outputs |
| Final check | about 20, built later | Run once at the end, like the Yaniv "held-out check, run once" |

- **Baseline:** first reproduce one number from the paper on the ASAP test split, to confirm the setup matches theirs. Then run the checkpoint on all 50 phrases and record each phrase's error.
- **Comparing:** compare version against version phrase by phrase. Report how many phrases each one wins, and the average error difference with its spread. With only 25 held-out phrases, small gains can be luck, so a fix has to win clearly.

## Improvement loop

```mermaid
flowchart LR
    A[Run the model<br/>on 25 dev phrases] --> B[Group the errors<br/>notes, voices, hands]
    B --> C[Write one fix<br/>rule or fine-tune]
    C --> D[Score held-out<br/>25 phrases, once]
    D --> E{Beats baseline?}
    E -- no --> F[Drop it<br/>log why it lost]
    F -- try another fix --> C
    E -- yes --> G[Keep it<br/>the new baseline]
    G -- next round --> A
```

What a fix can be:

- **Decoding rule:** a constraint applied at output time. Examples: bars must sum to the time signature, tuplets must be legal, voices don't cross. This is the transformer version of Yaniv's cut veto, and it costs no training.
- **Data fix:** cleaner alignments, or more phrases that show a weak spot, followed by another fine-tune.
- **Small fine-tune:** a short run from the current best weights with one recipe change (learning rate, which layers train, the loss).

The work splits across sub-agents: one reads dev errors, one writes rules, one runs training, and one guards against leakage. The lead merges their work and keeps the log.

## Fixing UI (human in the loop)

A simple local web page that opens straight at the spots the pipeline is unsure about:

- **Top:** the performance as a piano roll you can play.
- **Bottom:** the score rendered with Verovio, with the same bars highlighted.
- **Flags:** low-confidence matches, notes with no partner, a likely wrong hand, and bars where the OMR and the performance disagree.
- **One-click fixes:** re-link a note, swap the hand, mark a note as an ornament or an error, edit a duration, accept the phrase.
- **Output:** corrected MusicXML plus the alignment file, with who checked it and when.

## What to expect

Expect steady, modest gains, mostly in note durations, voices and hand splits, rather than a breakthrough. Decoding rules and cleaner data use little GPU time, so they are the likeliest wins on an 8 GB card.

## First steps

- [ ] Install PyTorch for CUDA 12.8 or newer on the RTX 5050 and load Beyer's checkpoint
- [ ] Reproduce one paper number on the ASAP test split
- [ ] List MAESTRO pieces not in ASAP and pick 10 to 15 with clean scores
- [ ] Build the phrase pipeline and the fixing UI, then check the first 10 phrases
- [ ] Finish 50 phrases, split them by piece, run the baseline
- [ ] Start the first Fable loop on the dev errors

Rough pace: about a week for setup and reproduction, about another week for the 50 phrases, then the loop runs for as long as fixes keep winning.

## Layout

```
BRIEF.md     shared rules for every Fable session and sub-agent
CLAUDE.md    points Claude Code sessions at BRIEF.md
data/        phrase pairs: dev/, heldout/, reserve/, final/ (contents not committed), plus manifest.json
tools/       pipeline, alignment, fixing UI, evaluation, the Phrase Aligner page (python aligner.py)
results/     one log per thread: every variant, command, seed, result
```

The phrase test set is defined in [`data/manifest.json`](data/manifest.json) and built with `python -m tools.build_phrases`; see [`tools/README.md`](tools/README.md).

## Licensing

Use public-domain pieces only. Recordings and MAESTRO data (CC BY-NC-SA 4.0) are for non-commercial research use and are not committed to this repo.

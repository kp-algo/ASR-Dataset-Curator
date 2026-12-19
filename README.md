# Multilingual ASR dataset curation pipeline

This pipeline turns unlabelled conversational audio into a supervised dataset for training multilingual speech
recognition. It handles several languages, regional accents, background noise and overlapping speakers. Each output
clip has one speaker, a transcript, a language label, metadata, and a flag if a person should check it.

The main problem is knowing which automatic transcripts to trust. Two independent speech recognition systems
transcribe every clip:

1. **They agree:** the transcript is accepted.
2. **They disagree:** a third system votes.
3. **Still unresolved:** a model that can listen to the clip judges it.
4. **Still uncertain:** the clip is marked `needs_review` for a human check.

**[docs/design.md](docs/design.md) answers the assignment's seven questions,** with the reasoning, trade-offs,
sample results and limitations.

## How it works

| Stage | What it does | Service |
|---|---|---|
| 1. Prep | Unzips, checks every file, splits two-speaker stereo, converts to 16 kHz mono | None |
| 2. Transcribe | Finds speakers and language, writes Transcript A | Sarvam Saaras v4 |
| 3. Segment | Cuts single-speaker clips of 1 to 20 seconds | Sarvam, only for long turns without word times |
| 4. Second opinion | Writes Transcript B and detects each clip's language | Gnani Prisma v3.0 |
| 5. Signals | Measures agreement, speaking rate, overlap, noise and repetition | None |
| 6. Decide | Accepts, rejects or flags each clip | Whisper large-v3 on Groq, Gemini |
| 7. Export | Writes the clips, manifests and report | None |

## Setup

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
sudo apt install ffmpeg
uv sync
cp .env.example .env      # then add the four API keys
```

| Key | Service |
|---|---|
| `SARVAM_API_KEY` | Sarvam |
| `GNANI_API_KEY` | Gnani |
| `GROQ_API_KEY` | Groq, for Whisper |
| `GEMINI_API_KEY` | Google Gemini |

Set the request limits in `config.yaml` to match your own accounts. `sarvam.max_minutes` caps how much audio is sent to
Sarvam. Set it to `null` to process every recording.

## Run

```bash
uv run python scripts/smoke.py clip.wav          # optional: test all four services on one clip under 30 s
uv run python scripts/run.py --zip sample.zip    # full pipeline
```

The zip must contain the audio files themselves. If it holds another zip, extract that one and use it.

| Command | Use |
|---|---|
| `uv run python scripts/run.py` | Run everything on `data/sample.zip` |
| `uv run python scripts/run.py --stage 6` | Run one stage, using the saved output of earlier ones |
| `uv run pytest` | Run the tests, which need no API keys |

**Reruns continue where the last one stopped.** Every API response is saved in `data/cache/`, so finished work is not
requested again. If a daily limit runs out, the run still completes and marks the affected clips `needs_review`. Run
the same command later to fill them in.

## Output

| Path in `dataset/` | Contents |
|---|---|
| `clips/<language>/<clip_id>.wav` | Accepted and flagged clips: 16 kHz, mono, 16-bit |
| `train.jsonl` | Accepted clips only, ready for training |
| `manifest.jsonl` | Every clip, including rejected ones, with all metadata and reasons |
| `review_queue.csv` | Flagged clips with every transcript, for a person to check |
| `report.md` | Totals by language, reasons, and agreement between systems |
| `run_config.json` | Exact settings, models, limits and API usage |

Columns that explain each decision:

| Column | Meaning |
|---|---|
| `status` | `accepted`, `needs_review` or `rejected` |
| `needs_review` | True if the clip needs a human check |
| `reject_reasons` | Why a clip was flagged or rejected |
| `transcript_source` | How the transcript was chosen: `agreement`, `vote` or `judge` |
| `judge_review_required` | True if the clip needed a model to listen to it |
| `judge_result` | The judge's model name, verdict, transcript, language, confidence and issues. Empty if not checked |

## Results on the sample

| Status | Clips | Minutes |
|---|---|---|
| Accepted | 762 | 67.2 |
| Needs human check | 224 | 31.3 |
| Rejected | 601 | 16.8 |

This covers 75 of the 87 recordings in the sample. A lighter judge model, Gemini 3.5 Flash-Lite, checked 322 of the
358 disputed clips because the main model reached its request limit. It was more lenient, approving 313 of them. It
also never reported a second speaker, so the 145 approved clips with detected overlap stay flagged for a human check.
Each judged clip records which model was used. See [the design document](docs/design.md#results-on-the-sample) for details.

## Settings

Every threshold, model name and limit is in `config.yaml`. The main ones:

| Setting | Default | Effect |
|---|---|---|
| `decide.cer_accept` | 0.10 | Highest character error rate between the two transcripts that counts as agreement |
| `decide.judge_conf` | 0.8 | Lowest judge confidence that can accept a clip |
| `segment.min_clip_s`, `segment.max_clip_s` | 1, 20 | Clip length in seconds |
| `models.gemini` | `gemini-3.5-flash-lite` | Judge model |

## Project layout

```
config.yaml      every setting
src/curate/      pipeline code, roughly one module per stage
scripts/         run.py, smoke.py, and calibrate.py (optional threshold tuning from hand-labelled clips)
tests/           unit tests and an end-to-end test with simulated services
docs/design.md   design write-up
```

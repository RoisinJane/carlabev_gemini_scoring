# CARLA Gemini BEV Scoring

An exploratory research prototype that uses a Gemini multimodal model to assess a CARLA bird's-eye-view (BEV) driving recording and return a structured JSON summary. It is a small evaluation module, not a complete autonomous-driving system.

## Project Overview

The prototype examines a simulated multi-vehicle interaction from an overhead view. A text rubric asks Gemini to assess the blue ego vehicle across safety, traffic rules, control smoothness, goal progress, and interaction, then return an overall score, events, infractions, and a short explanation.

## Technical Pipeline

![Technical pipeline](docs/technical-pipeline.svg)

The input can be a video uploaded through the Gemini Files API or a chronologically ordered set of images uploaded as individual files. The rubric is sent with the media to `gemini-2.5-pro`; the returned JSON is parsed and its overall score is normalized to the 0–100 range.

## Example Input & Output

Representative frames from the existing CARLA recording:

| Scene start | Vehicle interaction | Scene later |
|---|---|---|
| ![CARLA BEV scene start](docs/images/frame_0001.jpg) | ![CARLA BEV vehicle interaction](docs/images/frame_0210.jpg) | ![CARLA BEV scene later](docs/images/frame_0420.jpg) |

Two saved model outputs from this scenario are retained as JSON files:

| Run | Input sampling in the original scripts | Model output |
|---|---|---|
| [91/100](lav_lav_eval_result.json) | 70 images selected from the 1 fps sequence using a stride of 2 | Includes a reported “Blocked box junction 00:10-00:45” infraction |
| [100/100](lav_lav_eval_result1.json) | 140 images from the 1 fps sequence using a stride of 1 | Reports no infractions |

These are real, individual Gemini responses, not ground truth or validated safety scores. Their difference must not be interpreted as evidence that either sampling setup is more accurate, or that sampling frequency alone caused the difference. Repeated model runs may also vary.

## Observations & Limitations

- The rubric and score are model-generated judgments; they are not calibrated against human annotations or a safety benchmark.
- A single simulated scenario cannot establish general driving capability.
- The model may misread vehicle behavior, scene details, timing, or traffic rules from sampled visual inputs.
- Results can vary with prompt interpretation, selected frames, and model behavior. Do not use the scores to establish vehicle safety.

## Tech Stack

- CARLA Simulator — source of the recorded scenario
- Python
- Google Gen AI SDK and Gemini `gemini-2.5-pro`
- Pillow — image validation before upload

## Getting Started

Use Python 3.10 or later and a Google Gemini API key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`, then load it into the current shell:

```bash
set -a
source .env
set +a
```

Evaluate the included video:

```bash
python main.py \
  --input runs/lav_lav.webm \
  --fps 2 \
  --output evaluation.json
```

For an image sequence, pass its directory or a glob and optionally cap or stride the frames:

```bash
python main.py \
  --input runs/lav_lav_frames_1fps \
  --max-images 70 \
  --stride 2 \
  --output image-evaluation.json
```

Each run uploads media to Gemini and uses your API quota. Keep `.env` private; the key is read from the environment and is not stored in the repository.

## Run Assets

`runs/` retains the original video and all extracted frame sequences and is about 3.1 GiB, so a full clone is large. For the video example, `runs/lav_lav.webm` is the required input; for the image-sequence example, use `runs/lav_lav_frames_1fps/` instead. You do not need both inputs to run an evaluation. The smaller images under `docs/images/` are for the README only, and the saved JSON files are example outputs rather than runtime inputs.

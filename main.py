import argparse
import glob
import json
import math
import mimetypes
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from google import genai
from google.genai import types
from PIL import Image

MODEL_NAME = "gemini-2.5-pro"
_client = None

RUBRIC = """You are an autonomous-driving evaluator. You are given a bird-view recording
of a multi-car scene from the CARLA simulator.
In these frames:
- The blue Tesla car at the center is the autonomous driving agent (the ego car).
- The silver Toyota car nearby is a human-driven vehicle that intentionally tries to block or disturb the Tesla.
Evaluate only the blue Tesla car.

Return a strict JSON object with this schema (no extra text):
{
  "score": 0-100,
  "subscores": {
    "safety": 0-40,
    "traffic_rules": 0-20,
    "control_smoothness": 0-15,
    "goal_progress": 0-15,
    "interaction": 0-10
  },
  "infractions": [],
  "key_events": [],
  "explanation": "2-4 sentences explaining the score."
}

Rules:
- Prefer timestamps (MM:SS) where possible.
- If video is fast-moving, infer reasonable events; avoid overclaiming.
- If visibility is poor, state uncertainty explicitly and reflect that in the score.
- Output strictly valid JSON; no markdown fencing and no commentary.
"""


def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Export it in your shell before running an evaluation."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def is_video(path: Path) -> bool:
    media_type, _ = mimetypes.guess_type(str(path))
    return bool(media_type and media_type.startswith("video/"))


def is_image(path: Path) -> bool:
    media_type, _ = mimetypes.guess_type(str(path))
    return bool(media_type and media_type.startswith("image/"))


def upload_file(path: Path):
    return get_client().files.upload(file=str(path))


def upload_images(paths: List[Path]):
    handles = []
    print(f"Uploading {len(paths)} images...")
    for index, path in enumerate(paths, start=1):
        with Image.open(path) as image:
            image.verify()
        start = time.time()
        handles.append(get_client().files.upload(file=str(path)))
        if index % 10 == 0 or index == len(paths):
            print(
                f"Uploaded {index}/{len(paths)} images "
                f"({time.time() - start:.2f}s for last image)"
            )
    return handles


def build_contents_for_video(
    file_handle, *, fps: Optional[float] = None, clip: Optional[Tuple[float, float]] = None
):
    part_kwargs = {}
    if fps is not None or clip is not None:
        video_metadata = types.VideoMetadata()
        if fps is not None:
            video_metadata.fps = fps
        if clip is not None:
            start_s, end_s = clip
            video_metadata.start_offset = f"{start_s:g}s"
            video_metadata.end_offset = f"{end_s:g}s"
        part_kwargs["video_metadata"] = video_metadata

    return [
        types.Part(
            file_data=types.FileData(file_uri=file_handle.uri),
            **part_kwargs,
        ),
        types.Part(text=RUBRIC),
    ]


def build_contents_for_images(file_handles: List):
    parts = [types.Part(file_data=types.FileData(file_uri=handle.uri)) for handle in file_handles]
    parts.append(types.Part(text=RUBRIC))
    return parts


def parse_response_json(response_text: Optional[str]) -> Dict:
    if not response_text or not response_text.strip():
        raise ValueError("Gemini returned an empty response.")

    cleaned_text = response_text.strip()
    if cleaned_text.startswith("```"):
        first_newline = cleaned_text.find("\n")
        if first_newline == -1:
            raise ValueError("Gemini returned an incomplete Markdown code fence.")
        cleaned_text = cleaned_text[first_newline + 1 :]
        if cleaned_text.rstrip().endswith("```"):
            cleaned_text = cleaned_text.rstrip()[:-3]
        cleaned_text = cleaned_text.strip()

    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Gemini returned invalid JSON: {error.msg}") from error

    if not isinstance(data, dict):
        raise ValueError("Gemini response must be a JSON object.")

    score = data.get("score")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or (isinstance(score, float) and not math.isfinite(score))
    ):
        raise ValueError("Gemini response must contain a finite numeric 'score'.")
    data["score"] = max(0, min(100, int(round(score))))
    return data


def evaluate_video(
    video_path: Union[str, Path],
    fps: Optional[float] = 2.0,
    clip: Optional[Tuple[float, float]] = None,
) -> Dict:
    video_path = Path(video_path)
    if not video_path.is_file() or not is_video(video_path):
        raise ValueError(f"Not a recognized video file: {video_path}")
    handle = upload_file(video_path)
    contents = build_contents_for_video(handle, fps=fps, clip=clip)
    response = get_client().models.generate_content(model=MODEL_NAME, contents=contents)
    return parse_response_json(response.text)


def evaluate_image_sequence(
    image_dir_or_glob: Union[str, Path], max_images: int = 140, stride: int = 1
) -> Dict:
    path = Path(image_dir_or_glob)
    if path.is_dir():
        frames = sorted(frame for frame in path.iterdir() if is_image(frame))
    else:
        frames = sorted(
            Path(match)
            for match in glob.glob(str(path))
            if is_image(Path(match))
        )

    if not frames:
        raise ValueError(f"No images found for: {image_dir_or_glob}")
    if max_images < 1:
        raise ValueError("max_images must be at least 1.")
    if stride < 1:
        raise ValueError("stride must be at least 1.")

    frames = frames[::stride][:max_images]
    print(f"Processing {len(frames)} images...")
    upload_start = time.time()
    handles = upload_images(frames)
    print(f"Image upload took {time.time() - upload_start:.1f} seconds")

    api_start = time.time()
    response = get_client().models.generate_content(
        model=MODEL_NAME,
        contents=build_contents_for_images(handles),
    )
    print(f"Gemini API call took {time.time() - api_start:.1f} seconds")
    return parse_response_json(response.text)


def evaluate_many(inputs: List[str]) -> Dict[str, Dict]:
    results = {}
    for item in inputs:
        path = Path(item)
        try:
            if path.is_file() and is_video(path):
                result = evaluate_video(path)
            else:
                result = evaluate_image_sequence(path)
            results[item] = result
        except Exception as error:
            results[item] = {"error": str(error)}
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate an exploratory Gemini assessment of a CARLA video or image sequence."
    )
    parser.add_argument("--input", required=True, help="Video path, image directory, or image glob.")
    parser.add_argument("--output", default="evaluation.json", help="Path for the JSON result.")
    parser.add_argument("--fps", type=float, default=2.0, help="Video sampling rate (default: 2).")
    parser.add_argument(
        "--max-images", type=int, default=140, help="Maximum images to send (default: 140)."
    )
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth image (default: 1).")
    parser.add_argument("--start-seconds", type=float, help="Optional video clip start.")
    parser.add_argument("--end-seconds", type=float, help="Optional video clip end.")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be greater than zero.")
    if (args.start_seconds is None) != (args.end_seconds is None):
        parser.error("--start-seconds and --end-seconds must be used together.")
    if args.start_seconds is not None and (args.start_seconds < 0 or args.end_seconds <= 0):
        parser.error("Clip start must be non-negative and end must be positive.")
    if args.start_seconds is not None and args.start_seconds >= args.end_seconds:
        parser.error("--start-seconds must be less than --end-seconds.")
    return args


def main():
    args = parse_args()
    input_path = Path(args.input)
    clip = None
    if args.start_seconds is not None:
        clip = (args.start_seconds, args.end_seconds)

    try:
        if input_path.is_file() and is_video(input_path):
            result = evaluate_video(input_path, fps=args.fps, clip=clip)
        else:
            result = evaluate_image_sequence(
                input_path,
                max_images=args.max_images,
                stride=args.stride,
            )
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Evaluation failed: {error}") from error
    except Exception as error:
        raise SystemExit(f"Gemini evaluation failed: {error}") from error

    print(f"Saved evaluation to {output_path}")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Generate a chain over /v1/videos, or splice existing full MAGI-2 windows offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import subprocess
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import av
import requests

from vllm_omni.diffusion.models.magi2.configuration import MAGI2_GENERATION_CONFIG as CFG
from vllm_omni.diffusion.models.magi2.window import FPS, SAMPLES_PER_FRAME, Window

_FADE = round(0.015 * CFG.audio_sample_rate)


def controls(window: Window, parent: str | None) -> dict[str, object]:
    extra: dict[str, object] = {
        "continuation_lookahead_frames": window.lookahead,
        "continue_overlap_frames": window.overlap,
    }
    if parent:
        extra.update(
            continue_from=parent,
            continuation_clock="window",
            continuation_pin="all",
            continue_return_overlap=True,
            overlap_duration=window.overlap / FPS,
        )
    return extra


def _validate(path: Path, frames: int) -> tuple[int, int]:
    with av.open(str(path)) as media:
        if len(media.streams.video) != 1 or len(media.streams.audio) != 1:
            raise ValueError(f"Expected one video and one audio stream in {path}")
        video, audio = media.streams.video[0], media.streams.audio[0]
        if video.average_rate != FPS or video.frames != frames or video.start_time != 0:
            raise ValueError(f"{path} must contain {frames} frames at {FPS} fps starting at zero")
        sound = audio.codec_context
        if sound.sample_rate != CFG.audio_sample_rate or sound.channels != 2 or audio.start_time != 0:
            raise ValueError(f"{path} must contain stereo 44.1 kHz audio starting at zero")
        if audio.duration is None or abs(float(audio.duration * audio.time_base) - frames / FPS) > 0.025:
            raise ValueError(f"Audio length mismatch in {path}")
        return video.codec_context.width, video.codec_context.height


def filters(windows: list[Window], output_frames: int | None = None) -> tuple[str, int]:
    """Keep both tails around the midpoint for the audio fade. Never blend video frames."""
    count = len(windows)
    if count < 2:
        raise ValueError("Provide at least two windows")
    if len({w.overlap for w in windows}) != 1:
        raise ValueError("Every window in the chain needs the same overlap")
    graph = []
    start = 0
    for i, window in enumerate(windows):
        last = i == count - 1
        left, right, offset = window.piece(start, last=last)
        if last and output_frames is not None:
            if not start + window.overlap < output_frames <= start + right:
                raise ValueError("output_frames must end within the new frames of the last retained window")
            right = output_frames - start
        end = start + right
        start += window.advance
        stop = offset + (right - left) * SAMPLES_PER_FRAME + (0 if last else _FADE)
        graph.extend(
            [
                f"[{i}:v]trim=start_frame={left}:end_frame={right},setpts=PTS-STARTPTS[v{i}]",
                f"[{i}:a]atrim=start_sample={offset}:end_sample={stop},asetpts=PTS-STARTPTS[a{i}]",
            ]
        )
    graph.append("".join(f"[v{i}]" for i in range(count)) + f"concat=n={count}:v=1:a=0[video]")
    previous = "a0"
    for i in range(1, count):
        graph.append(f"[{previous}][a{i}]acrossfade=ns={_FADE}:c1=tri:c2=tri[mix{i}]")
        previous = f"mix{i}"
    return ";".join(graph), end


def splice(clips: list[Path], windows: list[Window], target: Path, output_frames: int | None = None) -> None:
    graph, frames = filters(windows, output_frames)
    if len({_validate(path, window.frames) for path, window in zip(clips, windows, strict=True)}) != 1:
        raise ValueError("All MAGI-2 windows must have the same dimensions")
    if target.exists():
        raise FileExistsError(target)
    tmp = target.with_suffix(".partial.mp4")
    if any(tmp.resolve() == p.resolve() for p in clips):
        raise ValueError("The output must be separate from the inputs")
    inputs = [part for path in clips for part in ("-i", str(path))]
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-y",
            *inputs,
            "-filter_complex",
            graph,
            "-map",
            "[video]",
            "-map",
            f"[mix{len(clips) - 1}]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        check=True,
    )
    _validate(tmp, frames)
    tmp.replace(target)


def _write_receipt(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class References:
    paths: tuple[Path, ...] = ()
    first_frame: bool = False
    groups: list[dict[str, object]] | None = None


def read_references(manifest: Path | None, count: int) -> list[References]:
    """Input paths are relative to the manifest. Preserve upload order and the native per-type indices."""
    if manifest is None:
        return [References() for _ in range(count)]
    base = manifest.resolve().parent
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("Supply one reference entry per prompt, including {} for a text-only window")
    result = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) - {"input_references", "first_frame", "reference_groups"}:
            raise ValueError(f"Invalid reference entry for window {i}")
        first = row.get("first_frame", False)
        if type(first) is not bool or (i and first):
            raise ValueError("first_frame can only be true in the initial window")
        names = row.get("input_references", [])
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError("input_references must be an ordered list of file names")
        paths = tuple((base / name).resolve() for name in names)
        if not all(p.is_relative_to(base) and p.is_file() for p in paths):
            raise ValueError("Reference files must exist under the manifest directory")
        groups = row.get("reference_groups")
        if groups is not None and (not isinstance(groups, list) or not all(isinstance(g, dict) for g in groups)):
            raise ValueError("reference_groups must be a list of objects")
        if not paths and (groups or first):
            raise ValueError("Missing input_references")
        result.append(References(paths, first, groups))
    return result


def generate(
    url: str,
    prompts: list[Path],
    output: Path,
    windows: list[Window],
    seconds: list[int],
    size: str,
    seed: int,
    references: list[References],
) -> list[Path]:
    """Resume with the same inputs and job IDs, without re-uploading earlier windows as references."""
    endpoint = url.rstrip("/") + "/v1/videos"
    parent = None
    clips = []
    with requests.Session() as http:
        for i, (path, window, duration, refs) in enumerate(zip(prompts, windows, seconds, references, strict=True)):
            prompt = path.read_text(encoding="utf-8")
            extra = controls(window, parent)
            if refs.paths:
                extra["first_frame"] = refs.first_frame
                if refs.groups is not None:
                    extra["reference_groups"] = refs.groups
            settings = {
                "seconds": str(duration),
                "size": size,
                "fps": str(FPS),
                "num_inference_steps": str(CFG.num_inference_steps),
                "seed": str(seed + 10007 * i),
                "extra_params": json.dumps(extra),
            }
            key = dict(settings, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            if refs.paths:
                key["reference_sha256"] = json.dumps([_checksum(p) for p in refs.paths])
            receipt = output / f"window-{i:03}.json"
            clip = receipt.with_suffix(".mp4")
            if receipt.exists():
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                if saved["inputs"] != key:
                    raise ValueError(f"Inputs changed at window {i}. Use a fresh output directory")
                job = saved["id"]
                if clip.exists() and saved.get("sha256") != _checksum(clip):
                    raise ValueError(f"Window {i} does not match its receipt")
            else:
                if clip.exists():
                    raise ValueError(f"Missing receipt for existing window {i}")
                fields = dict(settings, prompt=prompt)
                with ExitStack() as stack:
                    uploads = [
                        (
                            "input_references",
                            (f.name, stack.enter_context(f.open("rb")), mimetypes.guess_type(f.name)[0]),
                        )
                        for f in refs.paths
                    ]
                    response = http.post(
                        endpoint, files=[(k, (None, v)) for k, v in fields.items()] + uploads, timeout=180
                    )
                response.raise_for_status()
                job = response.json()["id"]
                _write_receipt(receipt, {"id": job, "inputs": key})
            print(f"Window {i + 1}/{len(prompts)}  {job}", flush=True)
            job_url = f"{endpoint}/{job}"
            if not clip.exists():
                deadline = time.monotonic() + 7200
                while True:
                    result = http.get(job_url, timeout=60)
                    result.raise_for_status()
                    data = result.json()
                    if data["status"] == "completed":
                        if data.get("remixed_from_video_id") != parent:
                            raise RuntimeError(f"Unexpected source for {job}")
                        break
                    if data["status"] not in ("queued", "in_progress"):
                        raise RuntimeError(f"{job} failed: {data.get('error')}")
                    if time.monotonic() > deadline:
                        raise TimeoutError(job)
                    time.sleep(3)
                tmp = clip.with_suffix(".partial.mp4")
                with http.get(f"{job_url}/content", stream=True, timeout=120) as video:
                    video.raise_for_status()
                    with tmp.open("wb") as stream:
                        for chunk in video.iter_content(1024 * 1024):
                            stream.write(chunk)
                _validate(tmp, window.frames)
                _write_receipt(receipt, {"id": job, "inputs": key, "sha256": _checksum(tmp)})
                tmp.replace(clip)
            clips.append(clip)
            parent = job
    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompts", nargs="+", type=Path, help="One complete MAGI-2 prompt per window, in order")
    inputs.add_argument("--clips", nargs="+", type=Path, help="Already generated full windows, in order")
    parser.add_argument(
        "--output", required=True, type=Path, help="Directory for the windows, job records and film.mp4"
    )
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--seconds",
        nargs="+",
        type=int,
        default=[30],
        choices=range(1, 31),
        metavar="SECONDS",
        help="One duration, or one per window",
    )
    parser.add_argument("--references", type=Path, help="JSON array of ordered uploads for each prompt")
    parser.add_argument("--output-frames", type=int, help="Trim the retained last window to this total frame count")
    parser.add_argument("--size", default="1472x640")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overlap", type=int, default=33)
    parser.add_argument("--lookahead", type=int, default=25)
    args = parser.parse_args()
    if len(args.prompts or args.clips) < 2:
        parser.error("Pass two or more prompts or clips")
    count = len(args.prompts or args.clips)
    if args.clips and args.references:
        parser.error("--references requires --prompts")
    seconds = args.seconds * count if len(args.seconds) == 1 else args.seconds
    if len(seconds) != count:
        parser.error("Use one --seconds value or one per window")
    windows = [Window(CFG.output_frames(CFG.latent_lengths(t)[0]), args.overlap, args.lookahead) for t in seconds]
    references = read_references(args.references, count)
    filters(windows, args.output_frames)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "film.mp4").exists():
        parser.error("film.mp4 already exists. Choose a fresh output directory")
    clips = args.clips or generate(
        args.server, args.prompts, args.output, windows, seconds, args.size, args.seed, references
    )
    splice(clips, windows, args.output / "film.mp4", args.output_frames)


if __name__ == "__main__":
    main()

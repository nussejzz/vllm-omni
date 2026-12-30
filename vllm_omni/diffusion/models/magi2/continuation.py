# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in continuation for independently decoded MAGI-2 text-to-video-and-audio requests."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.continuation_request import (
    LATENT_SOURCE_PENDING,
    persisted_clip_path,
)

from .configuration import MAGI2_GENERATION_CONFIG as CFG
from .editing import LatentEdit
from .window import FPS, Window

_FORMAT = "magi2-av-prefix-v1"
_CONTROLS = {
    "continue_from",
    "continue_into",
    "continuation_lookahead_frames",
    "continue_overlap_frames",
    "continuation_clock",
    "continuation_pin",
    "continue_return_overlap",
    "overlap_duration",
}


@dataclass(frozen=True)
class Prefix:
    start: int
    video: torch.Tensor
    audio: torch.Tensor


@dataclass
class Continuation:
    """One request's cache paths and timeline. Only the output rank accesses the files."""

    window: Window
    destination: Path
    source: Path | None
    start: int = 0

    @classmethod
    def resolve(
        cls, extra: Mapping[str, object], directory: Path | None, *, fps: float, seconds: float
    ) -> Continuation | None:
        if _CONTROLS.isdisjoint(extra):
            return None
        if "continue_into" in extra or extra.get("regenerate"):
            raise OmniClientError("MAGI-2 continuation supports forward chaining only")
        if directory is None:
            raise OmniClientError("Configure latent_cache_dir to enable MAGI-2 continuation")
        if fps != FPS:
            raise OmniClientError("MAGI-2 continuation requires 25 fps")
        if extra.get("continuation_pin", "all") != "all" or extra.get("continuation_clock", "window") != "window":
            raise OmniClientError("MAGI-2 requires continuation_pin=all and continuation_clock=window")
        if extra.get("continue_return_overlap", True) is not True:
            raise OmniClientError("MAGI-2 continuation returns the full window including the overlap")
        overlap = extra.get("continue_overlap_frames", 33)
        lookahead = extra.get("continuation_lookahead_frames", 25)
        if not isinstance(overlap, int) or not isinstance(lookahead, int):
            raise OmniClientError("Overlap and lookahead must be integer frame counts")
        frames = CFG.output_frames(CFG.latent_lengths(seconds)[0])
        try:
            window = Window(frames, overlap, lookahead)
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc
        if "overlap_duration" in extra:
            duration = extra["overlap_duration"]
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isclose(duration, overlap / FPS, rel_tol=0, abs_tol=1e-6)
            ):
                raise OmniClientError("overlap_duration must equal continue_overlap_frames / 25")
        key = extra.get("latent_cache_key")
        destination = persisted_clip_path(directory, key)
        if destination is None:
            raise OmniClientError("MAGI-2 continuation needs an asynchronous video job id")
        source = None
        if "continue_from" in extra:
            source = persisted_clip_path(directory, extra["continue_from"])
            if source is None or source == destination:
                raise OmniClientError("Expected a different, completed video id in continue_from")
        elif "continuation_lookahead_frames" not in extra:
            raise OmniClientError("Set continuation_lookahead_frames to start a MAGI-2 chain")
        return cls(window, destination, source)

    def read(self, grid: tuple[int, int, int]) -> Prefix:
        """Read only the retained boundary, before the parent's discarded lookahead."""
        if self.source is None:
            raise RuntimeError("The initial window has no prefix")
        try:
            with safe_open(self.source, framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
                if meta.get("format") != _FORMAT or meta.get("overlap") != str(self.window.overlap):
                    raise ValueError("different format or overlap")
                start = int(meta["next_start"])
                if start <= 0 or start % CFG.video_vae_stride[0]:
                    raise ValueError("off-grid start")
                shape = (CFG.video_latent_channels, self.window.video_rows, *grid[1:])
                audio_shape = (self.window.audio_rows(start), CFG.audio_latent_channels)
                if (
                    tuple(f.get_slice("video").get_shape()) != shape
                    or tuple(f.get_slice("audio").get_shape()) != audio_shape
                ):
                    raise ValueError("different canvas or audio clock")
                v, a = f.get_tensor("video"), f.get_tensor("audio")
                if v.dtype != torch.float32 or a.dtype != torch.float32:
                    raise ValueError("expected float32 latents")
                return Prefix(start, v, a)
        except (OSError, ValueError, KeyError, SafetensorError) as exc:
            raise OmniClientError("Unavailable or incompatible MAGI-2 continuation source") from exc

    def stage(self, prefix: Prefix, grid: tuple[int, int, int], audio_len: int, device: str) -> LatentEdit:
        """Use the native edit solver. Zero regeneration strength also sets the input noise time to zero."""
        self.start = prefix.start
        nv, na = prefix.video.shape[1], prefix.audio.shape[0]
        video = torch.zeros((CFG.video_latent_channels, *grid), dtype=torch.float32, device=device)
        audio = torch.zeros((audio_len, CFG.audio_latent_channels), dtype=torch.float32, device=device)
        vm, am = torch.ones_like(video[:1]), torch.ones_like(audio[:, :1])
        video[:, :nv].copy_(prefix.video)
        audio[:na].copy_(prefix.audio)
        vm[:, :nv] = 0
        am[:na] = 0
        edit = LatentEdit.stage((video, vm), (audio, am), device)
        assert edit is not None
        return edit

    def save(self, video: torch.Tensor, audio: torch.Tensor) -> None:
        """Atomically publish a compact safetensors payload under the video server's .pt cache key."""
        path = self.destination
        pending = path.with_suffix(LATENT_SOURCE_PENDING)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        if not pending.is_file():
            raise RuntimeError("Missing MAGI-2 video job reservation")
        tensors = {
            "video": video[:, self.window.video_tail].detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "audio": audio[self.window.audio_tail(self.start)]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous(),
        }
        metadata = {
            "format": _FORMAT,
            "next_start": str(self.start + self.window.advance),
            "overlap": str(self.window.overlap),
        }
        try:
            save_file(tensors, str(tmp), metadata=metadata)
            os.replace(tmp, path)
            if not pending.is_file():
                path.unlink(missing_ok=True)
        finally:
            tmp.unlink(missing_ok=True)

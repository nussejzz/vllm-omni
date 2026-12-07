# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-addressed H3 clip latents for continuation across requests.

The video server tags each H3 request with ``extra_args["latent_cache_key"]``
(its job id). A finished request stores its denoised video/audio latents here,
on CPU. A later request naming that key in ``extra_args["continue_from"]``
samples a window whose hidden first frames repeat the cached tail, carried as a
frame-0 timeline guide, so no clip is decoded and re-encoded.
Everything else in that request -- references, timeline guides, latent edits,
driving audio, long-video windows -- addresses the returned frames only; the
encoder maps it past the hidden overlap and the decoder trims the overlap.

Every DiT rank runs the same forward on identical inputs, so each rank stores
an identical copy and nothing is broadcast. The cache is per worker process and
is not shared between data-parallel replicas. With a ``latent_cache_dir``, rank
0 also writes each clip to ``<dir>/<key>.pt`` and every rank reloads a clip it
no longer holds from there, so evicted clips and restarts keep their latents.
An unreadable or inconsistent file is a miss, and the pipeline treats a clip
that any rank misses as missing on every rank.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.continuation_request import ContinuationRequest, persisted_clip_path
from vllm_omni.model_executor.models.minimax_h3.long_video import MINIMAX_H3_MAX_CONTINUATION_SECONDS

from .continuation import LatentPrefix, LatentSuffix, _audio_t, _video_t

logger = init_logger(__name__)

LATENT_CACHE_KEY = "latent_cache_key"
# ``--additional-config`` key for the cache size in clips; 0 disables it.
LATENT_CACHE_CLIPS_CONFIG = "latent_cache_clips"
DEFAULT_LATENT_CACHE_CLIPS = 16
_FORMAT = 1
_VIDEO_CHANNELS = 24
_AUDIO_CHANNELS = 32
_FPS = 24
_MAX_TIMELINE_FRAMES = int(MINIMAX_H3_MAX_CONTINUATION_SECONDS * _FPS)


@dataclass(frozen=True)
class CachedClip:
    """Denoised latents of one clip, placed on the chain's global frame timeline."""

    video: torch.Tensor  # [1, C, latent_t, latent_h, latent_w]
    audio: torch.Tensor  # [2, C, audio_t]
    start_frame: int
    num_frames: int

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.num_frames


def latent_cache_clips(additional_config: Mapping[str, object] | None) -> int:
    """The cache size from ``--additional-config``, or the default."""
    value = (additional_config or {}).get(LATENT_CACHE_CLIPS_CONFIG, DEFAULT_LATENT_CACHE_CLIPS)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{LATENT_CACHE_CLIPS_CONFIG} must be a non-negative integer, got {value!r}")
    return value


def _consistent(clip: CachedClip) -> bool:
    """Whether ``clip`` is an fp32 H3 clip whose latent lengths match its frame span."""
    start, frames = clip.start_frame, clip.num_frames
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, frames)) or start < 0:
        return False
    video, audio = clip.video, clip.audio
    return (
        isinstance(video, torch.Tensor)
        and isinstance(audio, torch.Tensor)
        and video.dtype == audio.dtype == torch.float32
        and video.dim() == 5
        and tuple(video.shape[:3]) == (1, _VIDEO_CHANNELS, _video_t(frames))
        and tuple(audio.shape) == (2, _AUDIO_CHANNELS, _audio_t(start + frames) - _audio_t(start))
    )


class LatentClipCache:
    """Thread-safe LRU of :class:`CachedClip` keyed by video job id, optionally backed by a directory."""

    def __init__(self, capacity: int = DEFAULT_LATENT_CACHE_CLIPS, directory: Path | None = None) -> None:
        if capacity < 0:
            raise ValueError(f"{LATENT_CACHE_CLIPS_CONFIG} must be non-negative")
        self.capacity = capacity
        self.directory = directory
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        self._clips: OrderedDict[str, CachedClip] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._clips)

    def put(self, key: str, clip: CachedClip) -> None:
        if self.capacity == 0:
            return
        self._remember(key, clip)
        path = persisted_clip_path(self.directory, key)
        if path is not None and (not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0):
            self._write(path, key, clip)

    def get(self, key: str) -> CachedClip | None:
        with self._lock:
            clip = self._clips.get(key)
            if clip is not None:
                self._clips.move_to_end(key)
                return clip
        path = persisted_clip_path(self.directory, key)
        if self.capacity == 0 or path is None:
            return None
        clip = self._read(path)
        if clip is not None:
            self._remember(key, clip)
        return clip

    def _remember(self, key: str, clip: CachedClip) -> None:
        with self._lock:
            self._clips[key] = clip
            self._clips.move_to_end(key)
            while len(self._clips) > self.capacity:
                self._clips.popitem(last=False)

    @staticmethod
    def _write(path: Path, key: str, clip: CachedClip) -> None:
        tmp = path.with_name(f".{key}.{os.getpid()}.tmp")
        state = {
            "format": _FORMAT,
            "video": clip.video,
            "audio": clip.audio,
            "start_frame": clip.start_frame,
            "num_frames": clip.num_frames,
        }
        try:
            torch.save(state, tmp)
            os.replace(tmp, path)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            logger.warning("MiniMax H3 could not persist latents of %r to %s: %s", key, path, exc)

    @staticmethod
    def _read(path: Path) -> CachedClip | None:
        try:
            if not path.is_file():
                return None
            state = torch.load(path, map_location="cpu", weights_only=True)
            clip = CachedClip(state["video"], state["audio"], state["start_frame"], state["num_frames"])
            if state["format"] != _FORMAT or not _consistent(clip):
                raise ValueError(
                    f"format {state['format']!r}, frames {clip.start_frame}+{clip.num_frames}, video "
                    f"{clip.video.dtype} {tuple(clip.video.shape)}, audio {clip.audio.dtype} {tuple(clip.audio.shape)}"
                )
            return clip
        except Exception as exc:
            logger.warning("MiniMax H3 ignores persisted latents %s: %s", path, exc)
            return None

    def clear(self) -> None:
        with self._lock:
            self._clips.clear()


@dataclass(frozen=True)
class LatentContinuation:
    """The hidden prefix of one request and the global AV span it samples."""

    prefix: LatentPrefix
    num_frames: int  # window frames, overlap included

    @property
    def audio_t(self) -> int:
        start = self.prefix.start_frame
        return _audio_t(start + self.num_frames) - _audio_t(start)

    @property
    def overlap_audio_t(self) -> int:
        return int(self.prefix.audio.shape[-1])


def plan_latent_continuation(
    clip: CachedClip,
    request: ContinuationRequest,
    *,
    num_frames: int,
    latent_h: int,
    latent_w: int,
    lookahead: int = 0,
) -> LatentContinuation:
    """Place a ``num_frames`` window so its first ``overlap`` frames repeat the clip tail."""
    overlap = request.overlap_frames
    if tuple(clip.video.shape[-2:]) != (latent_h, latent_w):
        raise OmniClientError(
            "MiniMax H3 continue_from requires the same canvas as the source video: "
            f"source latent {tuple(clip.video.shape[-2:])}, request latent {(latent_h, latent_w)}"
        )
    if overlap > clip.num_frames:
        raise OmniClientError(
            f"MiniMax H3 continue_overlap_frames ({overlap}) exceeds the source video ({clip.num_frames} frames)"
        )
    if overlap >= num_frames:
        raise OmniClientError(
            f"MiniMax H3 continuation window ({num_frames} frames) must exceed continue_overlap_frames ({overlap})"
        )
    if overlap + lookahead > clip.num_frames:
        raise OmniClientError(
            f"MiniMax H3 h3_seam.lookahead ({lookahead}) leaves less than continue_overlap_frames ({overlap}) "
            f"of the source video ({clip.num_frames} frames)"
        )
    end = clip.end_frame - lookahead
    start = end - overlap
    if start + num_frames > _MAX_TIMELINE_FRAMES:
        raise OmniClientError(
            f"MiniMax H3 continuation chains are limited to {MINIMAX_H3_MAX_CONTINUATION_SECONDS:g} seconds"
        )
    overlap_audio_t = _audio_t(end) - _audio_t(start)
    video_end = clip.video.shape[2] - lookahead // 17 * 5
    audio_end = clip.audio.shape[-1] - (_audio_t(clip.end_frame) - _audio_t(end))
    if overlap_audio_t > audio_end:
        raise OmniClientError("MiniMax H3 cached source audio is shorter than the requested overlap")
    prefix = LatentPrefix(
        video=clip.video[:, :, video_end - _video_t(overlap) : video_end],
        audio=clip.audio[..., audio_end - overlap_audio_t : audio_end],
        start_frame=start,
        overlap_frames=overlap,
    )
    return LatentContinuation(prefix=prefix, num_frames=num_frames)


def plan_latent_suffix(
    clip: CachedClip,
    source: str,
    *,
    start_frame: int,
    num_frames: int,
    overlap: int,
    audio_offset: int,
    latent_h: int,
    latent_w: int,
) -> LatentSuffix:
    """Take the head of ``clip`` that the last ``overlap`` frames of a window at ``start_frame`` repeat."""
    if tuple(clip.video.shape[-2:]) != (latent_h, latent_w):
        raise OmniClientError(
            "MiniMax H3 h3_seam.tail_from requires the same canvas as this request: "
            f"tail latent {tuple(clip.video.shape[-2:])}, request latent {(latent_h, latent_w)}"
        )
    if num_frames - 2 * overlap < 17:
        raise OmniClientError(
            "MiniMax H3 h3_seam.tail_from needs a window of at least 2 x continue_overlap_frames + 17 frames, "
            f"got {num_frames}"
        )
    frame_index = num_frames - overlap
    if frame_index % 3:
        raise OmniClientError(
            "MiniMax H3 h3_seam.tail_from needs window - overlap divisible by 3 for the 40 Hz audio grid, "
            f"got {frame_index}"
        )
    tail_start = start_frame + frame_index
    if clip.start_frame != tail_start:
        raise OmniClientError(
            f"MiniMax H3 h3_seam.tail_from={source!r} starts at global frame {clip.start_frame}, but this window's "
            f"last {overlap} frames start at {tail_start}; regenerate the hop with its original window length "
            "and overlap"
        )
    n = _video_t(overlap)
    m = _audio_t(tail_start + overlap) - _audio_t(tail_start)
    if clip.num_frames < overlap or clip.video.shape[2] < n or clip.audio.shape[-1] < m:
        raise OmniClientError(
            f"MiniMax H3 h3_seam.tail_from={source!r} is shorter than continue_overlap_frames ({overlap})"
        )
    return LatentSuffix(
        video=clip.video[:, :, :n],
        audio=clip.audio[..., :m],
        frame_index=frame_index,
        overlap_frames=overlap,
        audio_skip=_audio_t(tail_start + audio_offset) - _audio_t(tail_start),
        source=source,
    )


def trim_decoded_overlap(
    video: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    frames: int,
    audio_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop the hidden overlap from decoded ``[B, C, F, H, W]`` frames and ``[..., S]`` audio."""
    if audio is not None:
        audio = audio[..., round(audio.shape[-1] * audio_fraction) :]
    return video[:, :, frames:], audio

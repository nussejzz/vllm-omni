# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request contract for continuing an earlier H3 video across requests.

A request naming ``extra_args["continue_from"]`` is generated as a window whose
first ``continue_overlap_frames`` frames repeat the end of that video. The
overlap is hidden: every frame-addressed input of the request -- timeline
guides, FL2VA keyframes, latent-edit masks and media, driving audio -- refers
to the returned clip, whose frame 0 is the first new frame. These helpers map
those output coordinates onto the window the model samples.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm_omni.errors import OmniClientError

CONTINUE_FROM = "continue_from"
CONTINUE_OVERLAP_FRAMES = "continue_overlap_frames"
DEFAULT_CONTINUE_OVERLAP_FRAMES = 22
# The hidden overlap sits on the 17n+5 grid, so the new frames after it come in
# whole 17-frame groups of five latents each.
_NEW_FRAME_GROUP = 17
LATENT_CACHE_DIR_CONFIG = "latent_cache_dir"
LATENT_CACHE_DIR_ENV = "H3_LATENT_CACHE_DIR"
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def latent_cache_dir(additional_config: Mapping[str, object] | None) -> Path | None:
    """The directory clips persist to, from ``--additional-config`` or else ``$H3_LATENT_CACHE_DIR``.

    The diffusion workers and the video API both resolve it here. An API whose
    diffusion stage runs out of process sees no ``additional_config`` and reads
    only the environment variable, so such deployments must set it.
    """
    value = (additional_config or {}).get(LATENT_CACHE_DIR_CONFIG) or os.environ.get(LATENT_CACHE_DIR_ENV) or None
    if value is None:
        return None
    if not isinstance(value, str) or not os.path.isabs(value):
        raise ValueError(f"{LATENT_CACHE_DIR_CONFIG} must be an absolute path, got {value!r}")
    return Path(value)


def persisted_clip_path(directory: Path | None, key: str, suffix: str = ".pt") -> Path | None:
    """Where a clip's latents persist under ``directory``; None for keys that cannot name a file there."""
    if directory is None or not isinstance(key, str) or not _KEY.fullmatch(key):
        return None
    return directory / f"{key}{suffix}"


@dataclass(frozen=True)
class ContinuationRequest:
    source: str
    overlap_frames: int


def resolve_continuation_request(extra: Mapping[str, Any]) -> ContinuationRequest | None:
    source = extra.get(CONTINUE_FROM)
    if source is None:
        return None
    if not isinstance(source, str) or not source:
        raise OmniClientError("MiniMax H3 continue_from must be a non-empty video id")
    overlap = extra.get(CONTINUE_OVERLAP_FRAMES, DEFAULT_CONTINUE_OVERLAP_FRAMES)
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 5 or overlap % 17 != 5:
        raise OmniClientError("MiniMax H3 continue_overlap_frames must be an integer on the 17n+5 frame grid")
    return ContinuationRequest(source, overlap)


def continuation_output_frames(requested_frames: int) -> int:
    """The returned clip length nearest to the request: whole groups after the hidden overlap."""
    return _NEW_FRAME_GROUP * max(1, round(requested_frames / _NEW_FRAME_GROUP))


def window_frame_index(index: int, overlap_frames: int) -> int:
    """Map an output frame index to the window; negative indices already count from the shared end."""
    return index + overlap_frames if index >= 0 else index

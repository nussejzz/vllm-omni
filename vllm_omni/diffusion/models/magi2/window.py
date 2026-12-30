# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Frame and sample clocks shared by MAGI-2 tail extraction and client-side splicing."""

from __future__ import annotations

from dataclasses import dataclass

from .configuration import MAGI2_GENERATION_CONFIG as CFG

FPS = int(CFG.fps)
SAMPLES_PER_FRAME = CFG.audio_sample_rate // FPS
_HOP = CFG.audio_hop_length
_STRIDE = CFG.video_vae_stride[0]


@dataclass(frozen=True)
class Window:
    """One independently decoded 25 fps window, including its overlap and disposable tail."""

    frames: int
    overlap: int = 33
    lookahead: int = 25

    def __post_init__(self) -> None:
        if type(self.frames) is not int or (self.frames - CFG.tail_frames - 1) % _STRIDE:
            raise ValueError("Expected a native MAGI-2 window including the repeated tail frame")
        if type(self.overlap) is not int or self.overlap <= 1 or (self.overlap - 1) % _STRIDE:
            raise ValueError("continue_overlap_frames must be 4n+1 with n >= 1")
        if type(self.lookahead) is not int or self.lookahead < 1 or (self.lookahead - 1) % _STRIDE:
            raise ValueError("continuation_lookahead_frames must be 4n+1 including the repeated tail frame")
        if self.kept < 2 * self.overlap:
            raise ValueError("The retained window must have room for two disjoint overlaps")

    @property
    def kept(self) -> int:
        return self.frames - self.lookahead

    @property
    def advance(self) -> int:
        return self.kept - self.overlap

    @property
    def video_rows(self) -> int:
        return 1 + (self.overlap - 1) // _STRIDE

    @property
    def video_tail(self) -> slice:
        start = self.advance // _STRIDE
        return slice(start, start + self.video_rows)

    def audio_rows(self, start: int) -> int:
        """Keep only rows ending by the end of the overlap. The last partial row is resampled."""
        return (start + self.overlap) * SAMPLES_PER_FRAME // _HOP - start * SAMPLES_PER_FRAME // _HOP

    def audio_tail(self, start: int) -> slice:
        """Index relative to this window's first codec row on the continuous audio clock."""
        child = start + self.advance
        offset = child * SAMPLES_PER_FRAME // _HOP - start * SAMPLES_PER_FRAME // _HOP
        return slice(offset, offset + self.audio_rows(child))

    def piece(self, start: int, *, last: bool) -> tuple[int, int, int]:
        """Local half-open video interval and sample offset, cutting at the overlap midpoint."""
        left = self.overlap // 2 if start else 0
        right = self.kept if last else self.advance + self.overlap // 2
        phase = start * SAMPLES_PER_FRAME % _HOP
        return left, right, left * SAMPLES_PER_FRAME + phase

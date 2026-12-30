# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 AV continuation on the native sampler, with a tiny spatial grid and no weights."""

import os
from pathlib import Path

import pytest
import torch

from vllm_omni.diffusion.models.magi2.configuration import MAGI2_GENERATION_CONFIG as CFG
from vllm_omni.diffusion.models.magi2.continuation import Continuation
from vllm_omni.diffusion.models.magi2.sampler import denoise
from vllm_omni.diffusion.models.magi2.window import SAMPLES_PER_FRAME, Window
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def test_splice_matches_three_native_windows():
    w = Window(750)
    assert w.video_tail == slice(173, 182)
    assert w.audio_tail(0) == slice(1192, 1248)
    assert w.audio_tail(692) == slice(1192, 1249)
    assert w.advance == 692
    assert w.piece(0, last=False) == (0, 708, 0)
    assert w.piece(692, last=False) == (16, 708, 16 * 1764 + 80)
    assert w.piece(1384, last=True) == (16, 725, 16 * 1764 + 160)
    assert w.kept + 2 * w.advance == 2109
    assert 2109 * SAMPLES_PER_FRAME == 3_720_276


@pytest.mark.parametrize("overlap", [25, 33])
def test_audio_phase_is_absolute_across_wraps(overlap):
    w = Window(750, overlap)
    for i in range(512):
        start = i * w.advance
        left, right, offset = w.piece(start, last=False)
        parent_sample = (start * 1764 // 1024) * 1024
        assert parent_sample + offset == (start + left) * 1764
        if i:
            assert left == overlap // 2
            assert right - left == w.advance
        tail = w.audio_tail(start)
        assert parent_sample + tail.start * 1024 == ((start + w.advance) * 1764 // 1024) * 1024
        assert 0 <= (start + w.kept) * 1764 - (parent_sample + tail.stop * 1024) < 1024


def _request(directory: Path, key: str, parent: str | None = None) -> Continuation:
    extra: dict[str, object] = {"latent_cache_key": key, "continuation_lookahead_frames": 25}
    if parent:
        extra.update(
            continue_from=parent,
            continuation_pin="all",
            continuation_clock="window",
            continue_return_overlap=True,
            continue_overlap_frames=33,
            overlap_duration=1.32,
        )
    result = Continuation.resolve(extra, directory, seconds=30, fps=25)
    assert result is not None
    (directory / f"{key}.pending").touch()
    return result


def test_three_windows_hold_only_the_selected_prefix(tmp_path):
    grid = (188, 1, 2)
    rng = torch.Generator().manual_seed(42)
    prev_video = torch.randn((48, *grid), generator=rng)
    prev_audio = torch.randn((1292, 64), generator=rng)
    _request(tmp_path, "a").save(prev_video, prev_audio)
    for source, dest, rows in [("a", "b", 56), ("b", "c", 57)]:
        child = _request(tmp_path, dest, source)
        prefix = child.read(grid)
        assert torch.equal(prefix.video, prev_video[:, 173:182])
        assert torch.equal(prefix.audio, prev_audio[1192 : 1192 + rows])
        edit = child.stage(prefix, grid, 1292, "cpu")
        calls = []

        def velocity(video, video_t, audio, audio_t):
            calls.append(True)
            assert torch.equal(video[:, :9], prefix.video)
            assert torch.equal(audio[:rows], prefix.audio)
            assert video_t.reshape(188, -1)[:9].eq(0).all() and video_t.reshape(188, -1)[9:].gt(0).all()
            assert audio_t[:rows].eq(0).all() and audio_t[rows:].gt(0).all()
            return video * 0.1, audio * 0.2

        video, audio = denoise(
            velocity,
            video=torch.randn(prev_video.shape, generator=rng),
            audio=torch.randn(prev_audio.shape, generator=rng),
            first_frame=None,
            steps=16,
            video_shift=CFG.shift,
            audio_shift=CFG.audio_shift,
            edit=edit,
        )
        assert len(calls) == 16
        assert torch.equal(video[:, :9], prev_video[:, 173:182])
        assert torch.equal(audio[:rows], prev_audio[1192 : 1192 + rows])
        assert not torch.equal(video[:, 9], prev_video[:, 182])
        assert not torch.equal(audio[rows], prev_audio[1192 + rows])
        child.save(video, audio)
        prev_video, prev_audio = video, audio


@pytest.mark.parametrize(
    "field, value",
    [
        ("continue_into", "old"),
        ("continue_from", "../escape"),
        ("continue_from", "new"),
        ("latent_cache_key", "../escape"),
        ("continuation_clock", "global"),
        ("continuation_pin", "video"),
        ("continue_return_overlap", False),
        ("continue_overlap_frames", 22),
        ("continue_overlap_frames", True),
        ("continuation_lookahead_frames", 0),
        ("continuation_lookahead_frames", 701),
        ("overlap_duration", 1.0),
        ("overlap_duration", float("nan")),
        ("regenerate", True),
    ],
)
def test_unsupported_contracts_are_rejected(tmp_path, field, value):
    extra = {"latent_cache_key": "new", "continue_from": "parent", field: value}
    with pytest.raises(OmniClientError):
        Continuation.resolve(extra, tmp_path, seconds=30, fps=25)


def test_cancel_during_publication_leaves_no_prefix(tmp_path, mocker):
    first = _request(tmp_path, "cancelled")
    pending = tmp_path / "cancelled.pending"
    replace = os.replace

    def cancel_then_publish(src, dest):
        assert pending.exists() and Path(src).is_file()
        pending.unlink()
        replace(src, dest)

    publish = mocker.patch("vllm_omni.diffusion.models.magi2.continuation.os.replace", side_effect=cancel_then_publish)
    first.save(torch.zeros(48, 188, 1, 2), torch.zeros(1292, 64))
    publish.assert_called_once()
    assert not first.destination.exists()
    assert not list(tmp_path.iterdir())


def test_ordinary_request_is_a_noop_and_invalid_sources_fail_closed(tmp_path):
    assert Continuation.resolve({"latent_cache_key": "ordinary"}, tmp_path, seconds=5, fps=12.5) is None
    extra = {"latent_cache_key": "id", "continuation_lookahead_frames": 25}
    with pytest.raises(OmniClientError, match="latent_cache_dir"):
        Continuation.resolve(extra, None, seconds=30, fps=25)
    with pytest.raises(OmniClientError, match="25 fps"):
        Continuation.resolve(extra, tmp_path, seconds=30, fps=12.5)
    child = _request(tmp_path, "child", "parent")
    with pytest.raises(OmniClientError, match="incompatible"):
        child.read((188, 1, 1))
    parent = _request(tmp_path, "parent")
    parent.save(torch.zeros(48, 188, 1, 2), torch.zeros(1292, 64))
    with pytest.raises(OmniClientError, match="incompatible"):
        child.read((188, 1, 1))
    parent.destination.write_bytes(b"corrupt cache")
    with pytest.raises(OmniClientError, match="incompatible"):
        child.read((188, 1, 2))

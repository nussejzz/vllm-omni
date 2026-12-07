# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-hop regeneration: a window whose last frames are pinned to the next clip's head."""

from __future__ import annotations

import contextlib
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.continuation import (
    ContinuationWindow,
    SeamOptions,
    _audio_t,
    _video_t,
    diffuse_continuation,
    diffuse_with_suffix,
    resolve_seam,
    seam_window_args,
    suffix_window_args,
    window_args,
)
from vllm_omni.diffusion.models.minimax_h3.latent_cache import CachedClip, plan_latent_continuation, plan_latent_suffix
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
    minimax_h3_unpack_audio_tokens,
    minimax_h3_unpatchify_video_tokens,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.continuation_request import ContinuationRequest

from .test_minimax_h3_latent_cache import LATENT_H, LATENT_W, _conditioning, _pipeline, _run, _sampler
from .test_minimax_h3_seam import (
    _CHAIN,
    _WINDOWS,
    _condition_rows,
    _kwargs,
    _MaskedModel,
    _records,
    _seam_lines,
)
from .test_minimax_h3_step_execution import _step_pipeline
from .test_pika_h3 import _spec

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_FRAME_ROWS = (LATENT_H // 2) * (LATENT_W // 2)
_LV_SEAM = {"pin": "video", "return_overlap": True, "diag": True, "clock": "window"}


def _random_clip(num_frames: int, start: int, seed: int) -> CachedClip:
    generator = torch.Generator().manual_seed(seed)
    return CachedClip(
        video=torch.randn(1, 24, _video_t(num_frames), LATENT_H, LATENT_W, generator=generator),
        audio=torch.randn(2, 32, _audio_t(start + num_frames) - _audio_t(start), generator=generator),
        start_frame=start,
        num_frames=num_frames,
    )


def _suffix(clip, *, start=255, num_frames=277, offset=0, latent_h=LATENT_H):
    return plan_latent_suffix(
        clip,
        "next",
        start_frame=start,
        num_frames=num_frames,
        overlap=22,
        audio_offset=offset,
        latent_h=latent_h,
        latent_w=LATENT_W,
    )


def _patchify(video):
    return minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2))


def _plan(parent, num_frames):
    return plan_latent_continuation(
        parent, ContinuationRequest("a", 22), num_frames=num_frames, latent_h=LATENT_H, latent_w=LATENT_W
    )


def test_tail_options_default_off():
    for seam in (_LV_SEAM, {**_LV_SEAM, "tail_from": None}):
        resolved = resolve_seam({**_CHAIN, "h3_seam": seam}, continuation=None, renoise=True, step_execution=False)
        assert resolved == SeamOptions(pin="video", clock="window", return_overlap=True, diag=True)
        assert resolved.tail_from is None
        assert (resolved.tail_pin, resolved.tail_guide, resolved.tail_audio, resolved.tail_audio_offset) == (
            "video",
            True,
            "splice",
            0,
        )


_NEXT = {"tail_from": "next"}


@pytest.mark.parametrize(
    "seam,chain,continuation,renoise,match",
    [
        ({"tail_pin": "all"}, True, None, True, "MiniMax H3 h3_seam.tail_pin requires h3_seam.tail_from"),
        (
            {"tail_from": None, "tail_guide": False, "tail_audio_offset": 3},
            True,
            None,
            True,
            "MiniMax H3 h3_seam.tail_audio_offset/tail_guide requires h3_seam.tail_from",
        ),
        ({"tail_from": ""}, True, None, True, "tail_from must be a non-empty video id string"),
        ({"tail_from": 3}, True, None, True, "tail_from must be a non-empty video id string"),
        (_NEXT, False, _WINDOWS, True, "requires a single-window continue_from request (no long_video_mode"),
        ({"tail_pin": "all"}, False, None, True, "MiniMax H3 h3_seam requires long_video_mode=continuation or"),
        (_NEXT, True, _WINDOWS, True, "requires a single-window continue_from request (no long_video_mode"),
        ({"tail_from": "clip-1"}, True, None, True, "must name the next hop, not the continue_from source"),
        (_NEXT, True, None, False, "tail_from requires the re-noising sampler (Pika H3 Flex)"),
        ({**_NEXT, "lookahead": 17}, True, None, True, "tail_from requires h3_seam.lookahead=0"),
        ({**_NEXT, "tail_pin": "audio"}, True, None, True, "tail_pin must be one of video, all"),
        ({**_NEXT, "tail_guide": 1}, True, None, True, "tail_guide must be a boolean"),
        ({**_NEXT, "tail_audio": "mute"}, True, None, True, "tail_audio must be one of splice, sampled"),
        (
            {**_NEXT, "tail_pin": "all", "tail_audio": "sampled"},
            True,
            None,
            True,
            "tail_audio=sampled requires tail_pin=video",
        ),
        *(
            ({**_NEXT, "tail_audio_offset": offset}, True, None, True, "integer in [0, continue_overlap_frames)")
            for offset in (-1, 22, True, 1.5)
        ),
        (
            {**_NEXT, "tail_audio": "sampled", "tail_audio_offset": 11},
            True,
            None,
            True,
            "tail_audio_offset requires tail_audio=splice",
        ),
    ],
)
def test_invalid_tail_options(seam, chain, continuation, renoise, match):
    extra = {"h3_seam": seam, **(_CHAIN if chain else {})}
    with pytest.raises(OmniClientError, match=re.escape(match)):
        resolve_seam(extra, continuation=continuation, renoise=renoise, step_execution=False)


_ARMS = {
    "A": ({}, ("video", True, "splice", 0)),
    "B": ({"tail_pin": "all"}, ("all", True, "splice", 0)),
    "C": ({"tail_audio": "sampled"}, ("video", True, "sampled", 0)),
    "D": ({"tail_guide": False}, ("video", False, "splice", 0)),
    "E": ({"tail_audio_offset": 11}, ("video", True, "splice", 11)),
    "F": ({"tail_pin": "all", "tail_audio_offset": 11}, ("all", True, "splice", 11)),
}


@pytest.mark.parametrize("arm", sorted(_ARMS))
def test_valid_tail_arms(arm):
    fields, expected = _ARMS[arm]
    extra = {**_CHAIN, "h3_seam": {**_LV_SEAM, **_NEXT, **fields}}
    seam = resolve_seam(extra, continuation=None, renoise=True, step_execution=False)
    assert seam == SeamOptions(pin="video", clock="window", return_overlap=True, diag=True, tail_from="next", **fields)
    assert (seam.tail_pin, seam.tail_guide, seam.tail_audio, seam.tail_audio_offset) == expected


_HEAD_FREE = {"pin": "video", "clock": "window", "diag": True, **_NEXT}


@pytest.mark.parametrize(
    "fields",
    [{}, {"tail_audio_offset": 21}, {"tail_pin": "all"}, {"tail_guide": False}, {"tail_audio": "sampled"}],
)
def test_head_free_tail_options(fields):
    seam = resolve_seam({"h3_seam": {**_HEAD_FREE, **fields}}, continuation=None, renoise=True, step_execution=False)
    assert seam == SeamOptions(pin="video", clock="window", diag=True, tail_from="next", **fields)


@pytest.mark.parametrize(
    "fields,continuation,renoise,match",
    [
        ({"return_overlap": True}, None, True, "h3_seam.return_overlap requires continue_from"),
        ({"tail_audio_offset": 22}, None, True, "integer in [0, continue_overlap_frames)"),
        ({"pin": "none"}, None, False, "tail_from requires the re-noising sampler (Pika H3 Flex)"),
        ({"clock": "global"}, _WINDOWS, True, "requires a single-window continue_from request"),
        ({"pin": "chunk"}, None, True, "pin=chunk requires in-request continuation"),
        ({"seed_stride": 10007}, None, True, "seed_stride applies to in-request windows"),
        ({"lookahead": 17}, None, True, "tail_from requires h3_seam.lookahead=0"),
    ],
)
def test_invalid_head_free_tail_options(fields, continuation, renoise, match):
    extra = {"h3_seam": {**_HEAD_FREE, **fields}}
    with pytest.raises(OmniClientError, match=re.escape(match)):
        resolve_seam(extra, continuation=continuation, renoise=renoise, step_execution=False)


def test_plan_latent_suffix_takes_the_next_head():
    clip = _random_clip(226, 510, 4)
    for offset, skip in ((0, 0), (11, 18)):
        suffix = _suffix(clip, offset=offset)
        assert (suffix.frame_index, suffix.overlap_frames, suffix.audio_skip, suffix.source) == (255, 22, skip, "next")
        assert suffix.video.shape[2] == 7 and suffix.audio.shape[-1] == 37
        assert torch.equal(suffix.video, clip.video[:, :, :7]) and torch.equal(suffix.audio, clip.audio[..., :37])


@pytest.mark.parametrize(
    "clip_start,clip_frames,num_frames,latent_h,trim,match",
    [
        (510, 226, 277, LATENT_H + 2, False, "tail latent (4, 6), request latent (6, 6)"),
        (510, 226, 56, LATENT_H, False, "at least 2 x continue_overlap_frames + 17 frames, got 56"),
        (510, 226, 141, LATENT_H, False, "divisible by 3 for the 40 Hz audio grid, got 119"),
        (527, 226, 277, LATENT_H, False, "starts at global frame 527, but this window's last 22 frames start at 510"),
        (510, 5, 277, LATENT_H, False, "is shorter than continue_overlap_frames (22)"),
        (510, 226, 277, LATENT_H, True, "is shorter than continue_overlap_frames (22)"),
    ],
)
def test_invalid_latent_suffix(clip_start, clip_frames, num_frames, latent_h, trim, match):
    clip = _random_clip(clip_frames, clip_start, 5)
    if trim:
        clip = replace(clip, audio=clip.audio[..., :36])
    with pytest.raises(OmniClientError, match=re.escape(match)):
        _suffix(clip, num_frames=num_frames, latent_h=latent_h)


@pytest.mark.parametrize(
    "head_pin,tail_pin,offset", [("video", "video", 0), ("video", "all", 0), ("video", "all", 11), ("all", "all", 0)]
)
def test_tail_pins_are_the_last_rows_in_target_order(head_pin, tail_pin, offset):
    window = ContinuationWindow(255, 532, 22)
    latent_t, audio_t = _video_t(277), window.audio_end - window.audio_start
    generator = torch.Generator().manual_seed(6)
    head_v = torch.randn(1, 24, 7, LATENT_H, LATENT_W, generator=generator)
    head_a = torch.randn(2, 32, window.overlap_audio_t, generator=generator)
    suffix = _suffix(_random_clip(226, 510, 6), offset=offset)
    seam = SeamOptions(pin=head_pin, tail_from="next", tail_pin=tail_pin, tail_audio_offset=offset)
    kwargs = _kwargs(277, seam=seam)
    args = window_args(kwargs, window, video_tail=head_v, audio_tail=head_a, timeline_guide=True)
    args.update(seam_window_args(seam, kwargs, window, 0, head_v, head_a))
    (video_rows, video_values, groups), audio_pin = suffix_window_args(seam, args, suffix)["pins"]
    assert groups == 14 and video_rows.numel() == 14 * _FRAME_ROWS
    rows_v = torch.zeros(latent_t * _FRAME_ROWS, 96)
    rows_v[video_rows] = video_values
    latent = minimax_h3_unpatchify_video_tokens(
        rows_v, latent_shape=(latent_t, LATENT_H // 2, LATENT_W // 2, 24), patch_size=(1, 2, 2)
    )
    assert torch.equal(latent[:, :, :7], head_v) and torch.equal(latent[:, :, -7:], suffix.video)
    assert torch.all(latent[:, :, 7:-7] == 0)
    if tail_pin == "video":
        assert audio_pin is None
        return
    rows, values, audio_groups = audio_pin
    assert audio_groups == 1
    rows_a = torch.zeros(2 * audio_t, 32)
    rows_a[rows] = values
    unpacked = minimax_h3_unpack_audio_tokens(rows_a, audio_t=2 * audio_t, audio_channel=2)
    kept = 19 if offset else 37
    head = 37 if head_pin == "all" else 0
    assert torch.equal(unpacked[..., -kept:], suffix.audio[..., 37 - kept :])
    assert torch.equal(unpacked[..., :head], head_a[..., :head]) and torch.all(unpacked[..., head:-kept] == 0)
    if head_pin == "all":
        steps = torch.arange(audio_t - 37, audio_t)
        assert torch.equal(rows, torch.cat((args["pins"][1][0], steps, steps + audio_t)))


def _tail_call(seam, *, ref=False, tail=True):
    plan = _plan(_random_clip(277, 0, 7), 277)
    extra = {}
    if ref:
        extra = dict(
            ref_blocks=[{"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W}],
            visual_condition=torch.randn(_FRAME_ROWS, 96, generator=torch.Generator().manual_seed(8)),
            visual_condition_shapes=[(1, LATENT_H, LATENT_W)],
        )
    kwargs = _kwargs(277, seam=seam, **extra)
    kwargs["audio_t"] = plan.audio_t
    suffix = _suffix(_random_clip(226, 510, 9)) if tail else None
    calls: list[dict] = []
    diffuse_continuation(
        _sampler(calls), kwargs, window_frames=277, overlap_frames=22, prefix=plan.prefix, suffix=suffix
    )
    return plan.prefix, suffix, calls[0], kwargs


def test_tail_guide_inserts_after_the_frame0_guide():
    seam = SeamOptions(pin="video", clock="window", tail_from="next")
    prefix, suffix, call, _ = _tail_call(seam)
    shape = {"latent_t": 7, "latent_h": LATENT_H, "latent_w": LATENT_W}
    assert call["guide_blocks"] == [
        {"kind": "video_audio", "frame_index": 0, "ref_audio_t": 37, **shape},
        {"kind": "video_audio", "frame_index": 255, "ref_audio_t": 37, **shape},
    ]
    assert call["visual_condition_shapes"] == [(7, LATENT_H, LATENT_W)] * 2
    assert call["audio_condition_lengths"] == [37, 37]
    assert torch.equal(call["visual_condition"], torch.cat((_patchify(prefix.video), _patchify(suffix.video))))
    assert call["visual_condition"].shape == (14 * _FRAME_ROWS, 96) and call["audio_condition"].shape == (148, 32)
    audio = torch.cat((minimax_h3_pack_audio_latent(prefix.audio), minimax_h3_pack_audio_latent(suffix.audio)))
    assert torch.equal(call["audio_condition"], audio)

    prefix, suffix, call, kwargs = _tail_call(seam, ref=True)
    assert [block["frame_index"] for block in call["guide_blocks"]] == [0, 255]
    assert call["ref_blocks"] == kwargs["ref_blocks"]
    assert call["visual_condition_shapes"] == [(7, LATENT_H, LATENT_W)] * 2 + [(1, LATENT_H, LATENT_W)]
    expected = (_patchify(prefix.video), _patchify(suffix.video), kwargs["visual_condition"])
    assert torch.equal(call["visual_condition"], torch.cat(expected))

    unguided = SeamOptions(clock="window", tail_from="next", tail_guide=False)
    _, suffix, call, _ = _tail_call(unguided)
    _, _, base, _ = _tail_call(unguided, tail=False)
    assert set(call) == set(base) | {"pins"}
    for key, value in base.items():
        assert torch.equal(call[key], value) if isinstance(value, torch.Tensor) else call[key] == value, key
    (rows, values, groups), audio_pin = call["pins"]
    assert groups == 7 and audio_pin is None and torch.equal(values, _patchify(suffix.video))
    assert torch.equal(rows, torch.arange(75 * _FRAME_ROWS, 82 * _FRAME_ROWS))


@pytest.mark.parametrize("audio_ref", [False, True])
def test_tail_guide_without_head_goes_first(audio_ref):
    generator = torch.Generator().manual_seed(14)
    image = torch.randn(_FRAME_ROWS, 96, generator=generator)
    ref_audio = torch.randn(2 * 40, 32, generator=generator)
    refs = [{"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W}]
    if audio_ref:
        refs.append({"kind": "audio", "ref_audio_t": 40})
    seam = SeamOptions(pin="video", tail_from="next")
    kwargs = _kwargs(
        277,
        seam=seam,
        ref_blocks=refs,
        guide_blocks=None,
        visual_condition=image,
        visual_condition_shapes=[(1, LATENT_H, LATENT_W)],
        audio_condition=ref_audio if audio_ref else None,
        audio_condition_lengths=[40] if audio_ref else None,
    )
    suffix = _suffix(_random_clip(277, 255, 15), start=0)
    args = window_args(kwargs, ContinuationWindow(0, 277, 0))
    out = suffix_window_args(seam, args, suffix, head=False)
    shape = {"latent_t": 7, "latent_h": LATENT_H, "latent_w": LATENT_W}
    assert out["guide_blocks"] == [{"kind": "video_audio", "frame_index": 255, "ref_audio_t": 37, **shape}]
    assert out["visual_condition_shapes"] == [(7, LATENT_H, LATENT_W), (1, LATENT_H, LATENT_W)]
    assert torch.equal(out["visual_condition"], torch.cat((_patchify(suffix.video), image)))
    tail_audio = minimax_h3_pack_audio_latent(suffix.audio)
    if audio_ref:
        assert out["audio_condition_lengths"] == [37, 40]
        assert torch.equal(out["audio_condition"], torch.cat((tail_audio, ref_audio)))
    else:
        assert out["audio_condition_lengths"] == [37] and torch.equal(out["audio_condition"], tail_audio)
    (rows, values, groups), audio_pin = out["pins"]
    assert groups == 7 and audio_pin is None and torch.equal(values, _patchify(suffix.video))
    assert torch.equal(rows, torch.arange(75 * _FRAME_ROWS, 82 * _FRAME_ROWS))
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=5,
        latent_t=82,
        latent_h=LATENT_H,
        latent_w=LATENT_W,
        audio_t=462,
        ref_blocks=refs,
        guide_blocks=out["guide_blocks"],
        temporal_offset=args["temporal_offset"],
    )
    positions = packed["img_position_ids"]
    video = positions[packed["img_pos"]]
    conditions = video[~packed["update_mask"]]
    assert conditions.shape[0] == (7 + 1) * _FRAME_ROWS
    guide = conditions[: 7 * _FRAME_ROWS].reshape(7, _FRAME_ROWS, 3)
    target = video[packed["update_mask"]].reshape(82, _FRAME_ROWS, 3)
    torch.testing.assert_close(guide[..., 0], target[75:, :, 0], rtol=0, atol=1e-9)
    assert torch.equal(guide[..., 1:], target[75:, :, 1:])
    audio = positions[packed["audio_pos"]]
    conditions_audio = audio[~packed["audio_update_mask"]]
    assert conditions_audio.shape[0] == 2 * (37 + (40 if audio_ref else 0))
    target_audio = audio[packed["audio_update_mask"]].reshape(2, 462, 3)
    torch.testing.assert_close(conditions_audio[: 2 * 37].reshape(2, 37, 3), target_audio[:, 425:], rtol=0, atol=1e-9)
    with pytest.raises(RuntimeError, match="requires the frame-0 continuation guide first"):
        suffix_window_args(seam, args, suffix)


def test_tail_guide_positions_match_the_target_rows():
    head = {"kind": "video_audio", "frame_index": 0, "ref_audio_t": 37, "latent_t": 7, "latent_h": 4, "latent_w": 6}
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=5,
        latent_t=82,
        latent_h=4,
        latent_w=6,
        audio_t=462,
        ref_blocks=[],
        guide_blocks=[head, {**head, "frame_index": 255}],
        temporal_offset=0.0,
    )
    rows = 2 * 3
    positions = packed["img_position_ids"]
    video = positions[packed["img_pos"]]
    guides = video[~packed["update_mask"]].reshape(2, 7, rows, 3)
    target = video[packed["update_mask"]].reshape(82, rows, 3)
    for guide, latents in ((guides[0], target[:7]), (guides[1], target[75:])):
        torch.testing.assert_close(guide[..., 0], latents[..., 0], rtol=0, atol=1e-9)
        assert torch.equal(guide[..., 1:], latents[..., 1:])
    audio = positions[packed["audio_pos"]]
    guide_audio = audio[~packed["audio_update_mask"]].reshape(2, 2, 37, 3)
    target_audio = audio[packed["audio_update_mask"]].reshape(2, 462, 3)
    torch.testing.assert_close(guide_audio[0], target_audio[:, :37], rtol=0, atol=1e-9)
    torch.testing.assert_close(guide_audio[1], target_audio[:, 425:], rtol=0, atol=1e-9)


def test_tail_guide_positions_with_refs_and_offset():
    shape = {"latent_t": 7, "latent_h": LATENT_H, "latent_w": LATENT_W}
    head = {"kind": "video_audio", "frame_index": 0, "ref_audio_t": 37, **shape}
    refs = [
        {"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W},
        {"kind": "audio", "ref_audio_t": 40},
        {"kind": "video_audio", "ref_audio_t": 37, **shape},
    ]
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=5,
        latent_t=82,
        latent_h=LATENT_H,
        latent_w=LATENT_W,
        audio_t=462,
        ref_blocks=refs,
        guide_blocks=[head, {**head, "frame_index": 255}],
        temporal_offset=425.0,
    )
    positions = packed["img_position_ids"]
    video = positions[packed["img_pos"]]
    conditions = video[~packed["update_mask"]]
    assert conditions.shape[0] == (7 + 7 + 1 + 7) * _FRAME_ROWS
    guides = conditions[: 14 * _FRAME_ROWS].reshape(2, 7, _FRAME_ROWS, 3)
    target = video[packed["update_mask"]].reshape(82, _FRAME_ROWS, 3)
    for guide, latents in ((guides[0], target[:7]), (guides[1], target[75:])):
        torch.testing.assert_close(guide[..., 0], latents[..., 0], rtol=0, atol=1e-9)
        assert torch.equal(guide[..., 1:], latents[..., 1:])
    audio = positions[packed["audio_pos"]]
    conditions_audio = audio[~packed["audio_update_mask"]]
    assert conditions_audio.shape[0] == 2 * (37 + 37 + 40 + 37)
    guide_audio = conditions_audio[: 4 * 37].reshape(2, 2, 37, 3)
    target_audio = audio[packed["audio_update_mask"]].reshape(2, 462, 3)
    torch.testing.assert_close(guide_audio[0], target_audio[:, :37], rtol=0, atol=1e-9)
    torch.testing.assert_close(guide_audio[1], target_audio[:, 425:], rtol=0, atol=1e-9)
    assert float(target_audio[0, 0, 0]) >= 5 + 1 + 40 + 37 + 425.0


_REF_AUDIO_T = 40


def _ref_conditioning(frames):
    generator = torch.Generator().manual_seed(frames)
    shape = (7, LATENT_H, LATENT_W)
    return _conditioning(
        "ref2va",
        frames,
        ref_blocks=(
            {"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W},
            {"kind": "audio", "ref_audio_t": _REF_AUDIO_T},
            {"kind": "video_audio", "ref_audio_t": 37, "latent_t": 7, "latent_h": LATENT_H, "latent_w": LATENT_W},
        ),
        visual_condition=torch.randn(8 * _FRAME_ROWS, 96, generator=generator),
        visual_condition_shapes=((1, LATENT_H, LATENT_W), shape),
        audio_condition=torch.randn(2 * (_REF_AUDIO_T + 37), 32, generator=generator),
        audio_condition_lengths=(_REF_AUDIO_T, 37),
    )


@pytest.mark.parametrize("head_pin", ["video", "all"])
@pytest.mark.parametrize("frames,new", [(277, 255), (124, 102)])
def test_forward_ref2va_regen_with_refs(head_pin, frames, new):
    pipeline, calls, _ = _pipeline()
    pipeline._pika_spec = _spec("ref2va")
    conditioning = _ref_conditioning(frames)

    def hop(key, parent, **tail):
        extra = {"latent_cache_key": key, "continue_from": parent, "h3_seam": {"pin": head_pin, **tail}}
        return _run(pipeline, conditioning, extra)

    _run(pipeline, conditioning, {"latent_cache_key": "h0"})
    hop("h1", "h0")
    hop("h2", "h1")
    hop("h1b", "h0", tail_from="h2")
    cache = pipeline._latent_clip_cache
    h0, h2, h1b = (cache.get(key) for key in ("h0", "h2", "h1b"))
    call = calls[3]
    head_audio_t = 36 if head_pin == "all" else 37
    shape = (7, LATENT_H, LATENT_W)
    assert [(block["frame_index"], block["ref_audio_t"]) for block in call["guide_blocks"]] == [
        (0, head_audio_t),
        (new, 37),
    ]
    assert call["visual_condition_shapes"] == [shape, shape, (1, LATENT_H, LATENT_W), shape]
    assert call["audio_condition_lengths"] == [head_audio_t, 37, _REF_AUDIO_T, 37]
    assert call["ref_blocks"] == list(conditioning.ref_blocks)
    assert torch.equal(call["visual_condition"][7 * _FRAME_ROWS : 14 * _FRAME_ROWS], _patchify(h2.video[:, :, :7]))
    assert torch.equal(call["visual_condition"][14 * _FRAME_ROWS :], conditioning.visual_condition)
    split = 2 * head_audio_t
    assert torch.equal(call["audio_condition"][split : split + 74], minimax_h3_pack_audio_latent(h2.audio[..., :37]))
    assert torch.equal(call["audio_condition"][split + 74 :], conditioning.audio_condition)
    assert call["pins"][0][2] == 14 and (call["pins"][1] is None) == (head_pin == "video")
    assert (h1b.start_frame, h1b.num_frames, h2.start_frame) == (new, frames, 2 * new)
    assert torch.equal(h1b.video[:, :, -7:], h2.video[:, :, :7]) and torch.equal(
        h1b.audio[..., -37:], h2.audio[..., :37]
    )
    assert torch.equal(h1b.video[:, :, :7], h0.video[:, :, -7:])

    hop("h2b", "h1b")
    for key in ("visual_condition", "audio_condition"):
        assert torch.equal(calls[4][key], calls[2][key])
    (rows, values, groups), audio_pin = calls[4]["pins"]
    (old_rows, old_values, old_groups), old_audio_pin = calls[2]["pins"]
    assert torch.equal(rows, old_rows) and torch.equal(values, old_values) and groups == old_groups == 7
    if head_pin == "video":
        assert audio_pin is None and old_audio_pin is None
    else:
        assert all(torch.equal(a, b) for a, b in zip(audio_pin[:2], old_audio_pin[:2], strict=True))


def _renoise_windows(seam, prefix, audio_t, suffix=None):
    spec = _spec()
    model = _MaskedModel()
    pipeline = _step_pipeline(model)
    pipeline.progress_bar = lambda total: contextlib.nullcontext(SimpleNamespace(update=lambda: None))
    generator = torch.Generator().manual_seed(1)
    kwargs = _kwargs(
        124,
        task="ref2va",
        text_embeddings=torch.randn(3, 8, generator=generator),
        text_tags=torch.ones(3, dtype=torch.long),
        num_steps=6,
        video_shift=12.0,
        audio_shift=3.0,
        base_schedule=spec.base_schedule,
        visual_condition=torch.randn(_FRAME_ROWS, 96, generator=generator),
        visual_condition_shape=(1, LATENT_H, LATENT_W),
        visual_condition_shapes=[(1, LATENT_H, LATENT_W)],
        audio_condition=None,
        ref_audio_t=None,
        ref_blocks=[{"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W}],
        pika=spec,
        seam=seam,
    )
    kwargs["audio_t"] = audio_t
    outputs = []

    def diffuse(**args):
        outputs.append(pipeline.diffuse(**args))
        return outputs[-1]

    if prefix is None:
        result = diffuse_with_suffix(diffuse, kwargs, suffix=suffix, seam=seam, num_frames=124)
    else:
        result = diffuse_continuation(
            diffuse, kwargs, window_frames=124, overlap_frames=22, prefix=prefix, suffix=suffix
        )
    return result, outputs, model.calls


_ROW_KEYS = ("video_rows", "audio_rows", "update_mask")
_PLAIN_DIGESTS_5C277AE5E = (-157.737317, -49.757177, -671.993819, -106.125111, 18.055567)


def _digest(*tensors):
    """Seeded random projection, so the golden tolerates CPU kernel rounding but not a moved row."""
    flat = torch.cat([tensor.double().flatten() for tensor in tensors])
    weights = torch.randn(flat.numel(), dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    return float(flat @ weights)


def _hop_102():
    plan = _plan(_random_clip(124, 0, 12), 124)
    suffix = _suffix(_random_clip(124, 204, 13), start=102, num_frames=124)
    assert (plan.prefix.start_frame, suffix.frame_index, plan.audio_t, suffix.audio.shape[-1]) == (102, 102, 207, 37)
    return plan, suffix


def test_renoise_holds_head_and_tail_pins():
    plan, suffix = _hop_102()
    seam = SeamOptions(pin="video", clock="window", tail_from="next")
    (video, audio), (sampled,), calls = _renoise_windows(seam, plan.prefix, plan.audio_t, suffix)
    assert len(calls) == 6
    assert torch.equal(sampled[0][:, :, -7:], suffix.video) and torch.equal(sampled[0][:, :, :7], plan.prefix.video)
    assert torch.equal(video[:, :, :7], plan.prefix.video) and torch.equal(video[:, :, -7:], suffix.video)
    assert torch.equal(audio[..., :37], plan.prefix.audio) and torch.equal(audio[..., -37:], suffix.audio)
    for call in calls[1:]:
        assert torch.equal(_condition_rows(call), _condition_rows(calls[0]))
    assert int((~calls[0]["update_mask"]).sum()) == (7 + 7 + 1) * _FRAME_ROWS

    result, (plain,), calls = _renoise_windows(SeamOptions(pin="video", clock="window"), plan.prefix, plan.audio_t)
    assert len(calls) == 6 and not torch.equal(plain[0][:, :, -7:], suffix.video)
    digests = [_digest(*result), _digest(*plain)] + [_digest(*(call[key] for call in calls)) for key in _ROW_KEYS]
    torch.testing.assert_close(
        torch.tensor(digests, dtype=torch.float64),
        torch.tensor(_PLAIN_DIGESTS_5C277AE5E, dtype=torch.float64),
        rtol=0,
        atol=1e-3,
    )


def test_tail_with_trimmed_pin_all_prefix():
    seam = SeamOptions(pin="all", clock="window", tail_from="next")
    prefix, suffix, call, _ = _tail_call(seam)
    assert [block["ref_audio_t"] for block in call["guide_blocks"]] == [36, 37]
    assert call["audio_condition_lengths"] == [36, 37] and call["audio_condition"].shape == (146, 32)
    assert torch.equal(call["audio_condition"][:72], minimax_h3_pack_audio_latent(prefix.audio[..., :36]))
    assert torch.equal(call["audio_condition"][72:], minimax_h3_pack_audio_latent(suffix.audio))

    plan, suffix = _hop_102()
    (video, audio), (sampled,), calls = _renoise_windows(seam, plan.prefix, plan.audio_t, suffix)
    assert len(calls) == 6 and audio.shape[-1] == plan.audio_t == 207
    assert torch.equal(sampled[1][..., :36], plan.prefix.audio[..., :36])
    assert torch.equal(audio[..., :36], plan.prefix.audio[..., :36]) and torch.equal(audio[..., -37:], suffix.audio)
    assert torch.equal(video[:, :, :7], plan.prefix.video) and torch.equal(video[:, :, -7:], suffix.video)
    assert int((~calls[0]["update_mask"]).sum()) == (7 + 7 + 1) * _FRAME_ROWS


def test_renoise_holds_head_free_tail_pins(monkeypatch):
    lines = _seam_lines(monkeypatch)
    suffix = _suffix(_random_clip(124, 102, 16), start=0, num_frames=124)
    seam = SeamOptions(pin="video", diag=True, tail_from="next")
    (video, audio), (sampled,), calls = _renoise_windows(seam, None, _audio_t(124), suffix)
    assert len(calls) == 6 and video.shape[2] == _video_t(124) and audio.shape[-1] == _audio_t(124)
    assert torch.equal(sampled[0][:, :, -7:], suffix.video)
    assert torch.equal(video[:, :, -7:], suffix.video) and torch.equal(audio[..., -37:], suffix.audio)
    assert torch.equal(video[:, :, :-7], sampled[0][:, :, :-7]) and torch.equal(audio[..., :-37], sampled[1][..., :-37])
    for call in calls[1:]:
        assert torch.equal(_condition_rows(call), _condition_rows(calls[0]))
    assert int((~calls[0]["update_mask"]).sum()) == (7 + 1) * _FRAME_ROWS
    (record,) = _records(lines)
    assert (record["start"], record["end"], record["overlap"], record["windows"]) == (0, 124, 0, 1)
    tail = record["tail"]
    assert tail["video_exact"] is True and (tail["from"], tail["frame_index"], tail["audio_latents"]) == (
        "next",
        102,
        [170, 207],
    )
    assert tail["adherence"]["video"] == [0.0] * 7 and len(record["pin_trace"]) == 6


def _arange_diffuse(outputs):
    def diffuse(**kw):
        base = 1e6 * (len(outputs) + 1)
        video = base + torch.arange(24 * kw["latent_t"] * LATENT_H * LATENT_W, dtype=torch.float32)
        audio = base + torch.arange(2 * 32 * kw["audio_t"], dtype=torch.float32)
        outputs.append((video.reshape(1, 24, kw["latent_t"], LATENT_H, LATENT_W), audio.reshape(2, 32, kw["audio_t"])))
        return outputs[-1]

    return diffuse


@pytest.mark.parametrize("mode,offset", [("splice", 0), ("sampled", 0), ("splice", 11)])
def test_tail_audio_output_modes(mode, offset):
    plan = _plan(_random_clip(124, 0, 10), 124)
    suffix = _suffix(_random_clip(124, 204, 11), start=102, num_frames=124, offset=offset)
    seam = SeamOptions(pin="video", tail_from="next", tail_audio=mode, tail_audio_offset=offset)
    kwargs = _kwargs(124, seam=seam)
    kwargs["audio_t"] = plan.audio_t
    outputs: list = []
    video, audio = diffuse_continuation(
        _arange_diffuse(outputs), kwargs, window_frames=124, overlap_frames=22, prefix=plan.prefix, suffix=suffix
    )
    ((sampled_video, sampled_audio),) = outputs
    assert torch.equal(video[:, :, :7], plan.prefix.video) and torch.equal(video[:, :, -7:], suffix.video)
    assert torch.equal(video[:, :, 7:-7], sampled_video[:, :, 7:-7])
    assert torch.equal(audio[..., :37], plan.prefix.audio) and audio.shape[-1] == plan.audio_t == 207
    if mode == "sampled":
        assert torch.equal(audio[..., 37:], sampled_audio[..., 37:])
        return
    kept = 19 if offset else 37
    assert suffix.audio_skip == 37 - kept
    assert torch.equal(audio[..., 37:-kept], sampled_audio[..., 37:-kept])
    assert torch.equal(audio[..., -kept:], suffix.audio[..., 37 - kept :])
    if offset:
        return
    for options, prefix in (
        (dict(kwargs, seam=None), plan.prefix),
        (kwargs, None),
        (dict(kwargs, num_frames=226), plan.prefix),
    ):
        with pytest.raises(OmniClientError, match="requires a single continue_from window"):
            diffuse_continuation(
                _arange_diffuse([]), options, window_frames=124, overlap_frames=22, prefix=prefix, suffix=suffix
            )


def test_forward_regen_caches_the_next_head_and_rechains(monkeypatch):
    pipeline, calls, _ = _pipeline()
    pipeline._pika_spec = _spec("fl2va")

    def hop(key, frames, parent, **tail):
        extra = {
            "latent_cache_key": key,
            "continue_from": parent,
            "h3_seam": {"pin": "video", "clock": "window", **tail},
        }
        return _run(pipeline, _conditioning("t2va", frames), extra)

    _run(pipeline, _conditioning("t2va", 277), {"latent_cache_key": "h0"})
    hop("h1", 277, "h0")
    hop("h2", 226, "h1")
    video, _ = hop("h1b", 277, "h0", tail_from="h2")
    assert video.shape[1] == 255
    cache = pipeline._latent_clip_cache
    h0, h2, h1b = (cache.get(key) for key in ("h0", "h2", "h1b"))
    call = calls[3]
    assert call["seam"].tail_from == "h2" and call["temporal_offset"] == 0.0
    assert [(block["kind"], block["frame_index"]) for block in call["guide_blocks"]] == [
        ("video_audio", 0),
        ("video_audio", 255),
    ]
    assert call["pins"][0][0].numel() == 14 * _FRAME_ROWS and call["pins"][0][2] == 14 and call["pins"][1] is None
    assert (h1b.start_frame, h1b.num_frames, h2.start_frame) == (255, 277, 510)
    assert torch.equal(h1b.video[:, :, -7:], h2.video[:, :, :7]) and torch.equal(
        h1b.audio[..., -37:], h2.audio[..., :37]
    )
    assert torch.equal(h1b.video[:, :, :7], h0.video[:, :, -7:])

    hop("h2b", 226, "h1b")
    for key in ("visual_condition", "audio_condition"):
        assert torch.equal(calls[4][key], calls[2][key])
    (rows, values, groups), audio_pin = calls[4]["pins"]
    (old_rows, old_values, old_groups), old_audio_pin = calls[2]["pins"]
    assert torch.equal(rows, old_rows) and torch.equal(values, old_values) and groups == old_groups == 7
    assert audio_pin is None and old_audio_pin is None

    for frames, tail_from, match in (
        (277, "missing", "no cached latents for h3_seam.tail_from='missing'"),
        (243, "h2", "divisible by 3 for the 40 Hz audio grid, got 221"),
        (226, "h2", "starts at global frame 510, but this window's last 22 frames start at 459"),
    ):
        with pytest.raises(OmniClientError, match=re.escape(match)):
            hop("bad", frames, "h0", tail_from=tail_from)
    monkeypatch.setattr(pipeline, "_resolve_latent_upscale", lambda *args, **kwargs: object())
    with pytest.raises(OmniClientError, match="tail_from does not support latent_upscale"):
        hop("bad", 277, "h0", tail_from="h2")
    assert len(calls) == 5 and cache.get("bad") is None


def _first_hop_chain():
    pipeline, calls, _ = _pipeline()
    pipeline._pika_spec = _spec("ref2va")
    image = torch.randn(_FRAME_ROWS, 96, generator=torch.Generator().manual_seed(17))

    def run(key, frames, **extra):
        conditioning = _conditioning(
            "ref2va",
            frames,
            ref_blocks=({"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W},),
            visual_condition=image,
            visual_condition_shapes=((1, LATENT_H, LATENT_W),),
        )
        return _run(pipeline, conditioning, {"latent_cache_key": key, **extra})

    run("h0", 277)
    run("h1", 277, continue_from="h0", h3_seam={"pin": "video", "clock": "window"})
    return pipeline, calls, image, run


def test_forward_regen_first_hop_with_refs(monkeypatch):
    lines = _seam_lines(monkeypatch)
    pipeline, calls, image, run = _first_hop_chain()
    video, _ = run("h0b", 277, h3_seam={"tail_from": "h1"})
    assert video.shape[1] == 277
    cache = pipeline._latent_clip_cache
    h0, h1, h0b = (cache.get(key) for key in ("h0", "h1", "h0b"))
    call = calls[2]
    shape = {"latent_t": 7, "latent_h": LATENT_H, "latent_w": LATENT_W}
    assert call["guide_blocks"] == [{"kind": "video_audio", "frame_index": 255, "ref_audio_t": 37, **shape}]
    assert call["ref_blocks"] == [{"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W}]
    assert call["visual_condition_shapes"] == [(7, LATENT_H, LATENT_W), (1, LATENT_H, LATENT_W)]
    assert call["audio_condition_lengths"] == [37] and call["temporal_offset"] == 0.0
    assert torch.equal(call["visual_condition"], torch.cat((_patchify(h1.video[:, :, :7]), image)))
    assert torch.equal(call["audio_condition"], minimax_h3_pack_audio_latent(h1.audio[..., :37]))
    assert call["pins"][0][2] == 7 and call["pins"][1] is None
    assert (h0b.start_frame, h0b.num_frames) == (0, 277)
    assert torch.equal(h0b.video[:, :, -7:], h1.video[:, :, :7]) and torch.equal(
        h0b.audio[..., -37:], h1.audio[..., :37]
    )
    assert torch.equal(h0b.video[:, :, -7:], h0.video[:, :, -7:]) and torch.equal(
        h0b.audio[..., -37:], h0.audio[..., -37:]
    )
    assert torch.equal(h0b.video[0, 0, :-7, 0, 0], 300.0 + torch.arange(75, dtype=torch.float32))

    run("h1r", 277, continue_from="h0b", h3_seam={"pin": "video", "clock": "window"})
    for key in ("visual_condition", "audio_condition"):
        assert torch.equal(calls[3][key], calls[1][key])
    assert torch.equal(calls[3]["pins"][0][1], calls[1]["pins"][0][1])
    records = _records(lines)
    assert [record["start"] for record in records] == [255, 0, 255]
    assert records[1]["tail"]["from"] == "h1" and records[1]["tail"]["frame_index"] == 255


def test_head_free_tail_rejects_wrong_geometry():
    pipeline, calls, _, run = _first_hop_chain()
    for frames, tail_from, match in (
        (243, "h1", "divisible by 3 for the 40 Hz audio grid, got 221"),
        (226, "h1", "starts at global frame 255, but this window's last 22 frames start at 204"),
        (277, "missing", "no cached latents for h3_seam.tail_from='missing'"),
    ):
        with pytest.raises(OmniClientError, match=re.escape(match)):
            run("bad", frames, h3_seam={"tail_from": tail_from})
    with pytest.raises(OmniClientError, match="return_overlap requires continue_from"):
        run("bad", 277, h3_seam={"tail_from": "h1", "return_overlap": True})
    assert len(calls) == 2 and pipeline._latent_clip_cache.get("bad") is None


def test_tail_seam_log(monkeypatch):
    lines = _seam_lines(monkeypatch)
    plan, suffix = _hop_102()
    seam = SeamOptions(pin="video", clock="window", diag=True, tail_from="next")
    _renoise_windows(seam, plan.prefix, plan.audio_t, suffix)
    (record,) = _records(lines)
    tail = record["tail"]
    assert tail["video_exact"] is True
    assert {key: tail[key] for key in ("from", "frame_index", "overlap", "audio_latents", "audio_skip")} == {
        "from": "next",
        "frame_index": 102,
        "overlap": 22,
        "audio_latents": [170, 207],
        "audio_skip": 0,
    }
    assert (tail["pin"], tail["guide"], tail["audio"]) == ("video", True, "splice")
    assert tail["adherence"]["video"] == [0.0] * 7 and tail["adherence"]["audio"] > 0
    assert set(tail["entry"]) == {"video_ratio", "audio_ratio"}
    assert all(value >= 0 for value in tail["entry"].values())
    assert len(record["pin_trace"]) == 6 and all(len(entry["video"]) == 14 for entry in record["pin_trace"])
    assert record["adherence"]["video"] == [0.0] * 7

    lines.clear()
    _renoise_windows(SeamOptions(pin="video", clock="window", diag=True), plan.prefix, plan.audio_t)
    (record,) = _records(lines)
    assert "tail" not in record and all(len(entry["video"]) == 7 for entry in record["pin_trace"])

    lines.clear()
    kwargs = _kwargs(124, seam=replace(seam, diag=False))
    kwargs["audio_t"] = plan.audio_t
    diffuse_continuation(
        _arange_diffuse([]), kwargs, window_frames=124, overlap_frames=22, prefix=plan.prefix, suffix=suffix
    )
    (record,) = _records(lines)
    assert record["tail"]["video_exact"] is False and not {"adherence", "entry"} & set(record["tail"])

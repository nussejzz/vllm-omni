# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Non-zero DiT ranks keep broadcast reference videos on the device.

With VAE patch parallelism every DiT rank encodes the reference video.
``_distribute_media_inputs`` used to copy every broadcast tensor back to the
host; the reference video alone is a 384 MB pageable copy on a 124-frame
768x1344 Ref2VA request, re-uploaded by the video VAE right after. uint8
videos now stay where the broadcast wrote them whenever the video VAE
normalizes device frames in place.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MiniMaxH3EncoderMediaInput,
    MiniMaxH3TimelineGuide,
)
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import encode_media

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _BroadcastBuffer(torch.Tensor):
    """Stands in for a tensor the broadcast wrote on the device.

    ``.cpu()`` returns a new plain tensor, as it would for a device tensor,
    so a value the pipeline kept is the buffer object itself.
    """

    def cpu(self, *args, **kwargs):
        return self.as_subclass(torch.Tensor).clone()


class _VideoVAE:
    def __init__(self, prepares_on_device=True):
        self.prepares_on_device = prepares_on_device
        self.queries = 0

    def prepares_video_on_device(self):
        self.queries += 1
        return self.prepares_on_device


def _media(**overrides):
    media = MiniMaxH3EncoderMediaInput(
        task="ref2va",
        height=32,
        width=32,
        num_frames=107,
        latent_t=32,
        audio_t=178,
        images=(torch.full((32, 32, 3), 7, dtype=torch.uint8),),
        videos=(
            torch.arange(4 * 32 * 32 * 3, dtype=torch.int64).remainder(256).to(torch.uint8).view(4, 32, 32, 3),
            torch.full((3, 32, 32, 3), 9, dtype=torch.uint8),
        ),
        video_audios=((torch.ones(48000), 16000), None),
        audios=((torch.zeros(64000), 32000),),
    )
    return replace(media, **overrides)


def _distribute_on_rank(monkeypatch, rank, media, video_vae=None):
    """Run ``_distribute_media_inputs`` as ``rank`` of two; report host copies."""
    tensors = media.to_mm_tensors()
    header = (media.to_metadata(), [value.dtype for value in tensors])
    monkeypatch.setattr(pipeline_module, "_dit_rank_world", lambda: (None, rank, 2))
    monkeypatch.setattr(
        pipeline_module.dist, "broadcast_object_list", lambda values, src, group: values.__setitem__(0, header)
    )
    broadcast: list[torch.Tensor] = []

    def fake_broadcast(tensor, *, dtype, device):
        broadcast.append(tensors[len(broadcast)].clone().as_subclass(_BroadcastBuffer))
        return broadcast[-1]

    monkeypatch.setattr(pipeline_module, "_broadcast_tensor", fake_broadcast)
    model = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.video_vae = video_vae or _VideoVAE()
    result = model._distribute_media_inputs(media if rank == 0 else None)
    if result is media:
        return result, None
    received = result.to_mm_tensors()
    assert len(received) == len(broadcast)
    copied = [value is not buffer for value, buffer in zip(received, broadcast, strict=True)]
    return result, copied


def _assert_same_media(result, media):
    assert result.to_metadata() == media.to_metadata()
    received, expected = result.to_mm_tensors(), media.to_mm_tensors()
    assert len(received) == len(expected)
    for value, reference in zip(received, expected, strict=True):
        assert value.dtype == reference.dtype
        assert torch.equal(value, reference)


def test_nonzero_ranks_keep_reference_videos_on_device(monkeypatch):
    media = _media()
    result, copied = _distribute_on_rank(monkeypatch, 1, media)
    # to_mm_tensors order: image, video, video, embedded audio, standalone audio.
    assert copied == [True, False, False, True, True]
    _assert_same_media(result, media)


def test_only_reference_videos_stay_on_device(monkeypatch):
    # uint8 guide frames follow the audio in to_mm_tensors; the video VAE does
    # not consume them from the broadcast buffer, so they keep the host copy.
    guide = MiniMaxH3TimelineGuide(start=0, frames=torch.full((1, 32, 32, 3), 5, dtype=torch.uint8))
    media = _media(timeline_guides=(guide,))
    result, copied = _distribute_on_rank(monkeypatch, 1, media)
    assert copied == [True, False, False, True, True, True]
    _assert_same_media(result, media)


def test_non_uint8_videos_keep_the_host_copy(monkeypatch):
    # encode_media casts videos to uint8; that cast stays on the host for any
    # other dtype so it cannot differ from the previous path.
    media = _media()
    media = replace(media, videos=(media.videos[0].to(torch.float32), media.videos[1]))
    result, copied = _distribute_on_rank(monkeypatch, 1, media)
    assert copied == [True, True, False, True, True]
    assert result.videos[0].dtype == torch.float32
    _assert_same_media(result, media)


def test_videos_keep_the_host_copy_when_the_vae_cannot_prepare_them_on_device(monkeypatch):
    # Legacy prep or an undiscoverable checkpoint contract: the video VAE
    # would only copy device frames back to the host, so the broadcast does.
    media = _media()
    video_vae = _VideoVAE(prepares_on_device=False)
    result, copied = _distribute_on_rank(monkeypatch, 1, media, video_vae)
    assert copied == [True] * 5
    assert video_vae.queries == 1
    _assert_same_media(result, media)


def test_requests_without_videos_do_not_query_the_vae(monkeypatch):
    media = _media(videos=(), video_audios=())
    video_vae = _VideoVAE()
    result, copied = _distribute_on_rank(monkeypatch, 1, media, video_vae)
    assert copied == [True, True]
    assert video_vae.queries == 0
    _assert_same_media(result, media)


def test_rank0_returns_its_own_media(monkeypatch):
    media = _media()
    video_vae = _VideoVAE()
    result, _ = _distribute_on_rank(monkeypatch, 0, media, video_vae)
    assert result is media
    assert video_vae.queries == 0


def test_video_tensor_slots_select_exactly_the_reference_videos():
    # Locks the to_mm_tensors layout the broadcast relies on: with every other
    # tensor kind present (several of them uint8 as well), the slots are the
    # videos and nothing else.
    media = _media(
        height=64,
        width=64,
        latent_t=4,
        audio_t=8,
        images=(torch.zeros(64, 64, 3, dtype=torch.uint8), torch.ones(64, 64, 3, dtype=torch.uint8)),
        videos=(torch.zeros(4, 64, 64, 3, dtype=torch.uint8), torch.ones(3, 64, 64, 3, dtype=torch.uint8)),
        num_frames=5,
        video_edit=torch.zeros(5, 64, 64, 3, dtype=torch.uint8),
        video_edit_mask=torch.zeros(4, 4, 4),
        audio_edit=(torch.zeros(2, 48000), 48000),
        audio_edit_mask=torch.zeros(2, 8),
        timeline_guides=(
            MiniMaxH3TimelineGuide(start=0, frames=torch.zeros(1, 64, 64, 3, dtype=torch.uint8)),
            MiniMaxH3TimelineGuide(start=2, is_clip=True, audio=(torch.zeros(2, 4800), 48000), audio_limit=1),
        ),
    )
    tensors = media.to_mm_tensors()
    slots = MiniMaxH3EncoderMediaInput.video_tensor_slots(media.to_metadata())
    assert len(slots) == len(media.videos)
    assert all(tensors[index] is video for index, video in zip(slots, media.videos, strict=True))
    others = [value for index, value in enumerate(tensors) if index not in slots]
    assert not any(value is video for value in others for video in media.videos)
    assert not MiniMaxH3EncoderMediaInput.video_tensor_slots(_media(videos=(), video_audios=()).to_metadata())


class _RecordingVideoVAE:
    def __init__(self):
        self.received = []

    def encode_video(self, frames):
        self.received.append(frames)
        return torch.zeros(4, 96), (1, 4, 4)


def test_encode_media_hands_device_videos_to_the_vae_without_a_host_copy():
    resident = torch.empty(4, 32, 32, 3, dtype=torch.uint8, device="meta")
    media = _media(
        images=(),
        videos=(resident, torch.full((3, 32, 32, 3), 9, dtype=torch.uint8)),
        video_audios=(None, None),
        audios=(),
    )
    video_vae = _RecordingVideoVAE()
    assert encode_media(media, video_vae=video_vae, audio_vae=None, emit_conditioning=False) is None
    device_frames, host_frames = video_vae.received
    assert isinstance(device_frames, torch.Tensor) and device_frames.device.type == "meta"
    assert device_frames.dtype == torch.uint8 and device_frames.shape == resident.shape
    assert isinstance(host_frames, np.ndarray) and host_frames.dtype == np.uint8
    assert np.array_equal(host_frames, np.full((3, 32, 32, 3), 9, dtype=np.uint8))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

import vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 as pipeline_module
import vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder as decoder_module
from tests.diffusion.models.minimax_h3.test_minimax_h3_controlnet import _control_request
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.offloader import BoundedAllocatorCache

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_ENV = pipeline_module.MINIMAX_H3_STAGE_CACHE_RELEASE_ENV
_GIB = 1 << 30
_CUDA = torch.device("cuda:1")
_KEEPS_BOUNDED = pytest.mark.parametrize(
    ("memory_gib", "released"), [((58, 54, 40), 0), ((60, 34, 40), 1)], ids=["within-bounds", "26pct-idle"]
)


class _Device:
    def __init__(self, monkeypatch):
        self.memory_gib = (58, 54, 40)
        self.is_cuda = True
        self.integrated = False
        self.fraction = 1.0
        self.released = 0
        platform = pipeline_module.current_omni_platform
        monkeypatch.setattr(platform, "is_cuda", lambda: self.is_cuda)
        monkeypatch.setattr(platform, "is_integrated_gpu", lambda index: self.integrated and index == _CUDA.index)
        monkeypatch.setattr(platform, "empty_cache", self._empty_cache, raising=False)
        monkeypatch.setattr(platform, "get_device_memory", self._device_memory)
        monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _device: self.memory_gib[0] * _GIB)
        monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _device: self.memory_gib[1] * _GIB)
        monkeypatch.setattr(
            torch.cuda, "get_per_process_memory_fraction", lambda device: self.fraction if device == _CUDA else 1.0
        )

    def _empty_cache(self):
        self.released += 1

    def _device_memory(self, _device):
        if self.memory_gib[2] is None:
            raise RuntimeError("no device memory telemetry")
        return self.memory_gib[2] * _GIB, 100 * _GIB


@pytest.fixture
def device(monkeypatch):
    monkeypatch.setenv(_ENV, "bounded")
    return _Device(monkeypatch)


def _policy(target=_CUDA, **fields):
    return pipeline_module._resident_stage_allocator_cache(OmniDiffusionConfig(**fields), target)


def _pipeline(stage_cache, dlo_cache=None):
    pipeline = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    pipeline._dlo_component_cache = dlo_cache
    pipeline._stage_allocator_cache = stage_cache
    return pipeline


def _vae_pipeline(monkeypatch):
    pipeline = _pipeline(_policy())
    pipeline.device = torch.device("cpu")
    pipeline.video_vae = Mock(owns_chunk_output=False, decode_dtype=torch.float32)
    pipeline.video_vae.is_distributed_enabled.return_value = False
    pipeline.video_vae.decode_latent.return_value = torch.zeros(1, 3, 1, 2, 2)
    pipeline.audio_vae = Mock()
    pipeline.audio_vae.decode_latent.return_value = torch.zeros(1, 1, 8)
    pipeline._component_on_device = lambda component: nullcontext()
    pipeline._offload_model_cpu_stage_output = lambda tensor: tensor
    monkeypatch.setattr(
        pipeline_module.current_omni_platform, "create_autocast_context", lambda **kwargs: nullcontext()
    )
    return pipeline


def _decoder(monkeypatch, tmp_path):
    monkeypatch.setattr(decoder_module, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(decoder_module, "resolve_minimax_h3_decoder_model_path", lambda *_args: str(tmp_path))
    monkeypatch.setattr(decoder_module, "resolve_h3_lightvae_decoder_path", lambda _config: None)
    monkeypatch.setattr(decoder_module, "MiniMaxH3VideoVAE", lambda *_args, **_kwargs: torch.nn.Identity())
    monkeypatch.setattr(decoder_module, "MiniMaxH3AudioVAE", lambda *_args, **_kwargs: torch.nn.Identity())
    od_config = OmniDiffusionConfig(model=str(tmp_path), task_type="ref2va")
    return decoder_module.MiniMaxH3DecoderPipeline(od_config=od_config)


@pytest.mark.parametrize(
    ("memory_gib", "released"),
    [
        pytest.param((58, 54, 40), 0, id="within-bounds"),
        pytest.param((75, 50, 25), 0, id="at-bounds"),
        pytest.param((60, 34, 40), 1, id="26pct-idle"),
        pytest.param((70, 66, 24), 1, id="24pct-free"),
        pytest.param((58, 54, None), 1, id="no-telemetry"),
    ],
)
def test_resident_stage_cache_releases_past_bounds(device, memory_gib, released):
    device.memory_gib = memory_gib
    _pipeline(_policy())._release_stage_cache()
    assert device.released == released


def test_component_cache_release_stays_forced(device):
    _pipeline(_policy(), BoundedAllocatorCache(_CUDA))._release_stage_cache()
    assert device.released == 1


@pytest.mark.parametrize(("fraction", "released"), [(1.0, 0), (0.99, 1)], ids=["uncapped", "capped"])
def test_capped_process_keeps_forced_release(device, fraction, released):
    pipeline = _pipeline(_policy())
    device.fraction = fraction
    pipeline._release_stage_cache()
    assert device.released == released


@pytest.mark.parametrize(("mode", "resident"), [(None, False), ("", False), (" Bounded ", True), ("FORCE", False)])
def test_release_mode(monkeypatch, device, mode, resident):
    if mode is None:
        monkeypatch.delenv(_ENV)
    else:
        monkeypatch.setenv(_ENV, mode)
    cache = _policy()
    assert (cache.device == _CUDA) if resident else (cache is None)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"enable_cpu_offload": True}, id="offload"),
        pytest.param({"diffusion_offload_config": {"mode": "layer", "components": ["text_encoder"]}}, id="te-offload"),
        pytest.param({"parallel_config": DiffusionParallelConfig(use_hsdp=True, hsdp_shard_size=1)}, id="hsdp"),
        pytest.param({"additional_config": {"minimax_h3_file_backed_offload": True}}, id="file-backed"),
    ],
)
def test_resident_policy_declines_offload_and_hsdp(device, fields):
    assert _policy(**fields) is None


@pytest.mark.parametrize(
    ("is_cuda", "integrated", "target"),
    [
        pytest.param(True, True, _CUDA, id="integrated"),
        pytest.param(False, False, _CUDA, id="non-cuda-platform"),
        pytest.param(True, False, torch.device("cpu"), id="cpu-device"),
    ],
)
def test_resident_policy_declines_off_discrete_cuda(device, is_cuda, integrated, target):
    device.is_cuda, device.integrated = is_cuda, integrated
    assert _policy(target) is None


@pytest.mark.parametrize("fields", [{}, {"enable_cpu_offload": True}], ids=["resident", "offload"])
def test_resident_policy_rejects_unknown_mode(monkeypatch, device, fields):
    monkeypatch.setenv(_ENV, "forced")
    with pytest.raises(ValueError, match=_ENV):
        _policy(**fields)


@pytest.mark.parametrize("force", [False, True])
def test_decoder_stage_keeps_forced_release(monkeypatch, device, tmp_path, force):
    _decoder(monkeypatch, tmp_path)._release_stage_cache(force=force)
    assert device.released == 1


@pytest.mark.parametrize("fail_decode", [False, True], ids=["success", "failure"])
def test_mp4_request_end_forces_release(monkeypatch, device, fail_decode):
    pipeline = _vae_pipeline(monkeypatch)

    def decode(video_vae, latent, **kwargs):
        if fail_decode:
            raise RuntimeError("decode failed")
        return [b"mp4"]

    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session", Mock())
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.decode_to_mp4", decode)
    with pytest.raises(RuntimeError, match="decode failed") if fail_decode else nullcontext():
        pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=2, width=2)
    assert device.released == 1


@pytest.mark.parametrize("num_outputs", [1, 2])
def test_forward_request_end_forces_release(monkeypatch, device, num_outputs):
    pipeline = _vae_pipeline(monkeypatch)
    pipeline.od_config = SimpleNamespace()
    pipeline.load_vae_decoder = True
    context = {"num_outputs": num_outputs, "seed": 41, "height": 2, "width": 2, "preencode_mp4": False}
    pipeline._prepare_request_inputs = lambda *args: context
    pipeline._denoise_kwargs = lambda context: {}
    released_at_diffuse = []

    def diffuse(**kwargs):
        released_at_diffuse.append(device.released)
        return torch.zeros(1), torch.zeros(1)

    pipeline.diffuse = diffuse
    pipeline.decode = lambda *args, **kwargs: (torch.zeros(1, 3, 1, 2, 2), torch.zeros(1, 8))
    pipeline.forward(SimpleNamespace(prompts=["prompt"], sampling_params=SimpleNamespace()))
    assert released_at_diffuse == [0] * num_outputs
    assert device.released == 1


def test_post_decode_request_end_forces_release(monkeypatch, device):
    pipeline = _vae_pipeline(monkeypatch)
    pipeline.od_config = SimpleNamespace()
    pipeline.load_vae_decoder = True
    pipeline._unpack_denoised_rows = lambda *args, **kwargs: (torch.zeros(1), torch.zeros(1))
    pipeline.decode = lambda *args, **kwargs: (torch.zeros(1, 3, 1, 2, 2), torch.zeros(1, 8))
    shape = {"latent_t": 1, "latent_h": 1, "latent_w": 1, "audio_t": 1, "height": 2, "width": 2}
    extra = {
        pipeline_module._STEP_BRANCH: None,
        pipeline_module._STEP_AUDIO_ROWS: None,
        pipeline_module._STEP_SHAPE: shape,
    }
    pipeline.post_decode(SimpleNamespace(latents=None, extra=extra))
    assert device.released == 1


@_KEEPS_BOUNDED
def test_decode_entry_keeps_bounded_release(monkeypatch, device, memory_gib, released):
    device.memory_gib = memory_gib
    _vae_pipeline(monkeypatch).decode(torch.zeros(1), torch.zeros(1), height=2, width=2)
    assert device.released == released


@_KEEPS_BOUNDED
def test_keyframe_encode_keeps_bounded_release(monkeypatch, device, memory_gib, released):
    device.memory_gib = memory_gib
    pipeline = _vae_pipeline(monkeypatch)
    pipeline.video_vae.encode_image.return_value = torch.zeros(1, 4)
    pipeline._encode_visual_conditions([Image.new("RGB", (16, 16))], None, video_count=0)
    assert device.released == released


@_KEEPS_BOUNDED
def test_control_encode_keeps_bounded_release(monkeypatch, device, memory_gib, released):
    device.memory_gib = memory_gib
    _, pipeline, conditioning, sampling, media, _ = _control_request(monkeypatch)
    del pipeline._release_stage_cache
    pipeline._dlo_component_cache = None
    pipeline._stage_allocator_cache = _policy()
    pipeline._prepare_encoder_conditioning_inputs(conditioning, sampling, control_media=media)
    assert device.released == released

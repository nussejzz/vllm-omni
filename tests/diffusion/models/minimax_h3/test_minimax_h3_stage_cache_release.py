# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for the MiniMax-H3 stage-boundary allocator-cache policy.

``_release_stage_cache`` forces the DLO component cache's release. Without
one, a fully resident pipeline on a discrete CUDA device releases only past
its bounds (more than 25% of capacity idle, or less than 25% physically
free); every other setup (the decoder-only stage, any offload strategy, HSDP,
an integrated device, another platform, or
``VLLM_OMNI_H3_STAGE_CACHE_RELEASE=force``) releases at every boundary.
"""

import sys

import pytest
import torch

import vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 as pipeline_module
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline
from vllm_omni.diffusion.offloader import BoundedAllocatorCache

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_RELEASE_ENV = pipeline_module.MINIMAX_H3_STAGE_CACHE_RELEASE_ENV
_GIB = 1 << 30
# The 8xH200 USP8 decode boundary, scaled to the 100 GiB test device: ~4% of
# capacity idle, ~40% physically free.
_WITHIN_BOUNDS = (58, 54, 40)


class _RecordingCache:
    def __init__(self):
        self.calls = []

    def release_if_needed(self, *, force=False):
        self.calls.append(force)
        return True


class _Allocator:
    """Device telemetry the bounded policy reads, on a 100 GiB device."""

    def __init__(self, monkeypatch):
        self.reserved = self.allocated = 0
        self.free = 100 * _GIB
        self.queried = []
        self.released = 0
        platform = pipeline_module.current_omni_platform
        monkeypatch.setattr(platform, "empty_cache", self._empty_cache, raising=False)
        monkeypatch.setattr(platform, "get_device_memory", self._device_memory)
        monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _device: self.reserved)
        monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _device: self.allocated)

    def set_gib(self, reserved, allocated, free):
        self.reserved, self.allocated, self.free = reserved * _GIB, allocated * _GIB, free * _GIB

    def _empty_cache(self):
        self.released += 1

    def _device_memory(self, device):
        self.queried.append(device)
        return self.free, 100 * _GIB


@pytest.fixture
def allocator(monkeypatch):
    monkeypatch.delenv(_RELEASE_ENV, raising=False)
    return _Allocator(monkeypatch)


def _pipeline(stage_cache=None):
    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline._dlo_component_cache = None
    pipeline._stage_allocator_cache = stage_cache
    return pipeline


def _resident_cache():
    return BoundedAllocatorCache(
        torch.device("cpu"), min_free_fraction=pipeline_module._RESIDENT_STAGE_MIN_FREE_FRACTION
    )


def _resident_pipeline():
    return _pipeline(_resident_cache())


@pytest.mark.parametrize("with_stage_cache", [False, True], ids=["no-stage", "stage"])
def test_component_cache_release_is_forced(allocator, with_stage_cache):
    allocator.set_gib(*_WITHIN_BOUNDS)
    pipeline = _pipeline(_resident_cache() if with_stage_cache else None)
    cache = _RecordingCache()
    pipeline._dlo_component_cache = cache
    pipeline._release_stage_cache()
    assert cache.calls == [True]
    assert allocator.released == 0
    assert not allocator.queried


def test_resident_stage_cache_keeps_idle_pages_within_bounds(allocator):
    allocator.set_gib(*_WITHIN_BOUNDS)
    pipeline = _resident_pipeline()
    pipeline._release_stage_cache()
    pipeline._release_stage_cache()
    assert allocator.released == 0
    assert allocator.queried == [torch.device("cpu")] * 2


def test_resident_stage_cache_bounds_are_inclusive(allocator):
    allocator.set_gib(75, 50, 25)  # exactly 25% of capacity idle and 25% free
    _resident_pipeline()._release_stage_cache()
    assert allocator.released == 0


@pytest.mark.parametrize(
    ("reserved", "allocated", "free"),
    [
        pytest.param(60, 34, 40, id="26pct-idle"),
        # Near device capacity: the DLO component cache's 5% free bound would
        # still retain here, the resident policy releases.
        pytest.param(70, 66, 24, id="24pct-free"),
        pytest.param(90, 86, 4, id="4pct-free"),
    ],
)
def test_resident_stage_cache_releases_past_bounds(allocator, reserved, allocated, free):
    allocator.set_gib(reserved, allocated, free)
    _resident_pipeline()._release_stage_cache()
    assert allocator.released == 1


def test_resident_stage_cache_without_telemetry_releases(monkeypatch, allocator):
    def unavailable(_device):
        raise RuntimeError("no device memory telemetry")

    monkeypatch.setattr(pipeline_module.current_omni_platform, "get_device_memory", unavailable)
    allocator.set_gib(*_WITHIN_BOUNDS)
    _resident_pipeline()._release_stage_cache()
    assert allocator.released == 1


def _decoder(monkeypatch, tmp_path):
    decoder_module = sys.modules[MiniMaxH3DecoderPipeline.__module__]
    monkeypatch.setattr(decoder_module, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(decoder_module, "resolve_minimax_h3_decoder_model_path", lambda *_args: str(tmp_path))
    monkeypatch.setattr(decoder_module, "resolve_h3_lightvae_decoder_path", lambda _config: None)
    monkeypatch.setattr(decoder_module, "MiniMaxH3VideoVAE", lambda *_args, **_kwargs: torch.nn.Identity())
    monkeypatch.setattr(decoder_module, "MiniMaxH3AudioVAE", lambda *_args, **_kwargs: torch.nn.Identity())
    return MiniMaxH3DecoderPipeline(od_config=OmniDiffusionConfig(model=str(tmp_path), task_type="ref2va"))


def test_decoder_stage_keeps_forced_release(monkeypatch, allocator, tmp_path):
    decoder = _decoder(monkeypatch, tmp_path)
    assert decoder._stage_allocator_cache is None
    allocator.set_gib(*_WITHIN_BOUNDS)
    decoder._release_stage_cache()
    decoder._release_stage_cache()
    assert allocator.released == 2
    assert not allocator.queried


def test_decoder_stage_rejects_unknown_mode(monkeypatch, tmp_path):
    monkeypatch.setenv(_RELEASE_ENV, "Force")
    with pytest.raises(ValueError, match=_RELEASE_ENV):
        _decoder(monkeypatch, tmp_path)


class _CudaDevice:
    """A discrete or integrated CUDA device as the resident policy sees it."""

    def __init__(self, monkeypatch, *, is_cuda=True, integrated=False):
        self.integrated = integrated
        self.queried = []
        platform = pipeline_module.current_omni_platform
        monkeypatch.setattr(platform, "is_cuda", lambda: is_cuda)
        monkeypatch.setattr(platform, "is_integrated_gpu", self._is_integrated_gpu)

    def _is_integrated_gpu(self, device_id=0):
        self.queried.append(device_id)
        return self.integrated


_CUDA = torch.device("cuda:0")


@pytest.mark.parametrize("mode", [None, "", "bounded", " bounded "])
def test_resident_policy_on_discrete_cuda_device(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv(_RELEASE_ENV, raising=False)
    else:
        monkeypatch.setenv(_RELEASE_ENV, mode)
    device = _CudaDevice(monkeypatch)
    cache = pipeline_module._resident_stage_allocator_cache(OmniDiffusionConfig(), _CUDA)
    assert isinstance(cache, BoundedAllocatorCache)
    assert cache.device == _CUDA
    assert (cache.max_cached_fraction, cache.min_free_fraction) == (0.25, 0.25)
    assert device.queried == [_CUDA.index]


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"enable_cpu_offload": True}, id="model-offload"),
        pytest.param({"enable_layerwise_offload": True}, id="layerwise-offload"),
        pytest.param({"enable_distributed_layerwise_offload": True}, id="dlo"),
        pytest.param(
            {"diffusion_offload_config": {"mode": "module", "components": ["dit"]}}, id="public-module-offload"
        ),
        pytest.param(
            {"diffusion_offload_config": {"mode": "layer", "components": ["text_encoder"]}},
            id="public-text-encoder-layer-offload",
        ),
    ],
)
def test_resident_policy_keeps_forced_release_for_offload(monkeypatch, fields):
    monkeypatch.delenv(_RELEASE_ENV, raising=False)
    _CudaDevice(monkeypatch)
    assert pipeline_module._resident_stage_allocator_cache(OmniDiffusionConfig(**fields), _CUDA) is None


def test_resident_policy_keeps_forced_release_for_hsdp(monkeypatch):
    monkeypatch.delenv(_RELEASE_ENV, raising=False)
    _CudaDevice(monkeypatch)
    od_config = OmniDiffusionConfig(parallel_config=DiffusionParallelConfig(use_hsdp=True, hsdp_shard_size=1))
    assert pipeline_module._resident_stage_allocator_cache(od_config, _CUDA) is None


@pytest.mark.parametrize(
    ("device", "is_cuda", "integrated"),
    [
        pytest.param(_CUDA, True, True, id="integrated-cuda"),
        pytest.param(_CUDA, False, False, id="non-cuda-platform"),
        pytest.param(torch.device("xpu:0"), False, False, id="xpu"),
        pytest.param(torch.device("cpu"), True, False, id="cpu"),
    ],
)
def test_resident_policy_keeps_forced_release_off_discrete_cuda(monkeypatch, device, is_cuda, integrated):
    monkeypatch.delenv(_RELEASE_ENV, raising=False)
    _CudaDevice(monkeypatch, is_cuda=is_cuda, integrated=integrated)
    assert pipeline_module._resident_stage_allocator_cache(OmniDiffusionConfig(), device) is None


def test_resident_policy_force_mode_restores_forced_release(monkeypatch):
    monkeypatch.setenv(_RELEASE_ENV, "force")
    device = _CudaDevice(monkeypatch)
    assert pipeline_module._resident_stage_allocator_cache(OmniDiffusionConfig(), _CUDA) is None
    assert not device.queried


@pytest.mark.parametrize("raw", ["Force", "always", "0", "off"])
@pytest.mark.parametrize(
    "fields", [pytest.param({}, id="resident"), pytest.param({"enable_cpu_offload": True}, id="offload")]
)
def test_resident_policy_rejects_unknown_mode(monkeypatch, raw, fields):
    od_config = OmniDiffusionConfig(**fields)
    monkeypatch.setenv(_RELEASE_ENV, raw)
    _CudaDevice(monkeypatch)
    with pytest.raises(ValueError, match=_RELEASE_ENV):
        pipeline_module._resident_stage_allocator_cache(od_config, _CUDA)

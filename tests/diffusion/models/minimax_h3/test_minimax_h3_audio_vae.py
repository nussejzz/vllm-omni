# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch
import torch.nn as nn

import vllm_omni.diffusion.models.minimax_h3.vae as h3_vae
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE, _AudioVAEDeterminismContext

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _graph_executor_optimize() -> bool:
    return torch._C._get_graph_executor_optimize()


class _RecordingDecoder:
    def __init__(self) -> None:
        self.optimize_during_decode: list[bool] = []

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        self.optimize_during_decode.append(_graph_executor_optimize())
        return torch.zeros(latent.shape[0], 1, 8)


def _bare_audio_vae(remote) -> MiniMaxH3AudioVAE:
    vae = MiniMaxH3AudioVAE.__new__(MiniMaxH3AudioVAE)
    nn.Module.__init__(vae)
    vae.config_dict = {"latent_channels": 2, "latents_mean": [0.0, 0.0], "latents_std": [1.0, 1.0]}
    vae.remote = remote
    return vae


def test_audio_vae_decode_runs_torchscript_without_executor_optimization():
    vae = _bare_audio_vae(_RecordingDecoder())
    before = _graph_executor_optimize()

    for _ in range(2):
        waveform = vae.decode_latent(torch.zeros(2, 2, 4))

    assert vae.remote.optimize_during_decode == [False, False]
    assert _graph_executor_optimize() == before
    assert tuple(waveform.shape) == (1, 2, 8)


def test_audio_vae_determinism_context_disables_and_restores_executor_optimization():
    before = _graph_executor_optimize()

    with _AudioVAEDeterminismContext():
        assert _graph_executor_optimize() is False

    assert _graph_executor_optimize() == before


class UpSample1d(nn.Module):
    """Stand-in with the checkpoint BigVGAN ``UpSample1d`` attributes and forward."""

    def __init__(self, ratio: int = 2, kernel_size: int | None = None, seed: int = 7) -> None:
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (self.kernel_size - self.stride) // 2
        self.pad_right = self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2
        filter_ = torch.randn(1, 1, self.kernel_size, generator=torch.Generator().manual_seed(seed))
        self.register_buffer("filter", filter_)

    def forward(self, x):
        _, channels, _ = x.shape
        x = nn.functional.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * nn.functional.conv_transpose1d(
            x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels
        )
        return x[..., self.pad_left : -self.pad_right]


def _is_polyphase(module: nn.Module) -> bool:
    return "forward" in module.__dict__


@pytest.mark.parametrize(("ratio", "kernel_size"), [(2, None), (2, 12), (3, 12), (2, 4), (4, 8)])
@pytest.mark.parametrize(("channels", "length"), [(1, 5), (8, 97), (16, 300)])
def test_polyphase_upsample_matches_transposed_conv_in_float64(ratio, kernel_size, channels, length):
    module = UpSample1d(ratio, kernel_size).double()
    x = torch.randn(2, channels, length, dtype=torch.float64, generator=torch.Generator().manual_seed(length))

    expected = module.forward(x)
    actual = h3_vae._polyphase_upsample1d_forward(module, x)

    assert actual.shape == expected.shape == (2, channels, ratio * length)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("channels", [8, 16, 512])
def test_polyphase_upsample_float32_stays_at_transposed_conv_accuracy(channels):
    module = UpSample1d()
    x = torch.randn(2, channels, 257, generator=torch.Generator().manual_seed(channels))
    exact = module.double().forward(x.double())
    module.float()

    transposed_error = (module.forward(x).double() - exact).abs().max()
    polyphase_error = (h3_vae._polyphase_upsample1d_forward(module, x).double() - exact).abs().max()

    assert polyphase_error <= max(2 * transposed_error, 1e-6)


def test_polyphase_upsample_runs_no_transposed_convolution(monkeypatch):
    module = UpSample1d()
    x = torch.randn(1, 4, 33)
    expected = module(x)

    def _forbidden(*args, **kwargs):
        raise AssertionError("polyphase upsampling must not call conv_transpose1d")

    monkeypatch.setattr(torch.nn.functional, "conv_transpose1d", _forbidden)
    torch.testing.assert_close(h3_vae._polyphase_upsample1d_forward(module, x), expected, rtol=1e-5, atol=1e-6)


def test_polyphase_weight_cache_tracks_channels_and_dtype():
    module = UpSample1d()
    state_keys = set(module.state_dict())

    for channels, dtype in ((4, torch.float32), (4, torch.float32), (8, torch.float32), (8, torch.float64)):
        x = torch.randn(1, channels, 21, dtype=dtype)
        torch.testing.assert_close(
            h3_vae._polyphase_upsample1d_forward(module, x),
            UpSample1d.forward(module.to(dtype), x),
            rtol=1e-5,
            atol=1e-6,
        )
        key, weight = module.__dict__["_polyphase_weight"]
        assert key == (channels, x.device, dtype)
        assert tuple(weight.shape) == (channels * module.ratio, 1, module.kernel_size // module.ratio)
        assert weight.dtype == dtype

    assert set(module.state_dict()) == state_keys


def test_install_switches_only_supported_upsamplers():
    supported = UpSample1d()
    odd_stride = UpSample1d()
    odd_stride.stride = 1
    odd_kernel = UpSample1d(2, 12)
    odd_kernel.filter = torch.randn(1, 1, 11)
    conv = nn.Conv1d(2, 2, 3)
    remote = nn.Sequential(supported, nn.Sequential(odd_stride, odd_kernel), conv)
    x = torch.randn(1, 4, 50)
    before = supported(x)

    assert h3_vae._install_polyphase_upsample(remote) == (1, 3)
    assert _is_polyphase(supported)
    assert not _is_polyphase(odd_stride)
    assert not _is_polyphase(odd_kernel)
    assert not _is_polyphase(conv)
    torch.testing.assert_close(supported(x), before, rtol=1e-5, atol=1e-6)


def test_install_is_repeatable():
    module = UpSample1d()
    remote = nn.Sequential(module)
    x = torch.randn(1, 3, 40)
    before = module(x)

    assert h3_vae._install_polyphase_upsample(remote) == (1, 1)
    assert h3_vae._install_polyphase_upsample(remote) == (1, 1)
    torch.testing.assert_close(module(x), before, rtol=1e-5, atol=1e-6)


def test_install_keeps_checkpoint_forward_when_self_check_mismatches(monkeypatch):
    module = UpSample1d()
    monkeypatch.setattr(h3_vae, "_polyphase_upsample1d_forward", lambda self, x: UpSample1d.forward(self, x) + 1e-6)

    assert h3_vae._install_polyphase_upsample(nn.Sequential(module)) == (0, 1)
    assert not _is_polyphase(module)


def test_install_keeps_checkpoint_forward_when_self_check_raises(monkeypatch):
    def _raise(self, x):
        raise RuntimeError("injected")

    module = UpSample1d()
    monkeypatch.setattr(h3_vae, "_polyphase_upsample1d_forward", _raise)
    assert h3_vae._install_polyphase_upsample(nn.Sequential(module)) == (0, 1)
    assert not _is_polyphase(module)

    monkeypatch.undo()
    on_meta = UpSample1d()
    on_meta.filter = torch.empty(1, 1, 12, device="meta")
    assert h3_vae._install_polyphase_upsample(nn.Sequential(on_meta)) == (0, 1)
    assert not _is_polyphase(on_meta)


def test_install_self_check_ignores_default_device():
    # Model construction can run under a non-CPU default device (vLLM loads on the accelerator).
    module = UpSample1d()
    with torch.device("meta"):
        assert h3_vae._install_polyphase_upsample(nn.Sequential(module)) == (1, 1)
    assert _is_polyphase(module)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, True),
        ("", True),
        ("1", True),
        (" true ", True),
        ("ON", True),
        ("0", False),
        ("false", False),
        ("Off", False),
    ],
)
def test_deterministic_audio_decode_switch(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(h3_vae._DETERMINISTIC_AUDIO_DECODE_ENV, raising=False)
    else:
        monkeypatch.setenv(h3_vae._DETERMINISTIC_AUDIO_DECODE_ENV, raw)
    assert h3_vae._deterministic_audio_decode_enabled() is expected


@pytest.mark.parametrize("raw", ["2", "yes", "force"])
def test_deterministic_audio_decode_switch_rejects_unknown_values(monkeypatch, raw):
    monkeypatch.setenv(h3_vae._DETERMINISTIC_AUDIO_DECODE_ENV, raw)
    with pytest.raises(ValueError, match="must be 0 or 1"):
        h3_vae._deterministic_audio_decode_enabled()


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_deterministic_cudnn_context_scopes_only_the_deterministic_flag(monkeypatch, initial, fail):
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", initial)
    others = {name: getattr(torch.backends.cudnn, name) for name in ("enabled", "benchmark", "allow_tf32")}
    try:
        with h3_vae._deterministic_cudnn_context(torch.device("cuda", 0)):
            assert torch.backends.cudnn.deterministic
            assert {name: getattr(torch.backends.cudnn, name) for name in others} == others
            if fail:
                raise RuntimeError("injected")
    except RuntimeError as exc:
        assert fail and str(exc) == "injected"
    assert torch.backends.cudnn.deterministic is initial

    with h3_vae._deterministic_cudnn_context(torch.device("cpu")):
        assert torch.backends.cudnn.deterministic is initial


@pytest.mark.parametrize("enabled", [False, True])
def test_audio_vae_decode_enters_deterministic_context_only_when_enabled(monkeypatch, enabled):
    seen = []

    def fake_context(device):
        seen.append(device)
        return h3_vae.nullcontext()

    monkeypatch.setattr(h3_vae, "_deterministic_cudnn_context", fake_context)
    vae = _bare_audio_vae(_RecordingDecoder())
    vae._deterministic_decode = enabled

    vae.decode_latent(torch.zeros(2, 2, 4))

    assert seen == ([torch.device("cpu")] if enabled else [])
    assert vae.remote.optimize_during_decode == [False]


class _BigVGANLikeDecoder(nn.Module):
    """Upsample, activate and decimate twice, like BigVGAN's ``Activation1d`` stages."""

    def __init__(self) -> None:
        super().__init__()
        self.upsample = nn.ModuleList([UpSample1d(seed=1), UpSample1d(seed=2)])

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        x = latent
        for upsample in self.upsample:
            x = torch.tanh(upsample(x))[..., ::2]
        return x.sum(dim=1, keepdim=True)


def test_audio_vae_decode_with_polyphase_upsamplers_matches_checkpoint_path():
    reference = _bare_audio_vae(_BigVGANLikeDecoder().double())
    patched = _bare_audio_vae(_BigVGANLikeDecoder().double())
    patched._deterministic_decode = True
    assert h3_vae._install_polyphase_upsample(patched.remote) == (2, 2)
    latent = torch.randn(2, 2, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

    torch.testing.assert_close(patched.decode_latent(latent), reference.decode_latent(latent), rtol=0, atol=1e-6)


class _FakeRemote(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.decoder = nn.Sequential(UpSample1d(), nn.Sequential(UpSample1d()))
        for name in ("encoder", "pre_block", "mean_proj"):
            setattr(self.model, name, nn.Identity())


class _NoopStager:
    def __init__(self, module, device, *, pin_memory) -> None:
        self.module = module


@pytest.mark.parametrize(
    ("device_type", "is_cuda", "switch", "mode", "expected"),
    [
        ("cuda", True, None, "full", True),
        ("cuda", True, "1", "decode_only", True),
        ("cuda", True, "0", "full", False),
        ("cuda", True, None, "encode_only", False),
        ("cuda", False, None, "full", False),  # ROCm keeps the checkpoint path
        ("cpu", True, None, "full", False),
    ],
)
def test_audio_vae_constructor_installs_polyphase_only_for_cuda_decode(
    monkeypatch, device_type, is_cuda, switch, mode, expected
):
    remote = _FakeRemote()
    config = {"sample_rate": 32000, "latent_channels": 2, "latents_mean": [0.0, 0.0], "latents_std": [1.0, 1.0]}
    monkeypatch.setattr(h3_vae, "_load_component_config", lambda path: config)
    monkeypatch.setattr(h3_vae, "_check_trust_remote_code", lambda *args: None)
    monkeypatch.setattr(h3_vae, "_load_remote_component", lambda *args, **kwargs: remote)
    monkeypatch.setattr(h3_vae, "_load_audio_vae_encoder", lambda *args, **kwargs: remote)
    monkeypatch.setattr(h3_vae, "PinnedModuleStager", _NoopStager)
    monkeypatch.setattr(h3_vae.current_omni_platform, "is_cuda", lambda: is_cuda)
    if switch is None:
        monkeypatch.delenv(h3_vae._DETERMINISTIC_AUDIO_DECODE_ENV, raising=False)
    else:
        monkeypatch.setenv(h3_vae._DETERMINISTIC_AUDIO_DECODE_ENV, switch)

    vae = MiniMaxH3AudioVAE(
        "unused",
        device=torch.device(device_type, 0) if device_type == "cuda" else torch.device("cpu"),
        load_device=torch.device("cpu"),
        encode_only=mode == "encode_only",
        decode_only=mode == "decode_only",
        trust_remote_code=True,
    )

    assert vae._deterministic_decode is expected
    upsamplers = [module for module in remote.modules() if isinstance(module, UpSample1d)]
    assert [_is_polyphase(module) for module in upsamplers] == [expected, expected]


def test_audio_vae_constructor_rejects_unknown_switch_value(monkeypatch):
    config = {"sample_rate": 32000, "latent_channels": 2, "latents_mean": [0.0, 0.0], "latents_std": [1.0, 1.0]}
    monkeypatch.setattr(h3_vae, "_load_component_config", lambda path: config)
    monkeypatch.setattr(h3_vae, "_check_trust_remote_code", lambda *args: None)
    monkeypatch.setattr(h3_vae, "_load_remote_component", lambda *args, **kwargs: _FakeRemote())
    monkeypatch.setenv(h3_vae._DETERMINISTIC_AUDIO_DECODE_ENV, "yes")

    with pytest.raises(ValueError, match="must be 0 or 1"):
        MiniMaxH3AudioVAE("unused", device=torch.device("cpu"), trust_remote_code=True)

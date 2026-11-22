# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the MiniMax-H3 video VAE encoder fusion installer.

The exact CUDA operator is replaced by a torch reference with the same
contract, so the installed forwards are checked bit for bit against the
checkpoint forwards without an accelerator.
"""

import copy
from types import MethodType
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tests.diffusion.models.minimax_h3.h3_vae_encoder_replica import checkpoint_pad_chain, make_encoder
from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
from vllm_omni.diffusion.models.minimax_h3.ops.vae import encoder as encoder_ops
from vllm_omni.diffusion.models.minimax_h3.ops.vae.dispatch import H3VAEOperatorSet

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _use_operator(monkeypatch, pad_op):
    calls = []

    def recording(source, **pads):
        calls.append(pads)
        return pad_op(source, **pads)

    operators = H3VAEOperatorSet(
        supports=lambda _device: True,
        qk_norm_rope=lambda *_args: None,
        scaled_residual=lambda *_args: None,
        causal_reflect_pad=recording,
    )
    monkeypatch.setattr(encoder_ops, "resolve_h3_vae_operators", lambda _device: operators)
    return calls


def _inputs():
    torch.manual_seed(3)
    video = torch.randn(1, 3, 40, 48, 40)
    return {
        "video": video[:, :, 3:20, 8:40, 4:36],  # non-contiguous clip tile
        "frame": video[:, :, 7:8, :32, :32],  # single-frame (image) branch
        "batch": torch.randn(2, 3, 5, 32, 16),
    }


@pytest.mark.parametrize("time_isolated", [True, False])
def test_encoder_fusion_matches_checkpoint_forward(monkeypatch, time_isolated):
    calls = _use_operator(monkeypatch, checkpoint_pad_chain)
    reference = make_encoder(time_isolated=time_isolated)
    fused = copy.deepcopy(reference)
    # ``apply_spatial_parallel`` assigns the checkpoint's JSON integer flag.
    for module in fused.modules():
        if hasattr(module, "spatial_parallel"):
            module.spatial_parallel = 0

    assert encoder_ops.install_h3_vae_encoder_fusion(fused, device=torch.device("cpu"))
    assert fused._omni_h3_vae_encoder_fusion_installed
    with torch.inference_mode():
        for name, x in _inputs().items():
            expected = reference(x)
            actual = fused(x)
            assert torch.equal(actual, expected), name
    # conv_in, 6 blocks x 2 norm-SiLU-convs, 2 downsamplers and conv_out,
    # for each of the three inputs.
    assert len(calls) == 3 * (1 + 12 + 2 + 1)
    assert {"front": 2, "top": 0, "bottom": 1, "left": 0, "right": 1, "apply_silu": False} in calls
    assert sum(call["apply_silu"] for call in calls) == 3 * 13


def test_encoder_fusion_falls_back_when_operator_declines(monkeypatch):
    calls = _use_operator(monkeypatch, lambda _source, **_pads: None)
    reference = make_encoder()
    fused = copy.deepcopy(reference)

    assert encoder_ops.install_h3_vae_encoder_fusion(fused, device=torch.device("cpu"))
    with torch.inference_mode():
        for name, x in _inputs().items():
            assert torch.equal(fused(x), reference(x)), name
    assert calls


def test_encoder_fusion_keeps_conditioned_and_autograd_paths(monkeypatch):
    calls = _use_operator(monkeypatch, checkpoint_pad_chain)
    reference = make_encoder()
    fused = copy.deepcopy(reference)
    assert encoder_ops.install_h3_vae_encoder_fusion(fused, device=torch.device("cpu"))

    hidden = torch.randn(1, 32, 3, 8, 8)
    with torch.inference_mode():
        # A conditioning input is outside the contract: the checkpoint block
        # forward runs, and only its convolutions use the fused padding.
        actual = fused.down[0].block[0](hidden, torch.zeros(1))
        assert torch.equal(actual, reference.down[0].block[0](hidden))
    assert calls and not any(call["apply_silu"] for call in calls)

    x = _inputs()["video"]
    actual = fused(x)
    expected = reference(x)
    assert actual.requires_grad and torch.equal(actual, expected)


def _installed_pair(monkeypatch, pad_op=checkpoint_pad_chain):
    calls = _use_operator(monkeypatch, pad_op)
    reference = make_encoder()
    fused = copy.deepcopy(reference)
    assert encoder_ops.install_h3_vae_encoder_fusion(fused, device=torch.device("cpu"))
    return calls, reference, fused


@pytest.mark.parametrize("path", ["conv_in", "down.0.block.1.conv2", "down.1.downsample.conv", "conv_out"])
def test_encoder_fusion_falls_back_for_modules_made_spatial_parallel(monkeypatch, path):
    calls, reference, fused = _installed_pair(monkeypatch)
    # The replica convolution ignores the flag, so only the fused side changes path.
    fused.get_submodule(path).spatial_parallel = True
    x = _inputs()["video"]
    with torch.inference_mode():
        assert torch.equal(fused(x), reference(x))
    # That padded convolution takes the checkpoint padding; the other 15 stay fused.
    assert len(calls) == 1 + 12 + 2 + 1 - 1


def test_encoder_fusion_falls_back_for_unbatched_inputs(monkeypatch):
    calls, reference, fused = _installed_pair(monkeypatch)
    torch.manual_seed(5)
    frames = torch.randn(3, 5, 16, 16)
    hidden = torch.randn(32, 5, 8, 8)
    with torch.inference_mode():
        assert torch.equal(fused.conv_in(frames), reference.conv_in(frames))
        assert torch.equal(fused.down[0].downsample(hidden), reference.down[0].downsample(hidden))
    assert not calls


def test_encoder_fusion_in_training_mode_matches_checkpoint(monkeypatch):
    calls, reference, fused = _installed_pair(monkeypatch)
    reference.train()
    fused.train()
    x = _inputs()["video"]
    with torch.inference_mode():
        assert torch.equal(fused(x), reference(x))
    # The checkpoint encoder forward runs; outside autograd its blocks and
    # padded convolutions keep the exact fused forwards.
    assert len(calls) == 1 + 12 + 2 + 1
    actual = fused(x)
    assert actual.requires_grad and torch.equal(actual, reference(x))


def _aligned(shape, *, offset=0):
    numel = shape.numel()
    buffer = torch.randn(numel + 256, generator=torch.Generator().manual_seed(7))
    start = (-buffer.data_ptr() % 512) // buffer.element_size() + offset
    return buffer[start : start + numel].view(shape)


def test_unpadded_shortcut_skips_the_copy_only_for_aligned_contiguous_inputs(monkeypatch):
    _calls, reference, fused = _installed_pair(monkeypatch)
    shortcut = fused.down[1].block[0].nin_shortcut
    assert "forward" in vars(shortcut)
    shape = torch.Size((1, shortcut.in_channels, 3, 8, 8))
    inputs = {
        "aligned": _aligned(shape),
        "misaligned": _aligned(shape, offset=1),
        "non_contiguous": _aligned(shape).transpose(3, 4),
    }
    with torch.inference_mode():
        expected = {name: reference.down[1].block[0].nin_shortcut(x) for name, x in inputs.items()}
        checkpoint_forward = Mock(wraps=type(shortcut).forward)
        monkeypatch.setattr(type(shortcut), "forward", checkpoint_forward)
        for name, x in inputs.items():
            checkpoint_forward.reset_mock()
            assert torch.equal(shortcut(x), expected[name]), name
            assert checkpoint_forward.called is (name != "aligned"), name


def test_encoder_fusion_runs_hooks_of_inlined_modules(monkeypatch):
    calls, reference, fused = _installed_pair(monkeypatch)
    x = _inputs()["video"]
    with torch.inference_mode():
        expected = reference(x)
    hooked = ("down.0.block.0.norm1", "down.0.block.0.conv1", "down.0.downsample.conv", "norm_out", "conv_out")
    names = {module: name for name, module in fused.named_modules()}
    seen = []
    handles = [
        fused.get_submodule(path).register_forward_hook(lambda module, _args, _out: seen.append(names[module]))
        for path in hooked
    ]
    try:
        with torch.inference_mode():
            actual = fused(x)
    finally:
        for handle in handles:
            handle.remove()
    assert torch.equal(actual, expected)
    assert sorted(seen) == sorted(hooked)
    # Hooked convolutions still use the exact fused padding inside their own forward.
    assert len(calls) == 1 + 12 + 2 + 1


def test_encoder_fusion_runs_global_hooks_like_the_checkpoint(monkeypatch):
    calls, reference, fused = _installed_pair(monkeypatch)
    names = {module: name for root in (reference, fused) for name, module in root.named_modules()}
    seen = []
    handle = torch.nn.modules.module.register_module_forward_pre_hook(
        lambda module, _args: seen.append(names.get(module))
    )
    x = _inputs()["video"]
    try:
        with torch.inference_mode():
            expected = reference(x)
            checkpoint_calls = list(seen)
            seen.clear()
            actual = fused(x)
    finally:
        handle.remove()
    assert torch.equal(actual, expected)
    assert seen == checkpoint_calls


@pytest.mark.parametrize(
    "path", ["down.0.block.0.norm1", "down.0.block.0.conv1", "down.1.block.0.nin_shortcut", "down.0.downsample"]
)
def test_encoder_fusion_rejects_modules_with_instance_forwards(monkeypatch, path):
    _use_operator(monkeypatch, checkpoint_pad_chain)
    encoder = make_encoder()
    patched = encoder.get_submodule(path)
    # Another instance-level patch, numerically identical here, that the fused
    # forwards would replace or, for a norm, bypass.
    patched.forward = MethodType(type(patched).forward, patched)
    assert not encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))
    assert not any("forward" in vars(module) for module in encoder.modules() if module is not patched)


def test_encoder_fusion_installs_under_a_meta_default_device(monkeypatch):
    _use_operator(monkeypatch, checkpoint_pad_chain)
    encoder = make_encoder()
    with torch.device("meta"):
        assert encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))


def test_encoder_fusion_declines_meta_weights_without_raising(monkeypatch):
    _use_operator(monkeypatch, checkpoint_pad_chain)
    encoder = make_encoder().to("meta")
    assert not encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("meta"))
    assert not any("forward" in vars(module) for module in encoder.modules())


def _make_probe_raise(monkeypatch, encoder, probed, error):
    def raise_error(*_args):
        raise error

    if probed == "conv_in":
        # The padded-convolution probe calls the remote ``_apply_padding``.
        encoder.conv_in._apply_padding = raise_error
    else:
        # The GroupNorm probe calls the norm module; ``norm_out`` is probed first.
        monkeypatch.setattr(type(encoder.norm_out), "forward", raise_error)


@pytest.mark.parametrize("probed", ["conv_in", "norm_out"])
@pytest.mark.parametrize(
    "error",
    [RuntimeError("probe"), NotImplementedError("probe"), TypeError("probe"), ValueError("probe"), AttributeError("x")],
)
def test_encoder_fusion_declines_when_a_probe_hits_a_contract_error(monkeypatch, probed, error):
    _use_operator(monkeypatch, checkpoint_pad_chain)
    logger = Mock()
    monkeypatch.setattr(encoder_ops, "logger", logger)
    encoder = make_encoder()
    _make_probe_raise(monkeypatch, encoder, probed, error)

    assert not encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))
    assert not getattr(encoder, "_omni_h3_vae_encoder_fusion_installed", False)
    assert not any("forward" in vars(module) for module in encoder.modules())
    # The decline names the probed module and the error at debug level.
    logger.debug.assert_called_once()
    assert error in logger.debug.call_args.args


@pytest.mark.parametrize("probed", ["conv_in", "norm_out"])
@pytest.mark.parametrize("error", [KeyError("probe"), AssertionError("probe"), torch.OutOfMemoryError("probe")])
def test_encoder_fusion_propagates_unexpected_probe_errors(monkeypatch, probed, error):
    _use_operator(monkeypatch, checkpoint_pad_chain)
    encoder = make_encoder()
    _make_probe_raise(monkeypatch, encoder, probed, error)

    with pytest.raises(type(error)):
        encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))
    assert not any("forward" in vars(module) for module in encoder.modules())


def test_encoder_fusion_is_installed_once(monkeypatch):
    _use_operator(monkeypatch, checkpoint_pad_chain)
    encoder = make_encoder()
    assert encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))
    forward = encoder.down[0].block[0].forward
    assert encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))
    assert encoder.down[0].block[0].forward is forward


def test_encoder_fusion_requires_registered_operator(monkeypatch):
    monkeypatch.setattr(encoder_ops, "resolve_h3_vae_operators", lambda _device: None)
    encoder = make_encoder()
    assert not encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))
    assert "forward" not in vars(encoder)


def test_encoder_fusion_requires_an_encoder_operator_in_the_selected_set(monkeypatch):
    # A decoder-only operator set (SM89/SM100/SM103 today) keeps the checkpoint encoder.
    operators = H3VAEOperatorSet(
        supports=lambda _device: True,
        qk_norm_rope=lambda *_args: None,
        scaled_residual=lambda *_args: None,
    )
    monkeypatch.setattr(encoder_ops, "resolve_h3_vae_operators", lambda _device: operators)
    encoder = make_encoder()
    assert not encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))
    assert not any("forward" in vars(module) for module in encoder.modules())


def test_encoder_operator_is_registered_for_sm90_only(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.ops.vae import dispatch
    from vllm_omni.diffusion.models.minimax_h3.ops.vae.causal_reflect_pad import try_causal_reflect_pad_exact

    platform = Mock()
    platform.is_cuda.return_value = True
    platform.is_available.return_value = True
    monkeypatch.setattr(dispatch, "HAS_TRITON", True)
    monkeypatch.setattr(dispatch, "current_omni_platform", platform)
    monkeypatch.setattr(dispatch.torch.version, "hip", None)

    selected = {}
    for capability in (89, 90, 100, 103):
        platform.get_device_capability.return_value.to_int.return_value = capability
        selected[capability] = dispatch.resolve_h3_vae_operators(torch.device("cuda:0")).causal_reflect_pad
    assert selected == {89: None, 90: try_causal_reflect_pad_exact, 100: None, 103: None}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda encoder: setattr(encoder, "use_fused_norm", True),
        lambda encoder: setattr(encoder.down[1].block[0], "use_fused_norm", True),
        lambda encoder: setattr(encoder.down[0].block[1].conv1, "pad_mode", "replicate"),
        lambda encoder: setattr(encoder.conv_out, "causal", False),
        lambda encoder: setattr(encoder.norm_out, "spatial_parallel", True),
        lambda encoder: setattr(encoder.down[0].downsample, "pad_mode", "constant"),
        # A remote padding implementation that no longer matches the contract.
        lambda encoder: setattr(encoder.conv_in, "_apply_padding", lambda x: F.pad(x, (1, 1, 1, 1, 1, 1))),
    ],
)
def test_encoder_fusion_rejects_unknown_contracts(monkeypatch, mutate):
    _use_operator(monkeypatch, checkpoint_pad_chain)
    encoder = make_encoder()
    mutate(encoder)
    assert not encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))
    assert not any("forward" in vars(module) for module in encoder.modules())
    assert not getattr(encoder, "_omni_h3_vae_encoder_fusion_installed", False)


def test_encoder_fusion_rejects_zeros_padding(monkeypatch):
    _use_operator(monkeypatch, checkpoint_pad_chain)
    encoder = make_encoder(padding_mode="zeros")
    assert not encoder_ops.install_h3_vae_encoder_fusion(encoder, device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, True),
        ("", True),
        ("1", True),
        ("true", True),
        (" ON ", True),
        (" 0 ", False),
        ("False", False),
        ("off", False),
    ],
)
def test_encoder_fusion_env_switch(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("VLLM_OMNI_H3_VAE_ENCODER_FUSION", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_H3_VAE_ENCODER_FUSION", value)
    assert vae_module._encoder_fusion_enabled() is expected


def test_encoder_fusion_env_switch_rejects_unknown_values(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_H3_VAE_ENCODER_FUSION", "2")
    with pytest.raises(ValueError, match="VLLM_OMNI_H3_VAE_ENCODER_FUSION"):
        vae_module._encoder_fusion_enabled()


def _construct_video_vae(monkeypatch, *, encode_only=False, decode_only=False):
    """Construct ``MiniMaxH3VideoVAE`` around a stub remote model; return it and the fusion installer mock."""

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Module()
            self.quant_conv = torch.nn.Module()
            if not encode_only:
                self.decoder = torch.nn.Module()

    class FakeRemote(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeModel()

    monkeypatch.setattr(
        vae_module,
        "_load_component_config",
        lambda _path: {"latent_channels": 1, "latents_mean": [0.0], "latents_std": [1.0]},
    )
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *_args: None)
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda _path, _config, **_kwargs: FakeRemote())
    monkeypatch.setattr(vae_module, "_load_video_vae_encoder", lambda _path, _config: FakeRemote())
    monkeypatch.setattr(vae_module, "install_h3_vae_optimizations", Mock(return_value=True))
    install = Mock(return_value=True)
    monkeypatch.setattr(vae_module, "install_h3_vae_encoder_fusion", install)
    video_vae = vae_module.MiniMaxH3VideoVAE(
        "unused", device=torch.device("cpu"), encode_only=encode_only, decode_only=decode_only
    )
    return video_vae, install


@pytest.mark.parametrize("encode_only", [False, True])
@pytest.mark.parametrize(("value", "installed"), [(None, True), ("0", False)])
def test_video_vae_installs_encoder_fusion_unless_disabled(monkeypatch, value, installed, encode_only):
    if value is None:
        monkeypatch.delenv("VLLM_OMNI_H3_VAE_ENCODER_FUSION", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_H3_VAE_ENCODER_FUSION", value)

    video_vae, install = _construct_video_vae(monkeypatch, encode_only=encode_only)

    if installed:
        install.assert_called_once_with(video_vae.model.encoder, device=torch.device("cpu"))
    else:
        install.assert_not_called()


def test_decode_only_video_vae_skips_encoder_fusion(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_H3_VAE_ENCODER_FUSION", raising=False)

    _video_vae, install = _construct_video_vae(monkeypatch, decode_only=True)

    install.assert_not_called()

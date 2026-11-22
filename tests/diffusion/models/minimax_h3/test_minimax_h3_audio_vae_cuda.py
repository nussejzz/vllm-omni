# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The MiniMax-H3 audio VAE decodes one latent to one waveform on CUDA."""

import pytest
import torch
import torch.nn as nn

import vllm_omni.diffusion.models.minimax_h3.vae as h3_vae
from tests.diffusion.models.minimax_h3.test_minimax_h3_audio_vae import UpSample1d
from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


class _LateUpsamplingStages(nn.Module):
    """BigVGAN's two narrowest anti-aliased upsamplers (C=16, then C=8) at the length of a 5 s decode."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.decoder = nn.ModuleList([UpSample1d(seed=1), UpSample1d(seed=2)])

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        wide, narrow = self.model.decoder
        x = torch.tanh(wide(latent))[:, :8]
        return narrow(x).sum(dim=1, keepdim=True)


def test_audio_vae_decodes_a_latent_to_the_same_waveform_every_time(monkeypatch):
    if torch.version.hip:
        pytest.skip("the reproducible decode is installed on CUDA only")
    config = {"sample_rate": 32000, "latent_channels": 16, "latents_mean": [0.0] * 16, "latents_std": [1.0] * 16}
    monkeypatch.setattr(h3_vae, "_load_component_config", lambda path: config)
    monkeypatch.setattr(h3_vae, "_check_trust_remote_code", lambda *args: None)
    monkeypatch.setattr(h3_vae, "_load_remote_component", lambda *args, **kwargs: _LateUpsamplingStages())
    monkeypatch.delenv("VLLM_OMNI_H3_DETERMINISTIC_AUDIO", raising=False)
    vae = h3_vae.MiniMaxH3AudioVAE("unused", device=torch.device("cuda"), trust_remote_code=True)
    latent = torch.randn(2, 16, 80000, generator=torch.Generator().manual_seed(0))

    first = vae.decode_latent(latent.cuda())
    # The checkpoint's depthwise stride-2 conv_transpose1d at these widths returns different bits on every call.
    for _ in range(5):
        assert torch.equal(vae.decode_latent(latent.cuda()), first)

    exact = _LateUpsamplingStages().double().decode(latent.double()).permute(1, 0, 2)
    torch.testing.assert_close(first.cpu().double(), exact, rtol=1e-3, atol=1e-3)

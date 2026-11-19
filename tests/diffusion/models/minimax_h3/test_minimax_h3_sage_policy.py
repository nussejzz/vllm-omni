# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the default-off H3 selective attention policy (no GPU, no vLLM import).

The module is loaded from its file so the test does not import the MiniMax H3
package (whose __init__ pulls in the whole pipeline).
"""

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/sage_policy.py"
_SPEC = importlib.util.spec_from_file_location("h3_sage_policy_under_test", _PATH)
sp = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = sp  # dataclasses resolve string annotations through sys.modules
_SPEC.loader.exec_module(sp)

# Sheep R2VA layout from the pipeline's own packing helper (CPU): used=82747, seq_len=82752.
SHEEP_SPANS = (
    {"start": 7327, "latent_grid": (37, 24, 42), "role": "reference"},
    {"start": 45451, "latent_grid": (37, 24, 42), "role": "target"},
)
SHEEP_USED = 82747


def _ref_attn(q, k, v):
    # q [n, h, d], k/v [m, h, d]; float64 reference.
    s = torch.einsum("nhd,mhd->hnm", q.double(), k.double()) / math.sqrt(q.shape[-1])
    return torch.einsum("hnm,mhd->nhd", s.softmax(-1), v.double()).to(q.dtype)


def test_default_off(monkeypatch):
    monkeypatch.delenv(sp.MINIMAX_H3_SAGE_POLICY_ENV, raising=False)
    assert sp.h3_sage_policy_from_env() is None
    monkeypatch.setenv(sp.MINIMAX_H3_SAGE_POLICY_ENV, "off")
    assert sp.h3_sage_policy_from_env() is None
    monkeypatch.setenv(sp.MINIMAX_H3_SAGE_POLICY_ENV, "[]")
    assert sp.h3_sage_policy_from_env() is None


def test_parse_and_select():
    policy = sp.SagePolicy.parse(
        '[{"steps": "1-5", "blocks": "2-47", "rows": "target", "kernel": "sage2", "name": "late"},'
        ' {"steps": [0], "blocks": "all", "heads": "0,1", "kernel": "fa4"}]'
    )
    assert policy.select(3, 10).name == "late"
    assert policy.select(3, 48) is None  # block outside both rules (rule 2 needs step 0)
    assert policy.select(0, 48).kernel == "fa4"
    assert policy.select(None, 10) is None  # unpublished step never matches a step-restricted rule
    assert policy.select(3, None) is None  # token refiner / unknown block
    with pytest.raises(ValueError):
        sp.SagePolicy.parse('[{"kernel": "nope"}]')
    with pytest.raises(ValueError):
        sp.SagePolicy.parse('[{"heads": "0", "gheads": "1"}]')
    with pytest.raises(ValueError):
        sp.SagePolicy.parse('[{"rows": "audio"}]')


def test_rows_on_sheep_layout():
    assert sp.resolve_rows("target", SHEEP_USED, SHEEP_SPANS) == ((45451, 82747),)
    assert sp.resolve_rows("video", SHEEP_USED, SHEEP_SPANS) == ((7327, 44623), (45451, 82747))
    assert sp.resolve_rows("nonvideo", SHEEP_USED, SHEEP_SPANS) == ((0, 7327), (44623, 45451))
    assert sp.resolve_rows("all", SHEEP_USED, SHEEP_SPANS) == ((0, SHEEP_USED),)
    assert sp.resolve_rows(((80000, 90000),), SHEEP_USED) == ((80000, SHEEP_USED),)  # clipped to live prefix


def test_heads_per_rank():
    rule = sp.SageRule(gheads=frozenset(range(0, 10)))
    assert sp.resolve_heads(rule, 7, 0) == ((0, 7),)
    assert sp.resolve_heads(rule, 7, 1) == ((0, 3),)
    assert sp.resolve_heads(rule, 7, 2) == ()
    assert sp.resolve_heads(sp.SageRule(heads=frozenset({0, 1, 5})), 7, 4) == ((0, 2), (5, 6))


@pytest.mark.parametrize("rows", ["all", "target", "video", "nonvideo"])
@pytest.mark.parametrize("heads", [None, frozenset({1}), frozenset({0, 2})])
def test_plan_covers_live_prefix_once(rows, heads):
    rule = sp.SageRule(rows=rows, heads=heads)
    plan = sp.build_plan(rule, used=SHEEP_USED, local_heads=7, ulysses_rank=3, video_spans=SHEEP_SPANS)
    cover = torch.zeros(7, dtype=torch.long)
    for (h0, h1), (r0, r1), _ in plan.pieces:
        cover[h0:h1] += r1 - r0
    assert torch.equal(cover, torch.full((7,), SHEEP_USED))


def _toy(seed=0, s=40, used=33, h=3, d=16):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(1, s, h, d, generator=g) for _ in range(3))
    spans = ({"start": 5, "latent_grid": (2, 2, 3), "role": "reference"}, {"start": 20, "latent_grid": (1, 3, 4), "role": "target"})
    return q, k, v, used, spans


def test_exact_kernels_reproduce_live_prefix_attention():
    q, k, v, used, spans = _toy()
    expected = _ref_attn(q[0, :used], k[0, :used], v[0, :used])
    for rows in ("all", "target", "video", "nonvideo"):
        for heads in (None, frozenset({1})):
            plan = sp.build_plan(sp.SageRule(rows=rows, heads=heads, kernel="fa3"), used=used, local_heads=3, ulysses_rank=0, video_spans=spans)
            out = sp.run_plan(q, k, v, plan, {"base": _ref_attn, "fa3": _ref_attn})
            assert torch.allclose(out[0, :used], expected, atol=1e-6)
            assert torch.count_nonzero(out[0, used:]) == 0  # pad query rows come back as zeros


def test_only_selected_region_changes():
    q, k, v, used, spans = _toy(1)
    plan = sp.build_plan(sp.SageRule(rows="target", heads=frozenset({2}), kernel="sage2"), used=used, local_heads=3, ulysses_rank=0, video_spans=spans)
    exact = sp.run_plan(q, k, v, plan, {"base": _ref_attn, "sage2": _ref_attn})
    noisy = sp.run_plan(q, k, v, plan, {"base": _ref_attn, "sage2": lambda a, b, c: _ref_attn(a, b, c) + 1.0})
    diff = (noisy - exact).abs() > 0.5
    expect = torch.zeros_like(diff)
    expect[0, 20:32, 2] = True  # target video rows [20, 32) x local head 2
    assert torch.equal(diff, expect)


def test_hadamard_preserves_scores_and_output():
    q, k, v, used, spans = _toy(2, d=32)
    qr, kr = sp.hadamard_rotate(q.double()), sp.hadamard_rotate(k.double())
    assert torch.allclose(torch.einsum("bshd,bthd->bhst", qr, kr), torch.einsum("bshd,bthd->bhst", q.double(), k.double()), atol=1e-9)
    plan = sp.build_plan(sp.SageRule(rows="video", hadamard=True, kernel="sage2"), used=used, local_heads=3, ulysses_rank=0, video_spans=spans)
    out = sp.run_plan(q, k, v, plan, {"base": _ref_attn, "sage2": _ref_attn})
    assert torch.allclose(out[0, :used], _ref_attn(q[0, :used], k[0, :used], v[0, :used]), atol=1e-5)


def test_fa3_pieces_pin_one_split(monkeypatch):
    """FA3 pieces pin num_splits=1 and a >= 128-row max_seqlen_q (a small piece would otherwise split KV or pick
    the one-warpgroup tile and lose bitwise parity with the full call); FA4 is left alone."""
    import types

    calls = []

    def fake_varlen(**kw):
        calls.append(kw)
        return torch.zeros_like(kw["q"])

    fake = types.ModuleType("vllm_omni.diffusion.attention.backends.utils.fa")
    fake.flash_attn_varlen_func = fake_varlen
    fake.vllm_varlen_version_kwargs = lambda fn: {"fa_version": 3}
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    q, k, v = torch.zeros(5, 2, 8), torch.zeros(9, 2, 8), torch.zeros(9, 2, 8)
    sp.fa_varlen_kernel(0.5)(q, k, v)  # base kernel: platform FA version (3 on Hopper)
    sp.fa_varlen_kernel(0.5, 3)(q, k, v)
    sp.fa_varlen_kernel(0.5, 4)(q, k, v)
    assert [c.get("num_splits") for c in calls] == [1, 1, None]
    assert [c["fa_version"] for c in calls] == [3, 3, 4]
    # FA3 pieces advertise >= one 128-row query tile (<= 64 would pick the one-warpgroup tile); FA4 the real length.
    assert [c["max_seqlen_q"] for c in calls] == [128, 128, 5]
    assert all(c["max_seqlen_k"] == 9 and c["causal"] is False and int(c["cu_seqlens_q"][-1]) == 5 for c in calls)
    big = torch.zeros(300, 2, 8)
    sp.fa_varlen_kernel(0.5)(big, k, v)
    assert calls[-1]["max_seqlen_q"] == 300 and calls[-1]["num_splits"] == 1
    fake.vllm_varlen_version_kwargs = lambda fn: {}  # non-vLLM flash-attn: leave num_splits alone
    sp.fa_varlen_kernel(0.5)(q, k, v)
    assert "num_splits" not in calls[-1]

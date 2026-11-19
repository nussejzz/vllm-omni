# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Default-off selective attention-kernel policy for the MiniMax H3 DiT.

``VLLM_OMNI_H3_SAGE_POLICY`` (unset = off, and the attention path is then the
untouched FLASH_ATTN one) holds a JSON list of rules, or ``{"rules": [...]}``.
Each rule selects, for some denoise steps and DiT blocks, a region of the
post-Ulysses attention call (local heads x query rows) that runs on another
kernel; everything outside the region keeps the baseline FA3 kernel. The first
matching rule wins; no match runs the baseline call unchanged::

    [{"steps": "1-5", "blocks": "2-47", "heads": "all", "rows": "video",
      "kernel": "sage2", "hadamard": false,
      "kernel_kwargs": {"qk_quant_gran": "per_thread", "pv_accum_dtype": "fp32+fp32", "smooth_k": true}}]

* ``steps``: 0-based NFE indices published in the forward context
  (``denoise_step_idx``); an unpublished step never matches.
* ``blocks``: DiT block indices (``blocks.{i}.attn``); the token refiner never matches.
* ``heads``: local head slots on every Ulysses rank (balanced: the same count on
  every rank). ``gheads`` instead names global heads (rank r holds 7r..7r+6 at USP8).
* ``rows``: ``all`` | ``video`` | ``target`` | ``reference`` | ``nonvideo`` or a list of
  global ``[start, end)`` row ranges, clipped to the live prefix. Every rank sees
  the same global row order after the all-to-all.
* ``kernel``: ``fa3`` | ``fa4`` | ``cudnn`` | ``sage2`` (sageattn_qk_int8_pv_fp8_cuda_sm90) |
  ``sage`` (sageattention.sageattn auto dispatch). ``fa3`` with a split region is a
  plumbing test that must reproduce the baseline; ``fa4``/``cudnn`` are exact-kernel
  noise-floor controls.
* ``hadamard``: rotate Q and K (head dim, orthonormal Hadamard) before the selected
  kernel; QK^T is unchanged in exact arithmetic.

The selected kernel always sees K/V restricted to the live prefix ``[0, used)``,
so the [valid, pad] packed document keeps its isolation; pad query rows come
back as zeros (no valid row ever reads them).

This module imports only torch and the standard library; kernels import lazily.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import torch

MINIMAX_H3_SAGE_POLICY_ENV = "VLLM_OMNI_H3_SAGE_POLICY"

_KERNELS = ("fa3", "fa4", "cudnn", "sage2", "sage")
_ROW_NAMES = ("all", "video", "target", "reference", "nonvideo")
_RULE_KEYS = {"steps", "blocks", "heads", "gheads", "rows", "kernel", "hadamard", "kernel_kwargs", "name"}

Ranges = tuple[tuple[int, int], ...]


def _parse_index_set(value: Any, what: str) -> frozenset[int] | None:
    """None means every index; otherwise the explicit set ("1-3,5", [1, 2], 4, "none")."""
    if value is None or value in ("all", "*"):
        return None
    if value in ("none", "", []):
        return frozenset()
    if isinstance(value, bool):
        raise ValueError(f"{what} must be an index set, got {value!r}")
    if isinstance(value, int):
        return frozenset({value})
    items: Iterable[Any]
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        raise ValueError(f"{what} must be a string, int or list, got {value!r}")
    out: set[int] = set()
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool):
            out.add(item)
        elif isinstance(item, str) and "-" in item:
            lo, hi = (int(x) for x in item.split("-", 1))
            if hi < lo:
                raise ValueError(f"{what} range {item!r} is reversed")
            out.update(range(lo, hi + 1))
        elif isinstance(item, str):
            out.add(int(item))
        else:
            raise ValueError(f"{what} entry {item!r} is not an index or range")
    if any(i < 0 for i in out):
        raise ValueError(f"{what} indices must be >= 0")
    return frozenset(out)


@dataclass(frozen=True)
class SageRule:
    steps: frozenset[int] | None = None
    blocks: frozenset[int] | None = None
    heads: frozenset[int] | None = None  # local head slots
    gheads: frozenset[int] | None = None  # global heads (exclusive with heads)
    rows: str | Ranges = "all"
    kernel: str = "sage2"
    hadamard: bool = False
    kernel_kwargs: tuple[tuple[str, Any], ...] = ()
    name: str = ""

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], index: int) -> SageRule:
        unknown = set(raw) - _RULE_KEYS
        if unknown:
            raise ValueError(f"{MINIMAX_H3_SAGE_POLICY_ENV} rule {index}: unknown keys {sorted(unknown)}")
        if "heads" in raw and "gheads" in raw:
            raise ValueError(f"{MINIMAX_H3_SAGE_POLICY_ENV} rule {index}: give heads or gheads, not both")
        kernel = str(raw.get("kernel", "sage2"))
        if kernel not in _KERNELS:
            raise ValueError(f"{MINIMAX_H3_SAGE_POLICY_ENV} rule {index}: kernel must be one of {_KERNELS}")
        rows_raw = raw.get("rows", "all")
        rows: str | Ranges
        if isinstance(rows_raw, str):
            if rows_raw not in _ROW_NAMES:
                raise ValueError(f"{MINIMAX_H3_SAGE_POLICY_ENV} rule {index}: rows must be one of {_ROW_NAMES}")
            rows = rows_raw
        else:
            rows = tuple(sorted((int(a), int(b)) for a, b in rows_raw))
            if any(b <= a or a < 0 for a, b in rows):
                raise ValueError(f"{MINIMAX_H3_SAGE_POLICY_ENV} rule {index}: row ranges must be [start, end)")
        kwargs = raw.get("kernel_kwargs") or {}
        if not isinstance(kwargs, dict):
            raise ValueError(f"{MINIMAX_H3_SAGE_POLICY_ENV} rule {index}: kernel_kwargs must be an object")
        return cls(
            steps=_parse_index_set(raw.get("steps"), "steps"),
            blocks=_parse_index_set(raw.get("blocks"), "blocks"),
            heads=_parse_index_set(raw.get("heads"), "heads"),
            gheads=_parse_index_set(raw.get("gheads"), "gheads"),
            rows=rows,
            kernel=kernel,
            hadamard=bool(raw.get("hadamard", False)),
            kernel_kwargs=tuple(sorted(kwargs.items())),
            name=str(raw.get("name", f"rule{index}")),
        )

    def matches(self, step: int | None, block: int | None) -> bool:
        if block is None or (self.blocks is not None and block not in self.blocks):
            return False
        if self.steps is not None and (step is None or step not in self.steps):
            return False
        return True


@dataclass(frozen=True)
class SagePolicy:
    rules: tuple[SageRule, ...] = field(default_factory=tuple)

    @classmethod
    def parse(cls, text: str) -> SagePolicy:
        raw = json.loads(text)
        if isinstance(raw, dict):
            raw = raw.get("rules", [raw] if "kernel" in raw else None)
        if not isinstance(raw, list):
            raise ValueError(f"{MINIMAX_H3_SAGE_POLICY_ENV} must be a JSON list of rules or {{'rules': [...]}}")
        return cls(tuple(SageRule.from_mapping(r, i) for i, r in enumerate(raw)))

    def select(self, step: int | None, block: int | None) -> SageRule | None:
        for rule in self.rules:
            if rule.matches(step, block):
                return rule
        return None


@lru_cache(maxsize=1)
def _policy_from_text(text: str) -> SagePolicy | None:
    text = text.strip()
    if not text or text in ("0", "off", "none"):
        return None
    policy = SagePolicy.parse(text)
    return policy if policy.rules else None


def h3_sage_policy_from_env() -> SagePolicy | None:
    """The configured policy, or None when the variable is unset/empty/off (default)."""
    return _policy_from_text(os.environ.get(MINIMAX_H3_SAGE_POLICY_ENV, ""))


# ---------------------------------------------------------------- planning


def _merge(ranges: Iterable[tuple[int, int]]) -> Ranges:
    out: list[tuple[int, int]] = []
    for a, b in sorted(r for r in ranges if r[1] > r[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return tuple(out)


def _complement(ranges: Ranges, used: int) -> Ranges:
    out, cursor = [], 0
    for a, b in ranges:
        if a > cursor:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < used:
        out.append((cursor, used))
    return tuple(out)


def _span_ranges(video_spans: Sequence[Any], role: str | None) -> list[tuple[int, int]]:
    rows = []
    for span in video_spans:
        span_role = getattr(span, "role", None) if not isinstance(span, dict) else span.get("role")
        if role is not None and span_role != role:
            continue
        start = int(span.start if not isinstance(span, dict) else span["start"])
        grid = span.latent_grid if not isinstance(span, dict) else span["latent_grid"]
        rows.append((start, start + int(math.prod(grid))))
    return rows


def resolve_rows(rows: str | Ranges, used: int, video_spans: Sequence[Any] = ()) -> Ranges:
    """Global query-row ranges of the selected region, clipped to the live prefix [0, used)."""
    if rows == "all":
        sel: Iterable[tuple[int, int]] = [(0, used)]
    elif rows in ("video", "nonvideo"):
        sel = _span_ranges(video_spans, None)
    elif rows in ("target", "reference"):
        sel = _span_ranges(video_spans, rows)
    else:
        sel = rows  # explicit ranges
    clipped = _merge((max(0, a), min(used, b)) for a, b in sel)
    if rows == "nonvideo":
        clipped = _complement(clipped, used)
    return clipped


def _contiguous_runs(indices: Iterable[int]) -> Ranges:
    runs: list[tuple[int, int]] = []
    for i in sorted(set(indices)):
        if runs and runs[-1][1] == i:
            runs[-1] = (runs[-1][0], i + 1)
        else:
            runs.append((i, i + 1))
    return tuple(runs)


def resolve_heads(rule: SageRule, local_heads: int, ulysses_rank: int) -> Ranges:
    """Local head ranges of the selected region on this rank."""
    if rule.gheads is not None:
        base = ulysses_rank * local_heads
        local = [g - base for g in rule.gheads if base <= g < base + local_heads]
    elif rule.heads is not None:
        local = [h for h in rule.heads if h < local_heads]
    else:
        local = list(range(local_heads))
    return _contiguous_runs(local)


@dataclass(frozen=True)
class AttentionPlan:
    """One call's work: (head range, row range, kernel) pieces covering [0, used) x heads."""

    used: int
    pieces: tuple[tuple[tuple[int, int], tuple[int, int], str], ...]
    hadamard: bool
    kernel_kwargs: tuple[tuple[str, Any], ...]

    def selected_fraction(self, local_heads: int) -> float:
        sel = sum((h1 - h0) * (r1 - r0) for (h0, h1), (r0, r1), k in self.pieces if k != "base")
        return sel / float(local_heads * self.used)


def build_plan(
    rule: SageRule, *, used: int, local_heads: int, ulysses_rank: int, video_spans: Sequence[Any] = ()
) -> AttentionPlan | None:
    """None when the rule selects nothing on this call (the caller runs the baseline unchanged)."""
    heads = resolve_heads(rule, local_heads, ulysses_rank)
    rows = resolve_rows(rule.rows, used, video_spans)
    if not heads or not rows:
        return None
    pieces: list[tuple[tuple[int, int], tuple[int, int], str]] = []
    selected_heads = set()
    for h in heads:
        selected_heads.update(range(*h))
        pieces.extend((h, r, rule.kernel) for r in rows)
        pieces.extend((h, r, "base") for r in _complement(rows, used))
    for h in _contiguous_runs(set(range(local_heads)) - selected_heads):
        pieces.append((h, (0, used), "base"))
    return AttentionPlan(used=used, pieces=tuple(pieces), hadamard=rule.hadamard, kernel_kwargs=rule.kernel_kwargs)


# ---------------------------------------------------------------- execution

AttnFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
"""(q [n, h, d], k [used, h, d], v [used, h, d]) -> out [n, h, d]."""


def _hadamard_reference(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    if d & (d - 1):
        raise ValueError("Hadamard rotation needs a power-of-two head dim")
    work = torch.float64 if x.dtype == torch.float64 else torch.float32
    h = torch.ones(1, 1, dtype=work, device=x.device)
    while h.shape[0] < d:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (x.to(work) @ (h / math.sqrt(d))).to(x.dtype)


def hadamard_rotate(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Hadamard over the last dim (vLLM hadacore on CUDA, a dense reference elsewhere)."""
    if not x.is_cuda:
        return _hadamard_reference(x)
    import torch.nn.functional as F
    from vllm import _custom_ops as ops

    d = x.shape[-1]
    rows = x.reshape(-1, d).contiguous()
    # Same tile padding as FlashAttentionImpl.forward_fa_quant_cuda (vLLM hadacore tail tile).
    padding = -rows.shape[0] % max(1, 512 // d)
    if padding:
        rows = F.pad(rows, (0, 0, 0, padding))
    return ops.hadacore_transform(rows, inplace=False)[: x.numel() // d].reshape(x.shape)


def run_plan(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    plan: AttentionPlan,
    kernels: dict[str, AttnFn],
) -> torch.Tensor:
    """Execute ``plan`` on post-Ulysses [1, S, H, D] tensors; pad rows [used, S) come back as zeros."""
    if query.shape[0] != 1:
        raise ValueError("selective H3 attention runs one packed request (batch 1)")
    used = plan.used
    # build_plan covers [0, used) x heads exactly once, so only the pad rows need an explicit fill.
    out = torch.empty_like(query)
    out[:, used:].zero_()
    q, k, v = query[0], key[0, :used], value[0, :used]
    rotated_k: dict[tuple[int, int], torch.Tensor] = {}
    for (h0, h1), (r0, r1), kernel in plan.pieces:
        qs, ks, vs = q[r0:r1, h0:h1], k[:, h0:h1], v[:, h0:h1]
        if kernel != "base" and plan.hadamard:
            # The same orthonormal rotation on Q and K leaves QK^T unchanged; K is rotated once per head range.
            if (h0, h1) not in rotated_k:
                rotated_k[(h0, h1)] = hadamard_rotate(ks)
            ks = rotated_k[(h0, h1)]
            qs = hadamard_rotate(qs)
        out[0, r0:r1, h0:h1] = kernels[kernel](qs, ks, vs)
    return out


# Lazily-bound CUDA kernels. Each takes (q [n, h, d], k [m, h, d], v [m, h, d]).
_CU_SEQLENS: dict[tuple[int, int], torch.Tensor] = {}


def _cu(n: int, device: torch.device) -> torch.Tensor:
    key = (n, device.index if device.index is not None else -1)
    cached = _CU_SEQLENS.get(key)
    if cached is None:
        cached = torch.tensor([0, n], dtype=torch.int32, device=device)
        _CU_SEQLENS[key] = cached
    return cached


# FA3's num_splits=0 lets a heuristic choose split-KV from the number of query tiles. The baseline call
# (every live row x 7 heads: thousands of tiles) never splits, but a small piece of a plan (e.g. the 828
# audio rows between the two videos, or one row) does, and the split-KV combine changes the bits of those
# rows. Pinning one split keeps every FA3 piece bitwise equal to the same rows of the unsplit full call.
FA3_PIECE_NUM_SPLITS = 1
# FA3 also switches to a one-MMA-warpgroup tile (different KV block size, so different bits) when
# max_seqlen_q <= 64. Advertising at least one full 128-row query tile keeps the full call's tile; the
# extra grid rows past cu_seqlens_q exit early.
FA3_PIECE_MIN_MAX_SEQLEN_Q = 128


def fa_varlen_kernel(scale: float, fa_version: int | None = None) -> AttnFn:
    def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        from vllm_omni.diffusion.attention.backends.utils.fa import flash_attn_varlen_func, vllm_varlen_version_kwargs

        kwargs = vllm_varlen_version_kwargs(flash_attn_varlen_func)
        if fa_version is not None:
            kwargs["fa_version"] = fa_version
        max_seqlen_q = q.shape[0]
        if kwargs.get("fa_version") == 3:
            kwargs["num_splits"] = FA3_PIECE_NUM_SPLITS
            max_seqlen_q = max(max_seqlen_q, FA3_PIECE_MIN_MAX_SEQLEN_Q)
        out = flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=_cu(q.shape[0], q.device),
            cu_seqlens_k=_cu(k.shape[0], q.device),
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=k.shape[0],
            causal=False,
            softmax_scale=scale,
            **kwargs,
        )
        return out[0] if isinstance(out, tuple) else out

    return run


def cudnn_kernel(scale: float) -> AttnFn:
    def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        qh, kh, vh = (t.unsqueeze(0).transpose(1, 2) for t in (q, k, v))
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            o = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh, scale=scale)
        return o.transpose(1, 2)[0]

    return run


def sage_kernel(scale: float, variant: str, kernel_kwargs: dict[str, Any]) -> AttnFn:
    def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        import sageattention

        fn = sageattention.sageattn_qk_int8_pv_fp8_cuda_sm90 if variant == "sage2" else sageattention.sageattn
        kw = dict(kernel_kwargs)
        if variant == "sage2":
            kw.setdefault("qk_quant_gran", "per_thread")
            kw.setdefault("pv_accum_dtype", "fp32+fp32")
            kw.setdefault("smooth_k", True)
        # Sage reads strided Q/K/V but writes its own output; pass contiguous head slices.
        o = fn(
            q.unsqueeze(0).contiguous(),
            k.unsqueeze(0).contiguous(),
            v.unsqueeze(0).contiguous(),
            tensor_layout="NHD",
            is_causal=False,
            sm_scale=scale,
            **kw,
        )
        return (o[0] if isinstance(o, tuple) else o)[0]

    return run


def cuda_kernels(scale: float, plan: AttentionPlan, base: AttnFn) -> dict[str, AttnFn]:
    kwargs = dict(plan.kernel_kwargs)
    return {
        "base": base,
        "fa3": fa_varlen_kernel(scale, 3),
        "fa4": fa_varlen_kernel(scale, 4),
        "cudnn": cudnn_kernel(scale),
        "sage2": sage_kernel(scale, "sage2", kwargs),
        "sage": sage_kernel(scale, "sage", kwargs),
    }


__all__ = [
    "MINIMAX_H3_SAGE_POLICY_ENV",
    "AttentionPlan",
    "SagePolicy",
    "SageRule",
    "build_plan",
    "cuda_kernels",
    "h3_sage_policy_from_env",
    "hadamard_rotate",
    "resolve_heads",
    "resolve_rows",
    "run_plan",
]

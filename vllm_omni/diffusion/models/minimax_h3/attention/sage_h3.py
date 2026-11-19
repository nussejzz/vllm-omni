# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FLASH_ATTN implementation override that applies ``VLLM_OMNI_H3_SAGE_POLICY``.

Installed by ``MiniMaxH3Attention`` only when the policy variable is set, so the
default build constructs the stock ``FlashAttentionImpl``. Inside a matching
(step, block) the call runs ``sage_policy.run_plan`` on the post-Ulysses
``[1, S, H/P, D]`` tensors; every other call, the token refiner and every
unsupported layout go to ``FlashAttentionImpl.forward_cuda`` unchanged.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available

from ..sage_policy import AttentionPlan, build_plan, cuda_kernels, fa_varlen_kernel, h3_sage_policy_from_env, run_plan

logger = init_logger(__name__)

_BLOCK_PREFIX = re.compile(r"blocks\.(\d+)\.attn")


def _ulysses_rank() -> int:
    try:
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        return int(get_sp_group().ulysses_rank)
    except Exception:  # no SP group (single GPU, unit tests)
        return 0


def _describe_rule(rule: Any) -> str:
    def fmt(value: Any) -> str:
        return "all" if value is None else ",".join(str(i) for i in sorted(value)) or "none"

    heads = f"gheads={fmt(rule.gheads)}" if rule.gheads is not None else f"heads={fmt(rule.heads)}"
    return (
        f"{rule.name}: steps={fmt(rule.steps)} blocks={fmt(rule.blocks)} {heads} rows={rule.rows} "
        f"kernel={rule.kernel} hadamard={rule.hadamard} kwargs={dict(rule.kernel_kwargs)}"
    )


class MiniMaxH3SelectiveAttnImpl(FlashAttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: dict | None = None,
        role: str = "self",
        **extra_impl_args: Any,
    ) -> None:
        super().__init__(
            num_heads,
            head_size,
            softmax_scale,
            causal,
            num_kv_heads,
            prefix,
            qkv_layout,
            backend_kwargs,
            role,
            **extra_impl_args,
        )
        match = _BLOCK_PREFIX.fullmatch(prefix or "")
        # Only main-DiT self attention: the token refiner ("token_refiner.blocks.N.attn") never matches.
        self._h3_block = int(match.group(1)) if match is not None and role == "self" and not causal else None
        self._h3_policy = h3_sage_policy_from_env()
        self._h3_plans: dict[tuple, AttentionPlan | None] = {}
        if self._h3_block == 0 and self._h3_policy is not None:
            # Once per process: a policy whose rules never match leaves no other trace (outputs stay bitwise).
            logger.info(
                "H3 selective attention override installed (%s): %s",
                prefix,
                "; ".join(_describe_rule(rule) for rule in self._h3_policy.rules),
            )

    def _h3_plan(self, query: torch.Tensor, attn_metadata: AttentionMetadata | None) -> AttentionPlan | None:
        policy = self._h3_policy
        if policy is None or self._h3_block is None or attn_metadata is None:
            return None
        padding = attn_metadata.packed_padding
        extra = attn_metadata.extra
        if (
            padding is None  # multi-request packing or ring: keep the varlen baseline
            or query.dim() != 4
            or query.shape[0] != 1
            or extra.get("kv_cache_dtype") not in (None, "float", "auto")
            or attn_metadata.full_attn_spans is not None
            or attn_metadata.attn_mask is not None
            or padding.q_length != padding.kv_length  # compact reference-KV prefix
            or "minimax_h3_compact_reference_rows" in extra
        ):
            return None
        step = get_forward_context().denoise_step_idx if is_forward_context_available() else None
        rule = policy.select(step, self._h3_block)
        if rule is None:
            return None
        rank = _ulysses_rank()
        layout = attn_metadata.video_layout
        spans = tuple(layout.video_spans) if layout is not None else ()
        key = (rule, padding.q_length, int(query.shape[2]), rank, spans)
        if key not in self._h3_plans:
            plan = build_plan(
                rule, used=padding.q_length, local_heads=int(query.shape[2]), ulysses_rank=rank, video_spans=spans
            )
            self._h3_plans[key] = plan
            logger.info(
                "H3 selective attention: block=%d rank=%d rule=%s kernel=%s hadamard=%s used=%d selected=%.3f",
                self._h3_block,
                rank,
                rule.name,
                rule.kernel,
                rule.hadamard,
                padding.q_length,
                plan.selected_fraction(int(query.shape[2])) if plan is not None else 0.0,
            )
        return self._h3_plans[key]

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        plan = self._h3_plan(query, attn_metadata)
        if plan is None:
            return super().forward_cuda(query, key, value, attn_metadata)
        base = fa_varlen_kernel(self.softmax_scale)
        return run_plan(query, key, value, plan, cuda_kernels(self.softmax_scale, plan, base))


__all__ = ["MiniMaxH3SelectiveAttnImpl"]

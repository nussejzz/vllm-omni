# MiniMax-H3 optimized operators

This package contains eager optimizations whose contracts are specific to the
MiniMax-H3 model implementation. Keeping them beside the model is intentional,
not an assumption that their underlying operations can never be shared.

## Why model-owned

The optimized path must preserve the H3 VAE's exact operation order, dtype and
rounding behavior, tensor layout, execution mode, and remote-code contract. A
kernel that implements a mathematically similar expression may still change the
decoded video, and a kernel that is beneficial on one platform may regress on
another. The model package therefore owns the capability checks, per-operation
input guards, reference fallbacks, numerical evidence, and performance evidence.

This placement is one point in the design space being discussed in the
[diffusion operator-boundary RFC](https://github.com/vllm-project/vllm-omni/issues/6305).
If that RFC establishes a suitable shared tier for any of these operations,
migration can be handled separately without weakening the current contract.

## Current boundary

The VAE installer validates the official model structure before making any
change. It then binds the selected operator set, reuses Omni's existing
`SiluAndMul`, and materializes only the decoder-block Linear weights in the FP16
dtype already selected by decode autocast. Unsupported model contracts, tensor
inputs, execution modes, and devices retain the original implementation.

The encoder installer (`install_h3_vae_encoder_fusion`) validates and probes
the checkpoint's FP32 3D causal CNN encoder, then replaces the layout, SiLU, and
reflect/causal padding copies in front of each padded convolution with one exact
Triton kernel. The SiLU is the kernel's only floating-point arithmetic; it reproduces
the eager `x / (1 + exp(-x))` bit for bit. GroupNorm, the convolutions, and the
residual adds still run the checkpoint's operations, so every convolution
receives the same contiguous input bytes. A conditioned (`zq`) or training-mode
encoder call runs the checkpoint's encoder or block forward, whose padded
convolutions still use the exact fused padding. Inputs the operator declines
(autograd, `torch.compile`, non-FP32, HIP, another device, a pad not smaller than
its dimension, 32-bit column-offset overflow) use the checkpoint's SiLU and
padding; spatial-parallel modules and modules with forward hooks keep their
checkpoint module calls. `VLLM_OMNI_H3_VAE_ENCODER_FUSION=0` keeps the checkpoint
forwards as a rollback switch.

Triton compiles the encoder kernel's variants on first use. H3 skips the engine
warm-up, and, like the decoder operators, the encoder operator adds none of its
own: covering the production variants at VAE construction would mean either
encoding a dummy tile (cuDNN convolutions included) on device-resident weights,
which offloaded or staged VAEs do not have at that point, or replicating each
level's tile geometry outside the encoder. The first `encode_video` of a
124-frame 1344x768 reference in a fresh process compiles 10 kernel variants and
took about 2.9 s longer than steady state with an empty Triton cache and about
0.7 s longer with a populated on-disk cache (checkpoint encoder: 0.3 s),
measured on H200 with Triton 3.8 and PyTorch 2.14; a following first
`encode_image` compiles no further variant. When Triton's on-disk cache
(`TRITON_CACHE_DIR`) persists across restarts, later starts pay only the
populated-cache cost.

Hardware dispatch is an explicit allowlist. Decoder operator sets are enabled on
SM89, SM90, SM100, and SM103; the encoder operator is registered for SM90 only,
where full-encode and all-FP32-input SiLU evidence has been collected. Other
capabilities fall back to the reference path. Bit-exact full-decode and
operator evidence has been collected on SM89 and SM90, with independent full-decode and
stress validation on SM103. Enabling a target and claiming it as validated are
kept separate so the evidence remains clear.

## Extending platform support

Validation and improvements for other platforms are welcome. A contribution
should keep the model-facing installation path unchanged and add a complete
operator-set entry with conservative fallback behavior. Please include:

- the GPU product, compute capability, driver, CUDA, PyTorch, and Triton versions;
- representative production shapes plus edge-shape and unsupported-input tests;
- complete decoded-output comparison against the reference path;
- direct numerical checks for every optimized operation;
- warmed latency measurements for both complete decode and individual operations;
- tests proving that unsupported targets and contracts still use the reference path.

Bitwise equality is the current numerical contract. If a platform cannot meet
it, please discuss the proposed quality contract and validation criteria before
changing the default path.

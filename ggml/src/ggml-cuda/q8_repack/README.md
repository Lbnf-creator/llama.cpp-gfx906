# Repacked weights for gfx906 (MI50, MI60, Radeon VII)

2D weights used as src0 of MUL_MAT are repacked, on upload. Embeddings and all other uses stay in the canonical
layout, MoE expert weights too unless `GGML_CUDA_REPACK_MOE=1` is set. There are two layouts:

**64-row tiles** (`tiles-*.cu`), the default for Q2_K to Q6_K, Q4_0, Q4_1 and Q8_0 with a row count that is a multiple
of 64. Kernels from https://github.com/rayakame/llama.cpp-gfx906 (v0.8.0, MIT): mat-vec for 1 to 16 columns, GEMM
above, up/gate/GLU in one launch up to 64 columns.

**Planes** for quants and scales (all other files), for Q5_1, IQ4_NL and MXFP4 and for repacked expert weights.
Ported from https://github.com/mxxm-t/mx-llama.cpp (MIT), Q8_0 path originally by iacopPBK / DENEB1312.
Batches of 9 to about 100 columns are slow here, the GEMM computes whole wide tiles. Q4_K, Q5_K, Q6_K and Q8_0 weights
that do not fit the tiles (e.g. the 260 rows of `hc_*_down_inject` in Qwen 4) therefore stay canonical.

**Mixture of experts.** `mul-mat-id.cu` reads expert weights from the planes: one mat-vec per token and expert up to
48 tokens (up, gate and GLU in one launch), GEMM above. It is off by default. With Qwen4-35B-A3B Q4_K_M on two MI50 it is
as fast as the canonical expert kernels for 1 to 8 tokens (3 % faster in generation), but 13 % slower for 512 tokens.
The loader keeps the up and gate weights of a shared expert canonical if they have the type of the routed experts,
because upstream then computes both in one launch.

Switches:

- `--no-repack` or `GGML_CUDA_REPACK=0`: no repacking
- `GGML_CUDA_REPACK_TILES=0`: planes instead of tiles
- `GGML_CUDA_REPACK_MOE=1`: also repack MoE expert weights (planes)
- `GGML_CUDA_REPACK_MOE_MMV_MAX=n`: largest batch that uses the mat-vec for repacked experts (default 48)
- `GGML_CUDA_REPACK_TILES_FUSION=0`: no fused up/gate/GLU on tiles
- `GGML_CUDA_{KQUANT,Q4,Q8}_TILES_SPLITK=0`, `GGML_CUDA_TILE_LDS_MV=0`, `GGML_CUDA_TILE_SINGLE_PASS=0`: single kernels off
- `GGML_CUDA_REPACK_DENSE_FUSION=1`: experimental, fused up/gate/GLU on planes for K-quants and IQ4_NL at one token

Differences to rayakame's fork: whether a tensor is tiled follows from its type and shape and not from an address
registry, the activations are not cached between GEMMs, and the fused GLU does not write q8_1 rows for ffn_down.

Test: `tests/gfx906/test-repack.cpp` compares the GPU results with the CPU backend.

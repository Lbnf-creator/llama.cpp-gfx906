# Repacked weights for gfx906 (MI50, MI60, Radeon VII)

Only 2D weights used as src0 of MUL_MAT are repacked, on upload. MoE expert weights, embeddings and all other
uses stay in the canonical layout. There are two layouts:

**64-row tiles** (`tiles-*.cu`), the default for Q2_K to Q6_K, Q4_0, Q4_1 and Q8_0 with a row count that is a multiple
of 64. Kernels from https://github.com/rayakame/llama.cpp-gfx906 (v0.8.0, MIT): mat-vec for 1 to 16 columns, GEMM
above, up/gate/GLU in one launch up to 64 columns.

**Planes** for quants and scales (all other files), for Q4_K, Q5_K, Q6_K and Q8_0 with other row counts and for Q5_1,
IQ4_NL and MXFP4. Ported from https://github.com/mxxm-t/mx-llama.cpp (MIT), Q8_0 path originally by iacopPBK / DENEB1312.
Batches of 9 to about 100 columns are slow here, the GEMM computes whole wide tiles.

Switches:

- `--no-repack` or `GGML_CUDA_REPACK=0`: no repacking
- `GGML_CUDA_REPACK_TILES=0`: planes instead of tiles
- `GGML_CUDA_REPACK_TILES_FUSION=0`: no fused up/gate/GLU on tiles
- `GGML_CUDA_{KQUANT,Q4,Q8}_TILES_SPLITK=0`, `GGML_CUDA_TILE_LDS_MV=0`, `GGML_CUDA_TILE_SINGLE_PASS=0`: single kernels off
- `GGML_CUDA_REPACK_DENSE_FUSION=1`: experimental, fused up/gate/GLU on planes for K-quants and IQ4_NL at one token

Differences to rayakame's fork: whether a tensor is tiled follows from its type and shape and not from an address
registry, the activations are not cached between GEMMs, and the fused GLU does not write q8_1 rows for ffn_down.

Test: `tests/gfx906/test-repack.cpp` compares the GPU results with the CPU backend.

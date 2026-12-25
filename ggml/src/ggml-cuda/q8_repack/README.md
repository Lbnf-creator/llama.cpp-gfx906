# Repacked weights for gfx906 (MI50, MI60, Radeon VII)

Ported from https://github.com/mxxm-t/mx-llama.cpp (MIT), Q8_0 path originally by iacopPBK / DENEB1312.

Weights of the types Q4_K, Q5_K, Q6_K, Q8_0, Q5_1, IQ4_NL and MXFP4 are converted on upload into separate
planes for quants and scales, which the mat-vec and GEMM kernels in this folder read directly.
Only 2D weights used as src0 of MUL_MAT are repacked. MoE expert weights, embeddings and all other
uses stay in the canonical layout.

- `--no-repack` or `GGML_CUDA_REPACK=0`: turn it off
- `GGML_CUDA_REPACK_DENSE_FUSION=1`: experimental, fuse up/gate/GLU for K-quants and IQ4_NL at one token

Differences to the original: no MUL_MAT_ID path, no tensor parallelism, no separate activation cache
(rows converted by the producing norm are reused through `ggml_cuda_convert_lookup` instead).

Test: `tests/gfx906/test-repack.cpp` compares the GPU results with the CPU backend.

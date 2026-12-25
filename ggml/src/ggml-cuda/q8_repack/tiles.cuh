// Weights in 64-row tiles (gfx906), see tiles-*.cu. Whether a tensor uses them follows from type and shape alone,
// see ggml_cuda_repack_tensor_tiled(). A tiled tensor has the same size as in the canonical layout.
#pragma once

#include "../common.cuh"
#include "../common-context.cuh"
#include "../mm.cuh"

#define GGML_CUDA_TILES_DECL(family) \
    void ggml_cuda_##family##_tiles_upload(const ggml_tensor * tensor, const void * src, cudaStream_t stream); \
    bool ggml_cuda_##family##_tiles_can_fuse_gate(const ggml_tensor * up, const ggml_tensor * gate, int64_t ncols_dst); \
    bool ggml_cuda_##family##_tiles_can_run(const ggml_tensor * src0, const ggml_tensor * src1, \
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr); \
    void ggml_cuda_mul_mat_##family##_tiles(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, \
        const ggml_tensor * src1, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

GGML_CUDA_TILES_DECL(kquant)
GGML_CUDA_TILES_DECL(q4)
GGML_CUDA_TILES_DECL(q8)

// Converts the canonical device copy src into the tiles of tensor.
void ggml_cuda_tiles_upload(const ggml_tensor * tensor, const void * src, cudaStream_t stream);

// Whether src0, a tiled tensor or a view of whole rows of one, can be read by the tile kernels.
bool ggml_cuda_tiles_readable(const ggml_tensor * src0);

void ggml_cuda_mul_mat_tiles(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

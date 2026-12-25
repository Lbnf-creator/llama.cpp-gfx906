// Public API for the repacked-weight matmul path (gfx906, MUL_MAT and MUL_MAT_ID).
// Ported from https://github.com/mxxm-t/mx-llama.cpp
#pragma once

#include "../common.cuh"
#include "../common-context.cuh"
#include "../mm.cuh"

#if defined(GGML_USE_MUSA)

inline bool ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_type_t) {
    return false;
}

inline ggml_backend_buffer_type_t ggml_backend_cuda_repack_buffer_type(int) {
    return nullptr;
}

inline bool ggml_cuda_repack_tensor_supported(const ggml_tensor *) {
    return false;
}

inline bool ggml_cuda_repack_mul_mat_should_fire(const ggml_tensor *) {
    return false;
}

inline bool ggml_cuda_repack_tensor_tiled(const ggml_tensor *) {
    return false;
}

inline bool ggml_cuda_repack_try_fuse_glu_tiles(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

inline void ggml_cuda_repack_set_tensor_async(
        int, cudaStream_t, ggml_tensor *, const void *, size_t, size_t) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline void ggml_cuda_repack_async_release(int) {
}

inline bool ggml_cuda_repack_try_release_scratch(int) {
    return false;
}

inline bool ggml_cuda_repack_mmv_fusion_supported(const ggml_tensor *) {
    return false;
}

inline void ggml_cuda_mul_mat_repacked(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline void ggml_cuda_mul_mat_id_repacked(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline bool ggml_cuda_repack_try_fuse_glu_id(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

inline void ggml_cuda_mul_mat_vec_repacked_fused(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_cuda_mm_fusion_args_host *) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

#else

bool ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_type_t buft);

ggml_backend_buffer_type_t ggml_backend_cuda_repack_buffer_type(int device);

bool ggml_cuda_repack_tensor_supported(const ggml_tensor * t);

bool ggml_cuda_repack_mul_mat_should_fire(const ggml_tensor * src0);

// Whether the tensor is stored in 64-row tiles (tiles-*.cu) and not in planes. Depends on type and shape only.
// GGML_CUDA_REPACK_TILES=0 goes back to the planes.
bool ggml_cuda_repack_tensor_tiled(const ggml_tensor * t);

// Computes glu(gate * src1, up * src1) in one launch if both weights are tiled and a kernel exists for this batch size.
bool ggml_cuda_repack_try_fuse_glu_tiles(ggml_backend_cuda_context & ctx,
    const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * src1, ggml_tensor * glu);

// Async-upload path: canonical chunks stage into per-device scratch and the
// device-side repack kernel runs when the tensor completes. The scratch is
// released on the first graph compute after a load.
void ggml_cuda_repack_set_tensor_async(int device, cudaStream_t stream,
    ggml_tensor * tensor, const void * data, size_t offset, size_t size);
void ggml_cuda_repack_async_release(int device);
// Frees the device scratch early when no tensor upload is in progress, and returns whether any VRAM was released.
bool ggml_cuda_repack_try_release_scratch(int device);

// The fused single-token MMV admits Q8_0 and MXFP4. GGML_CUDA_REPACK_DENSE_FUSION=1 adds the K-quants and IQ4_NL.
bool ggml_cuda_repack_mmv_fusion_supported(const ggml_tensor * src0);

void ggml_cuda_mul_mat_repacked(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Expert weights, repacked only with GGML_CUDA_REPACK_MOE=1.
void ggml_cuda_mul_mat_id_repacked(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// Computes glu(gate * src1, up * src1) of the experts in one launch if both weights are repacked and the batch is narrow.
bool ggml_cuda_repack_try_fuse_glu_id(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
    const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu);

void ggml_cuda_mul_mat_vec_repacked_fused(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion);

#endif

// MUL_MAT_ID on expert weights in the plane layout (GGML_CUDA_REPACK_MOE=1).
// Kernel choice and geometries from https://github.com/mxxm-t/mx-llama.cpp, the kernels are the ones of the dense path.
//
// Skipped slots (id -1) are not supported. Only the MoE cache produces them, its slot banks are never repacked.
#include "repack.cuh"
#include "repack-common.cuh"
#include "repack-kernels.cuh"
#include "../quantize.cuh"
#include "../mmq.cuh"
#include "mmid-bounds.cuh"

struct repack_id_args {
    const uint8_t * w;
    float *         dst;
    uint32_t        ne00;
    uint32_t        ne01;
    uint32_t        n_expert;
    uint32_t        n_cols;     // rows of src1
    uint32_t        nchannels_y;
    size_t          expert_stride;
    uint32_t        x_stride;   // q8_1 blocks per row of src1
    uint32_t        dst_s1;
    int64_t         n_tokens;
    int64_t         n_assign;   // tokens * used experts
};

static repack_id_args repack_id_prepare(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    GGML_ASSERT(src0->view_src == nullptr);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(ids->nb[0]  == sizeof(int32_t));
    GGML_ASSERT(src1->ne[0] == src0->ne[0]);
    GGML_ASSERT(src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(src1->nb[2] == src1->nb[1] * src1->ne[1]);
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));
    GGML_ASSERT(dst->nb[2]  == dst->nb[1] * dst->ne[1]);

    repack_id_args a;
    a.w             = (const uint8_t *) src0->data;
    a.dst           = (float *) dst->data;
    a.ne00          = src0->ne[0];
    a.ne01          = src0->ne[1];
    a.n_expert      = src0->ne[2];
    a.n_cols        = src1->ne[1] * src1->ne[2];
    a.nchannels_y   = src1->ne[1];
    a.expert_stride = repack_gcn_nbytes(src0->type, src0->ne[0], src0->ne[1]);
    a.x_stride      = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING) / QK8_1;
    a.dst_s1        = dst->nb[1] / sizeof(float);
    a.n_tokens      = ids->ne[1];
    a.n_assign      = ids->ne[0] * ids->ne[1];
    return a;
}

// the assignments (token, used expert) sorted by expert
struct repack_id_routing {
    ggml_cuda_pool_alloc<int32_t> ids_src1;
    ggml_cuda_pool_alloc<int32_t> ids_dst;
    ggml_cuda_pool_alloc<int32_t> expert_bounds;

    repack_id_routing(ggml_backend_cuda_context & ctx, const repack_id_args & a, const ggml_tensor * src1, const ggml_tensor * ids) :
            ids_src1(ctx.pool(), a.n_assign), ids_dst(ctx.pool(), a.n_assign), expert_bounds(ctx.pool(), a.n_expert + 1) {
        ggml_cuda_launch_mm_ids_bounds_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            a.n_expert, a.n_tokens, ids->ne[0], src1->ne[1], ids->nb[1] / sizeof(int32_t), src1->nb[2] / src1->nb[1], false, ctx.stream());
        CUDA_CHECK(cudaGetLastError());
    }
};

template <ggml_type WT>
static void repack_id_gemm(ggml_backend_cuda_context & ctx, const repack_id_args & a, const repack_id_routing & r, const block_q8_1 * xq) {
    cudaStream_t stream = ctx.stream();

    // The 64 column tile runs in fewer waves at once than the 32 column one, so it only pays if every expert can fill it twice.
    constexpr int bn_64 = 64 * MMQ_RP_Q8_TN;
    constexpr int bn_32 = 32;
    const bool narrow = a.n_assign < (int64_t) 2 * bn_64 * a.n_expert;

    // upper bound, the kernels return for the blocks after the last tile
    const int64_t max_tiles = a.n_assign / (narrow ? bn_32 : bn_64) + a.n_expert;
    ggml_cuda_pool_alloc<int32_t>          tile_off (ctx.pool(), a.n_expert + 1);
    ggml_cuda_pool_alloc<repack_tile_meta> tile_meta(ctx.pool(), max_tiles);
    const dim3 grid((a.ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);

    if (narrow) {
        repack_tile_off<bn_32><<<1, 1, 0, stream>>>(r.expert_bounds.ptr, tile_off.get(), tile_meta.get(), a.n_expert);
        mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, WT><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
            a.w, xq, a.dst, a.ne00, a.ne01, a.n_cols, r.ids_src1.ptr, r.ids_dst.ptr, r.expert_bounds.ptr, tile_off.get(), tile_meta.get(),
            a.n_expert, a.expert_stride, a.dst_s1);
    } else {
        repack_tile_off<bn_64><<<1, 1, 0, stream>>>(r.expert_bounds.ptr, tile_off.get(), tile_meta.get(), a.n_expert);
        mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, WT><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
            a.w, xq, a.dst, a.ne00, a.ne01, a.n_cols, r.ids_src1.ptr, r.ids_dst.ptr, r.expert_bounds.ptr, tile_off.get(), tile_meta.get(),
            a.n_expert, a.expert_stride, a.dst_s1);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type WT>
static void repack_id_mul_mat(ggml_backend_cuda_context & ctx, const repack_id_args & a,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids) {
    cudaStream_t  stream = ctx.stream();
    const int64_t ne10_padded = (int64_t) a.x_stride * QK8_1;

    if (a.n_tokens == 1) {
        ggml_cuda_pool_alloc<block_q8_1> own;
        const block_q8_1 * xq = repack_quantize_src1_q8_1(ctx, src1, ne10_padded, own, stream);
        const dim3 grid((a.ne01 + 63) / 64, a.n_assign, 1);
        if constexpr (WT == GGML_TYPE_Q8_0) {
            mul_mat_vec_q8_0_repacked<64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                a.w, xq, a.dst, a.ne00, a.ne01, (const int32_t *) ids->data, nullptr, nullptr, a.n_expert, a.nchannels_y,
                a.expert_stride, a.x_stride, a.dst_s1, nullptr, nullptr, nullptr, GGML_GLU_OP_REGLU);
        } else {
            mul_mat_vec_rp<WT, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                a.w, xq, a.dst, a.ne00, a.ne01, (const int32_t *) ids->data, a.nchannels_y,
                a.expert_stride, a.x_stride, a.dst_s1, nullptr, nullptr, nullptr, GGML_GLU_OP_REGLU);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const repack_id_routing r(ctx, a, src1, ids);

    if (a.n_tokens <= MMQ_RP_Q8_MOE_MMV_MAX_TOKENS) {
        // one mat-vec per assignment, a GEMM tile per active expert would be nearly empty
        ggml_cuda_pool_alloc<block_q8_1> own;
        const block_q8_1 * xq = repack_quantize_src1_q8_1(ctx, src1, ne10_padded, own, stream);
        const dim3 grid((a.ne01 + 3) / 4, a.n_assign, 1);
        mul_mat_vec_repacked_id1<4, 2, 2, WT><<<grid, 128, 0, stream>>>(
            a.w, xq, a.dst, a.ne00, a.ne01, r.ids_src1.ptr, r.ids_dst.ptr, r.expert_bounds.ptr, a.n_expert,
            a.expert_stride, a.x_stride, a.dst_s1);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t s11 = src1->nb[1] / sizeof(float);
    ggml_cuda_pool_alloc<block_q8_1_mmq_h> xq(ctx.pool(), a.n_cols * (ne10_padded / (4 * QK8_1)));
    quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, xq.get(), src0->type, src1->ne[0], s11, s11 * a.n_cols, s11 * a.n_cols,
        ne10_padded, a.n_cols, 1, 1, stream);
    repack_id_gemm<WT>(ctx, a, r, (const block_q8_1 *) xq.get());
}

void ggml_cuda_mul_mat_id_repacked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    const repack_id_args a = repack_id_prepare(src0, src1, ids, dst);
    switch (src0->type) {
        case GGML_TYPE_Q4_K:   repack_id_mul_mat<GGML_TYPE_Q4_K>  (ctx, a, src0, src1, ids); break;
        case GGML_TYPE_Q5_K:   repack_id_mul_mat<GGML_TYPE_Q5_K>  (ctx, a, src0, src1, ids); break;
        case GGML_TYPE_Q6_K:   repack_id_mul_mat<GGML_TYPE_Q6_K>  (ctx, a, src0, src1, ids); break;
        case GGML_TYPE_Q8_0:   repack_id_mul_mat<GGML_TYPE_Q8_0>  (ctx, a, src0, src1, ids); break;
        case GGML_TYPE_Q5_1:   repack_id_mul_mat<GGML_TYPE_Q5_1>  (ctx, a, src0, src1, ids); break;
        case GGML_TYPE_IQ4_NL: repack_id_mul_mat<GGML_TYPE_IQ4_NL>(ctx, a, src0, src1, ids); break;
        case GGML_TYPE_MXFP4:  repack_id_mul_mat<GGML_TYPE_MXFP4> (ctx, a, src0, src1, ids); break;
        default: GGML_ABORT("unsupported repack type");
    }
}

template <ggml_type WT>
static void repack_id_glu(ggml_backend_cuda_context & ctx, const repack_id_args & a, const uint8_t * w_gate, const ggml_glu_op glu_op,
        const ggml_tensor * src1, const ggml_tensor * ids) {
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<block_q8_1> own;
    const block_q8_1 * xq = repack_quantize_src1_q8_1(ctx, src1, (int64_t) a.x_stride * QK8_1, own, stream);

    if (a.n_tokens > 1) {
        const repack_id_routing r(ctx, a, src1, ids);
        const dim3 grid((a.ne01 + 3) / 4, a.n_assign, 1);
        mul_mat_vec_repacked_id1_fused<4, 4, 1, WT><<<grid, 256, 0, stream>>>(
            a.w, xq, a.dst, a.ne00, a.ne01, r.ids_src1.ptr, r.ids_dst.ptr, r.expert_bounds.ptr, a.n_expert,
            a.expert_stride, a.x_stride, a.dst_s1, w_gate, nullptr, nullptr, glu_op);
    } else {
        const dim3 grid((a.ne01 + 7) / 8, a.n_assign, 1);
        if constexpr (WT == GGML_TYPE_Q8_0) {
            mul_mat_vec_q8_0_repacked<8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
                a.w, xq, a.dst, a.ne00, a.ne01, (const int32_t *) ids->data, nullptr, nullptr, a.n_expert, a.nchannels_y,
                a.expert_stride, a.x_stride, a.dst_s1, w_gate, nullptr, nullptr, glu_op);
        } else {
            mul_mat_vec_rp<WT, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
                a.w, xq, a.dst, a.ne00, a.ne01, (const int32_t *) ids->data, a.nchannels_y,
                a.expert_stride, a.x_stride, a.dst_s1, w_gate, nullptr, nullptr, glu_op);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_repack_try_fuse_glu_id(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu) {
    if (ids->ne[1] > MMQ_RP_Q8_MOE_MMV_MAX_TOKENS || up->type != gate->type || !ggml_are_same_shape(up, gate) ||
            !ggml_cuda_repack_mul_mat_should_fire(up) || !ggml_cuda_repack_mul_mat_should_fire(gate)) {
        return false;
    }
    const repack_id_args a      = repack_id_prepare(up, src1, ids, glu);
    const uint8_t *      w_gate = (const uint8_t *) gate->data;
    const ggml_glu_op    glu_op = ggml_get_glu_op(glu);
    switch (up->type) {
        case GGML_TYPE_Q4_K:   repack_id_glu<GGML_TYPE_Q4_K>  (ctx, a, w_gate, glu_op, src1, ids); return true;
        case GGML_TYPE_Q5_K:   repack_id_glu<GGML_TYPE_Q5_K>  (ctx, a, w_gate, glu_op, src1, ids); return true;
        case GGML_TYPE_Q6_K:   repack_id_glu<GGML_TYPE_Q6_K>  (ctx, a, w_gate, glu_op, src1, ids); return true;
        case GGML_TYPE_Q8_0:   repack_id_glu<GGML_TYPE_Q8_0>  (ctx, a, w_gate, glu_op, src1, ids); return true;
        case GGML_TYPE_IQ4_NL: repack_id_glu<GGML_TYPE_IQ4_NL>(ctx, a, w_gate, glu_op, src1, ids); return true;
        case GGML_TYPE_MXFP4:  repack_id_glu<GGML_TYPE_MXFP4> (ctx, a, w_gate, glu_op, src1, ids); return true;
        default: return false; // Q5_1 has no fused kernel
    }
}

// Dispatch between the tile families, see tiles.cuh.
#include "repack.cuh"
#include "tiles.cuh"

void ggml_cuda_tiles_upload(const ggml_tensor * tensor, const void * src, cudaStream_t stream) {
    switch (tensor->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1: ggml_cuda_q4_tiles_upload(tensor, src, stream);     break;
        case GGML_TYPE_Q8_0: ggml_cuda_q8_tiles_upload(tensor, src, stream);     break;
        default:             ggml_cuda_kquant_tiles_upload(tensor, src, stream); break;
    }
}

static bool ggml_cuda_tiles_can_run(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_cuda_mm_fusion_args_host * fusion) {
    switch (src0->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1: return ggml_cuda_q4_tiles_can_run(src0, src1, fusion);
        case GGML_TYPE_Q8_0: return ggml_cuda_q8_tiles_can_run(src0, src1, fusion);
        default:             return ggml_cuda_kquant_tiles_can_run(src0, src1, fusion);
    }
}

static void ggml_cuda_tiles_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    switch (src0->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1: ggml_cuda_mul_mat_q4_tiles(ctx, src0, src1, dst, fusion);     break;
        case GGML_TYPE_Q8_0: ggml_cuda_mul_mat_q8_tiles(ctx, src0, src1, dst, fusion);     break;
        default:             ggml_cuda_mul_mat_kquant_tiles(ctx, src0, src1, dst, fusion); break;
    }
}

bool ggml_cuda_tiles_readable(const ggml_tensor * src0) {
    // one F32 column is the least restrictive src1, so this only checks the rows of src0
    ggml_tensor x = {};
    x.type  = GGML_TYPE_F32;
    x.ne[0] = src0->ne[0];
    x.nb[0] = sizeof(float);
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        x.ne[i] = 1;
        x.nb[i] = x.nb[i - 1] * x.ne[i - 1];
    }
    return ggml_cuda_tiles_can_run(src0, &x, nullptr);
}

void ggml_cuda_mul_mat_tiles(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    if (ggml_cuda_tiles_can_run(src0, src1, nullptr)) {
        ggml_cuda_tiles_run(ctx, src0, src1, dst, nullptr);
        return;
    }
    // the GEMM kernels take one matrix at a time
    for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < src1->ne[2]; i2++) {
            ggml_tensor x = *src1;
            ggml_tensor y = *dst;
            x.data = (char *) src1->data + i3*src1->nb[3] + i2*src1->nb[2];
            y.data = (char *) dst->data  + i3*dst->nb[3]  + i2*dst->nb[2];
            x.ne[2] = x.ne[3] = y.ne[2] = y.ne[3] = 1;
            GGML_ASSERT(ggml_cuda_tiles_can_run(src0, &x, nullptr));
            ggml_cuda_tiles_run(ctx, src0, &x, &y, nullptr);
        }
    }
}

bool ggml_cuda_repack_try_fuse_glu_tiles(ggml_backend_cuda_context & ctx,
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * src1, ggml_tensor * glu) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_REPACK_TILES_FUSION");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || up->type != gate->type || src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) ||
            glu->type != GGML_TYPE_F32) {
        return false;
    }
    bool ok = false;
    switch (up->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1: ok = ggml_cuda_q4_tiles_can_fuse_gate(up, gate, src1->ne[1]);     break;
        case GGML_TYPE_Q8_0: ok = ggml_cuda_q8_tiles_can_fuse_gate(up, gate, src1->ne[1]);     break;
        default:             ok = ggml_cuda_kquant_tiles_can_fuse_gate(up, gate, src1->ne[1]); break;
    }
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.gate      = gate;
    fusion.glu_op    = ggml_get_glu_op(glu);
    fusion.glu_limit = ggml_get_op_params_f32(glu, 3);
    if (!ok || !ggml_cuda_tiles_can_run(up, src1, &fusion)) {
        return false;
    }
    ggml_cuda_tiles_run(ctx, up, src1, glu, &fusion);
    return true;
}

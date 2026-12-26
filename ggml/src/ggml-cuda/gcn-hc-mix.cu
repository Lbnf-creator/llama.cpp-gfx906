#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "fusion.cuh"
#include "gcn-hc-mix.cuh"
#include "mmvq.cuh"
#include "quantize-types.cuh"
#include "vecdotq.cuh"
#include "q8_repack/repack.cuh"

#include <cstdlib>
#include <type_traits>

bool ggml_cuda_gcn_hc_mix_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_GCN_HC_MIX");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

#if defined(GGML_USE_HIP)

static constexpr int HC_TILE   = 64;  // rows of a weight tile
static constexpr int HC_LO     = 256; // rank of the mix
static constexpr int HC_LO_B   = HC_LO / QK8_1;
static constexpr int HC_N      = 4;   // residual streams
static constexpr int HC_SPLIT  = 2;   // waves per stream, each takes half of the weight columns
static constexpr int HC_DOWN_T = 256; // threads per row of the down projection

struct __attribute__((packed, aligned(2))) hc_q8_words {
    uint32_t v[8];
};

// dst[row] = scale * dot(w[row], y), Q8_0 weights in the canonical layout
template <int NC>
__launch_bounds__(HC_DOWN_T, 1)
static __global__ void gcn_hc_down(
        const char * __restrict__ w, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
        const int nb, const int stride_y, const int stride_dst, const float scale) {
#if defined(GCN)
    const int row = blockIdx.x;
    const block_q8_0 * wr = (const block_q8_0 *) (w + (size_t) row * nb * sizeof(block_q8_0));

    float acc[NC] = { 0.0f };
    for (int kb = threadIdx.x; kb < nb; kb += HC_DOWN_T) {
        const hc_q8_words q  = *(const hc_q8_words *) wr[kb].qs;
        const float       wd = __half2float(wr[kb].d);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1 & b  = y[c*stride_y + kb];
            const int *        yq = (const int *) b.qs;
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sumi = ggml_cuda_dp4a((int) q.v[k], yq[k], sumi);
            }
            acc[c] = fmaf(wd * __low2float(b.ds), (float) sumi, acc[c]);
        }
    }

    __shared__ float s_red[NC][HC_DOWN_T/HC_TILE];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float sum = block_reduce<block_reduce_method::SUM, HC_DOWN_T>(acc[c], s_red[c]);
        if (threadIdx.x == 0) {
            dst[c*stride_dst + row] = scale * sum;
        }
    }
#else
    GGML_UNUSED_VARS(w, y, dst, nb, stride_y, stride_dst, scale);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

// dst[i] = scale * sum_h x[h][i] * sigmoid(dot(w[h*n_embd + i], silu(lo))), Q8_0 weights in 64-row tiles.
// A block computes 64 values of dst, its waves are the streams times two halves of the columns.
template <int NC>
__launch_bounds__(HC_TILE*HC_N*HC_SPLIT, 1)
static __global__ void gcn_hc_up_mix(
        const char * __restrict__ w, const float * __restrict__ lo, const float * __restrict__ x, float * __restrict__ dst,
        const int n_embd, const int stride_lo, const int stride_x, const int stride_dst, const float scale) {
#if defined(GCN)
    constexpr size_t blk_bytes = HC_TILE * sizeof(block_q8_0);

    const int lane   = threadIdx.x;
    const int stream = __builtin_amdgcn_readfirstlane(threadIdx.y) / HC_SPLIT;
    const int split  = __builtin_amdgcn_readfirstlane(threadIdx.y) % HC_SPLIT;
    const int i0     = blockIdx.x * HC_TILE + lane;

    __shared__ int   s_q[NC][HC_LO/4];
    __shared__ float s_d[NC][HC_LO_B];
    __shared__ float s_sum[HC_N*HC_SPLIT][NC][HC_TILE];

    const int slab = stream * (n_embd / HC_TILE) + blockIdx.x;
    const char * tb = w + (size_t) slab * HC_LO_B * blk_bytes;

    // quantize silu(lo) like quantize_q8_1, 4 values per lane, one wave per token
    const int c_q = threadIdx.y;
    if (c_q < NC) {
        const float4 v0 = ((const float4 *) (lo + c_q*stride_lo))[lane];
        const float4 v  = make_float4(v0.x / (1.0f + expf(-v0.x)), v0.y / (1.0f + expf(-v0.y)),
                                      v0.z / (1.0f + expf(-v0.z)), v0.w / (1.0f + expf(-v0.w)));
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<8>(amax);
        const float d = amax / 127.0f;
        uint32_t q = 0;
        if (amax != 0.0f) {
            q = ((uint32_t) (uint8_t) (int8_t) roundf(v.x / d))       | ((uint32_t) (uint8_t) (int8_t) roundf(v.y / d) << 8) |
                ((uint32_t) (uint8_t) (int8_t) roundf(v.z / d) << 16) | ((uint32_t) (uint8_t) (int8_t) roundf(v.w / d) << 24);
        }
        s_q[c_q][lane] = (int) q;
        if (lane % 8 == 0) {
            s_d[c_q][lane/8] = d;
        }
    }

    // the weights do not depend on LDS, so fetch them before the barrier
    uint4 wl[HC_LO_B/HC_SPLIT];
    uint4 wh[HC_LO_B/HC_SPLIT];
    float wd[HC_LO_B/HC_SPLIT];
#pragma unroll
    for (int k = 0; k < HC_LO_B/HC_SPLIT; ++k) {
        const char * b = tb + (size_t) (split*(HC_LO_B/HC_SPLIT) + k) * blk_bytes;
        wl[k] = ((const uint4 *)    b)[lane];
        wh[k] = ((const uint4 *)    (b + 1024))[lane];
        wd[k] = __half2float(__ushort_as_half(((const uint16_t *) (b + 2048))[lane]));
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < HC_LO_B/HC_SPLIT; ++k) {
            const int kb = split*(HC_LO_B/HC_SPLIT) + k;
            const int * yq = &s_q[c][kb*8];
            int sumi = 0;
            sumi = ggml_cuda_dp4a((int) wl[k].x, yq[0], sumi);
            sumi = ggml_cuda_dp4a((int) wl[k].y, yq[1], sumi);
            sumi = ggml_cuda_dp4a((int) wl[k].z, yq[2], sumi);
            sumi = ggml_cuda_dp4a((int) wl[k].w, yq[3], sumi);
            sumi = ggml_cuda_dp4a((int) wh[k].x, yq[4], sumi);
            sumi = ggml_cuda_dp4a((int) wh[k].y, yq[5], sumi);
            sumi = ggml_cuda_dp4a((int) wh[k].z, yq[6], sumi);
            sumi = ggml_cuda_dp4a((int) wh[k].w, yq[7], sumi);
            acc = fmaf(wd[k] * s_d[c][kb], (float) sumi, acc);
        }
        s_sum[threadIdx.y][c][lane] = acc;
    }
    __syncthreads();

    // one wave per token again
    if (threadIdx.y < NC) {
        const int c = threadIdx.y;
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < HC_N; ++h) {
            float g = s_sum[h*HC_SPLIT][c][lane];
#pragma unroll
            for (int s = 1; s < HC_SPLIT; ++s) {
                g += s_sum[h*HC_SPLIT + s][c][lane];
            }
            sum += x[c*stride_x + h*n_embd + i0] * (1.0f / (1.0f + expf(-g)));
        }
        dst[c*stride_dst + i0] = scale * sum;
    }
#else
    GGML_UNUSED_VARS(w, lo, x, dst, n_embd, stride_lo, stride_x, stride_dst, scale);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

static_assert(HC_N*HC_SPLIT >= MMVQ_MAX_BATCH_SIZE, "one wave per token");

template <typename F>
static void hc_switch_nc(const int nc, F && f) {
    switch (nc) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        case 8: f(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("fatal error");
    }
}

static bool hc_in_repack_buffer(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer != nullptr && ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_get_type(base->buffer));
}

int ggml_cuda_try_fuse_gcn_hc_mix(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    static constexpr int MAX_NODES = 12;

    ggml_tensor * down = cgraph->nodes[i];
    if (down->op != GGML_OP_MUL_MAT || down->src[0]->type != GGML_TYPE_Q8_0 || !ggml_cuda_gcn_hc_mix_enabled() ||
            !GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[ctx.device].cc)) {
        return 0;
    }

    const ggml_op expected[] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    constexpr int n_ops = sizeof(expected)/sizeof(expected[0]);
    int idxs[n_ops];
    int j = i;
    for (int k = 0; k < n_ops; ++k, ++j) {
        // the views of other tensors can be in between
        while (j < cgraph->n_nodes && j < i + MAX_NODES && cgraph->nodes[j]->op != expected[k] &&
                (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE)) {
            ++j;
        }
        if (j >= cgraph->n_nodes || j >= i + MAX_NODES || cgraph->nodes[j]->op != expected[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    const int outputs[] = { idxs[1], idxs[6] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_ops, expected, outputs, 2)) {
        return 0;
    }

    ggml_tensor *       scaled = cgraph->nodes[idxs[1]];
    const ggml_tensor * lo     = cgraph->nodes[idxs[2]];
    const ggml_tensor * silu   = cgraph->nodes[idxs[3]];
    const ggml_tensor * up     = cgraph->nodes[idxs[4]];
    const ggml_tensor * gate   = cgraph->nodes[idxs[5]];
    ggml_tensor *       pre    = cgraph->nodes[idxs[6]];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * xn     = down->src[1];
    const ggml_tensor * x      = pre->src[0];

    if (scaled->src[0] != down || lo->view_src != scaled || lo->view_offs != 0 || silu->src[0] != lo ||
            ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || up->src[1] != silu || gate->src[0] != up || pre->src[1] != gate ||
            ggml_get_op_params_i32(pre, 1) == 0 || ggml_get_op_params_f32(scaled, 1) != 0.0f) {
        return 0;
    }

    const int64_t nt     = xn->ne[1];
    const int64_t n_embd = pre->ne[0];
    const int64_t n_down = w_down->ne[1];

    for (const ggml_tensor * t : { (const ggml_tensor *) scaled, xn, x, (const ggml_tensor *) pre }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    if (nt < 1 || nt > MMVQ_MAX_BATCH_SIZE || !ggml_is_matrix(xn) || !ggml_is_matrix(w_down) || !ggml_is_matrix(w_up) ||
            hc_in_repack_buffer(w_down) || !ggml_is_contiguous(w_down) || w_down->ne[0] % QK8_0 != 0 || n_down < HC_LO ||
            w_up->type != GGML_TYPE_Q8_0 || w_up->view_src != nullptr || !hc_in_repack_buffer(w_up) || !ggml_cuda_repack_tensor_tiled(w_up) ||
            w_up->ne[0] != HC_LO || n_embd % HC_TILE != 0 || w_up->ne[1] != HC_N*n_embd ||
            lo->ne[0] != HC_LO || lo->ne[1] != nt || lo->nb[1] != scaled->nb[1] ||
            x->ne[0] != n_embd || x->ne[1] != HC_N || x->ne[2] != nt || x->ne[3] != 1 ||
            gate->ne[0] != n_embd || gate->ne[1] != HC_N || gate->ne[2] != nt || pre->ne[1] != nt) {
        return 0;
    }

    // the q8_1 rows that the norm wrote, there is nothing to gain without them
    const block_q8_1 * y = (const block_q8_1 *) ggml_cuda_convert_lookup(ctx, xn, GGML_TYPE_Q8_1);
    if (y == nullptr || ggml_cuda_tensors_overlap(scaled, xn) || ggml_cuda_tensors_overlap(pre, scaled) || ggml_cuda_tensors_overlap(pre, x)) {
        return 0;
    }
    // float4 loads
    const int stride_lo = scaled->nb[1] / sizeof(float);
    if (stride_lo % 4 != 0 || (uintptr_t) scaled->data % sizeof(float4) != 0) {
        return 0;
    }

    cudaStream_t cs = ctx.stream();
    hc_switch_nc((int) nt, [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        gcn_hc_down<NC><<<dim3(n_down, 1, 1), dim3(HC_DOWN_T, 1, 1), 0, cs>>>(
            (const char *) w_down->data, y, (float *) scaled->data, (int) (w_down->ne[0]/QK8_0), (int) (xn->ne[0]/QK8_1), stride_lo,
            ggml_get_op_params_f32(scaled, 0));
        CUDA_CHECK(cudaGetLastError());
        gcn_hc_up_mix<NC><<<dim3(n_embd/HC_TILE, 1, 1), dim3(HC_TILE, HC_N*HC_SPLIT, 1), 0, cs>>>(
            (const char *) w_up->data, (const float *) scaled->data, (const float *) x->data, (float *) pre->data,
            (int) n_embd, stride_lo, (int) (x->nb[2]/sizeof(float)), (int) (pre->nb[1]/sizeof(float)), ggml_get_op_params_f32(pre, 0));
        CUDA_CHECK(cudaGetLastError());
    });
    return idxs[n_ops - 1] - i;
}

#else

int ggml_cuda_try_fuse_gcn_hc_mix(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

#endif // defined(GGML_USE_HIP)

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

static bool gcn_shexp_enabled(const int device) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_GCN_SHEXP");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled && ggml_cuda_gcn_hc_mix_enabled() && GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[device].cc);
}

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

    __shared__ float s_red[NC][HC_DOWN_T/WARP_SIZE]; // block_reduce works in groups of WARP_SIZE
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
        block_q8_1 * __restrict__ dst_q8, const int n_embd, const int stride_lo, const int stride_x, const int stride_dst,
        const float scale) {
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
        const float res = scale * sum;
        dst[c*stride_dst + i0] = res;
        if (dst_q8 != nullptr) {
            // the same rows as quantize_q8_1
            const float  d = warp_reduce_max<QK8_1>(fabsf(res)) / 127.0f;
            const int8_t q = d == 0.0f ? 0 : (int8_t) roundf(res / d);
            const int  isum = warp_reduce_sum<QK8_1>((int) q);
            block_q8_1 & b = dst_q8[(c*n_embd + i0) / QK8_1];
            b.qs[i0 % QK8_1] = q;
            if (i0 % QK8_1 == 0) {
                b.ds = make_half2(d, d * isum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, lo, x, dst, dst_q8, n_embd, stride_lo, stride_x, stride_dst, scale);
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

    if (ggml_get_src_scale(down, 0) || ggml_get_src_scale(down, 1) || ggml_get_src_scale(up, 0) || ggml_get_src_scale(up, 1) ||
            scaled->src[0] != down || lo->view_src != scaled || lo->view_offs != 0 || silu->src[0] != lo ||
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

    ggml_tensor * scratch = nullptr;
    if (gcn_shexp_enabled(ctx.device) && ctx.curr_stream_no == 0) {
        scratch = ggml_cuda_convert_scratch(pre);
        if (scratch != nullptr && (n_embd % MATRIX_ROW_PADDING != 0 ||
                nt * (n_embd/QK8_1) * (int64_t) sizeof(block_q8_1) > (int64_t) ggml_nbytes(scratch) ||
                ggml_cuda_tensors_overlap(scratch, scaled) || ggml_cuda_tensors_overlap(scratch, x) || ggml_cuda_tensors_overlap(scratch, pre))) {
            scratch = nullptr;
        }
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
            scratch ? (block_q8_1 *) scratch->data : nullptr, (int) n_embd, stride_lo, (int) (x->nb[2]/sizeof(float)), (int) (pre->nb[1]/sizeof(float)), ggml_get_op_params_f32(pre, 0));
        CUDA_CHECK(cudaGetLastError());
    });
    if (scratch != nullptr) {
        ctx.convert_scratch_set(scratch, nt, GGML_TYPE_Q8_1);
    }
    return idxs[n_ops - 1] - i;
}

bool ggml_cuda_gcn_hc_pre_converts(const int device, const ggml_tensor * pre) {
    return gcn_shexp_enabled(device) && pre->op == GGML_OP_DSV4_HC_PRE && pre->type == GGML_TYPE_F32 &&
        ggml_get_op_params_i32(pre, 1) != 0 && pre->ne[0] % MATRIX_ROW_PADDING == 0;
}

static constexpr int SE_WAVES = 8;
static constexpr int SE_FF    = 512; // columns of the down projection
static constexpr int SE_FF_B  = SE_FF / QK8_1;

// cur[i] = experts[i] + sigmoid(dot(gate, y)) * dot(w[i], ff), dst[h][i] = residual[h][i] + cur[i] * post_scale*sigmoid(post[h])
// A block computes 64 rows of all streams.
template <int NC>
__launch_bounds__(HC_TILE*SE_WAVES, 1)
static __global__ void gcn_shexp_down_post(
        const char * __restrict__ w, const float * __restrict__ ff, const float * __restrict__ gate, const float * __restrict__ y,
        const float * __restrict__ experts, const float * __restrict__ post, const float * __restrict__ residual, float * __restrict__ dst,
        const int n_embd, const int stride_ff, const int stride_y, const int stride_experts, const int stride_post, const float post_scale) {
#if defined(GCN)
    constexpr size_t blk_bytes = HC_TILE * sizeof(block_q8_0);
    constexpr int    KW        = SE_FF_B / SE_WAVES;

    const int lane = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int i0   = blockIdx.x * HC_TILE + lane;

    __shared__ int   s_q[NC][SE_FF/4];
    __shared__ float s_d[NC][SE_FF_B];
    __shared__ float s_sum[SE_WAVES][NC][HC_TILE];
    __shared__ float s_gate[SE_WAVES][NC];

    // quantize ff like quantize_q8_1, 8 values per lane, one wave per token
    if (wave < NC) {
        const float * f  = ff + wave*stride_ff;
        const float4  v0 = ((const float4 *) f)[2*lane + 0];
        const float4  v1 = ((const float4 *) f)[2*lane + 1];
        const float   v[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            amax = fmaxf(amax, fabsf(v[k]));
        }
        amax = warp_reduce_max<4>(amax);
        const float d = amax / 127.0f;
        uint32_t q[2] = { 0, 0 };
        if (amax != 0.0f) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                q[k/4] |= (uint32_t) (uint8_t) (int8_t) roundf(v[k] / d) << (8*(k % 4));
            }
        }
        s_q[wave][2*lane + 0] = (int) q[0];
        s_q[wave][2*lane + 1] = (int) q[1];
        if (lane % 4 == 0) {
            s_d[wave][lane/4] = d;
        }
    }

    // the gate of the shared expert, one value per token
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float sum = 0.0f;
        for (int k = wave*HC_TILE + lane; k < n_embd/4; k += SE_WAVES*HC_TILE) {
            const float4 a = ((const float4 *) gate)[k];
            const float4 b = ((const float4 *) (y + c*stride_y))[k];
            sum += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
        sum = warp_reduce_sum<HC_TILE>(sum);
        if (lane == 0) {
            s_gate[wave][c] = sum;
        }
    }

    uint4 wl[KW];
    uint4 wh[KW];
    float wd[KW];
#pragma unroll
    for (int k = 0; k < KW; ++k) {
        const char * b = w + ((size_t) blockIdx.x * SE_FF_B + wave*KW + k) * blk_bytes;
        wl[k] = ((const uint4 *)    b)[lane];
        wh[k] = ((const uint4 *)    (b + 1024))[lane];
        wd[k] = __half2float(__ushort_as_half(((const uint16_t *) (b + 2048))[lane]));
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < KW; ++k) {
            const int   kb = wave*KW + k;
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
        s_sum[wave][c][lane] = acc;
    }
    __syncthreads();

    if (wave < NC) {
        const int c = wave;
        float shared = 0.0f;
        float g      = 0.0f;
#pragma unroll
        for (int k = 0; k < SE_WAVES; ++k) {
            shared += s_sum[k][c][lane];
            g      += s_gate[k][c];
        }
        const float cur = experts[c*stride_experts + i0] + shared * (1.0f / (1.0f + expf(-g)));
#pragma unroll
        for (int h = 0; h < HC_N; ++h) {
            const float  p = post_scale * (1.0f / (1.0f + expf(-post[c*stride_post + h])));
            const size_t o = (size_t) (c*HC_N + h)*n_embd + i0;
            dst[o] = cur * p + residual[o];
        }
    }
#else
    GGML_UNUSED_VARS(w, ff, gate, y, experts, post, residual, dst, n_embd, stride_ff, stride_y, stride_experts, stride_post, post_scale);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

struct gcn_shexp_match {
    const ggml_tensor * down;
    const ggml_tensor * gate;
    const ggml_tensor * experts;
    const ggml_tensor * post;
    const ggml_tensor * residual;
    ggml_tensor *       dst;
    float               post_scale;
    int                 last;
};

// only shapes and types, so it gives the same result in graph_optimize and graph_compute
static bool gcn_shexp_find(ggml_cgraph * cgraph, const int i, gcn_shexp_match & m) {
    static constexpr int MAX_NODES = 14;

    const ggml_op expected[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
    constexpr int n_ops = sizeof(expected)/sizeof(expected[0]);
    int idxs[n_ops];
    int j = i;
    for (int k = 0; k < n_ops; ++k, ++j) {
        while (j < cgraph->n_nodes && j < i + MAX_NODES &&
                (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE)) {
            ++j;
        }
        if (j >= cgraph->n_nodes || j >= i + MAX_NODES || cgraph->nodes[j]->op != expected[k]) {
            return false;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_ops, expected, &idxs[n_ops - 1], 1)) {
        return false;
    }

    const ggml_tensor * down  = cgraph->nodes[idxs[0]];
    const ggml_tensor * gate  = cgraph->nodes[idxs[1]];
    const ggml_tensor * sig   = cgraph->nodes[idxs[2]];
    const ggml_tensor * mul   = cgraph->nodes[idxs[3]];
    const ggml_tensor * add   = cgraph->nodes[idxs[4]];
    const ggml_tensor * psig  = cgraph->nodes[idxs[5]];
    const ggml_tensor * scale = cgraph->nodes[idxs[6]];
    ggml_tensor *       dst   = cgraph->nodes[idxs[7]];

    if (ggml_get_src_scale(down, 0) || ggml_get_src_scale(down, 1) || ggml_get_src_scale(gate, 0) || ggml_get_src_scale(gate, 1) ||
            sig->src[0] != gate || mul->src[0] != down || mul->src[1] != sig || add->src[1] != mul || scale->src[0] != psig ||
            dst->src[0] != add || dst->src[2] != scale || dst->src[3] != nullptr ||
            ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || ggml_get_unary_op(psig) != GGML_UNARY_OP_SIGMOID ||
            ggml_get_op_params_f32(scale, 1) != 0.0f) {
        return false;
    }

    m = { down, gate, add->src[0], psig->src[0], dst->src[1], dst, ggml_get_op_params_f32(scale, 0), idxs[7] };

    const ggml_tensor * w      = down->src[0];
    const ggml_tensor * ff     = down->src[1];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * y      = gate->src[1];
    const int64_t n_embd = down->ne[0];
    const int64_t nt     = down->ne[1];

    for (const ggml_tensor * t : { ff, y, m.experts, m.post, m.residual, (const ggml_tensor *) dst, w_gate }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return false;
        }
    }
    return w->type == GGML_TYPE_Q8_0 && w->view_src == nullptr && ggml_is_matrix(w) && w->ne[0] == SE_FF && w->ne[1] == n_embd &&
        n_embd % HC_TILE == 0 && ggml_is_matrix(down) && ggml_is_matrix(ff) && ff->nb[1] % sizeof(float4) == 0 &&
        ggml_nelements(w_gate) == n_embd && w_gate->ne[0] == n_embd && y->ne[0] == n_embd && y->ne[1] == nt && ggml_is_matrix(y) &&
        y->nb[1] % sizeof(float4) == 0 && ggml_are_same_shape(m.experts, down) && ggml_are_same_shape(add, down) &&
        m.post->ne[0] == HC_N && m.post->ne[1] == nt && ggml_is_matrix(m.post) &&
        m.residual->ne[0] == n_embd && m.residual->ne[1] == HC_N && m.residual->ne[2] == nt && m.residual->ne[3] == 1 &&
        ggml_is_contiguous(m.residual) && ggml_is_contiguous(dst) && ggml_are_same_shape(m.residual, dst);
}

void ggml_cuda_gcn_shexp_add_alloc_deps(const int device, ggml_cgraph * cgraph, const int i, ggml_backend_graph_optimize_params * params) {
    gcn_shexp_match m;
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT || !gcn_shexp_enabled(device) || !gcn_shexp_find(cgraph, i, m)) {
        return;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) m.down->src[1], (const ggml_tensor *) m.gate->src[1], m.experts, m.post }) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), m.dst);
    }
}

int ggml_cuda_try_fuse_gcn_shexp(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    gcn_shexp_match m;
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT || cgraph->nodes[i]->ne[1] > MMVQ_MAX_BATCH_SIZE ||
            !gcn_shexp_enabled(ctx.device) || !gcn_shexp_find(cgraph, i, m)) {
        return 0;
    }
    const ggml_tensor * w    = m.down->src[0];
    const ggml_tensor * ff   = m.down->src[1];
    const ggml_tensor * gate = m.gate->src[0];
    const ggml_tensor * y    = m.gate->src[1];
    if (!hc_in_repack_buffer(w) || !ggml_cuda_repack_tensor_tiled(w)) {
        return 0;
    }
    for (const ggml_tensor * t : { ff, gate, y, m.experts, m.post, m.residual }) {
        if (ggml_cuda_tensors_overlap(t, m.dst)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { ff, gate, y }) {
        if ((uintptr_t) t->data % sizeof(float4) != 0) {
            return 0;
        }
    }

    cudaStream_t cs = ctx.stream();
    hc_switch_nc((int) m.down->ne[1], [&](auto nc) {
        gcn_shexp_down_post<decltype(nc)::value><<<dim3(w->ne[1]/HC_TILE, 1, 1), dim3(HC_TILE, SE_WAVES, 1), 0, cs>>>(
            (const char *) w->data, (const float *) ff->data, (const float *) gate->data, (const float *) y->data,
            (const float *) m.experts->data, (const float *) m.post->data, (const float *) m.residual->data, (float *) m.dst->data,
            (int) w->ne[1], (int) (ff->nb[1]/sizeof(float)), (int) (y->nb[1]/sizeof(float)), (int) (m.experts->nb[1]/sizeof(float)),
            (int) (m.post->nb[1]/sizeof(float)), m.post_scale);
        CUDA_CHECK(cudaGetLastError());
    });
    return m.last - i;
}

#else

int ggml_cuda_try_fuse_gcn_hc_mix(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

int ggml_cuda_try_fuse_gcn_shexp(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

void ggml_cuda_gcn_shexp_add_alloc_deps(const int device, ggml_cgraph * cgraph, const int i, ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED_VARS(device, cgraph, i, params);
}

bool ggml_cuda_gcn_hc_pre_converts(const int device, const ggml_tensor * pre) {
    GGML_UNUSED_VARS(device, pre);
    return false;
}

#endif // defined(GGML_USE_HIP)

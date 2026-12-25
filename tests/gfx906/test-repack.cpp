// Compares MUL_MAT and MUL_MAT_ID on repacked weights (gfx906) and on canonical weights with the CPU backend.
// Covers all repacked types and layouts, all kernel widths, whole and chunked uploads, row views, replays and the up/gate/GLU fusion.
// With GGML_CUDA_REPACK_TILES=0 all weights use the planes instead of the 64-row tiles, so run it both ways.
// Exit code: 0 = ok, 1 = mismatch, 2 = no device with a repack buffer type.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct weight_data { std::vector<uint8_t> w, g; };

// a MUL_MAT_ID: n_expert matrices, n_used of them per token, x has 1 or n_used columns per token
struct expert_params { int64_t n_expert = 0, n_used = 0, x_cols = 0; std::vector<int32_t> ids; };

static std::vector<float> run(ggml_backend_t backend, ggml_backend_buffer_type_t wbuft, ggml_type type, int64_t ne0, int64_t ne1,
        int64_t cols, bool glu, bool chunked, bool view, const weight_data & wd, const std::vector<float> & x, bool & ok, const expert_params & ep = {}) {
    const bool id = ep.n_expert > 0;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_context * cg = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_3d(cw, type, ne0, ne1, id ? ep.n_expert : 1);
    ggml_tensor * g = glu ? ggml_new_tensor_3d(cw, type, ne0, ne1, id ? ep.n_expert : 1) : nullptr;
    // the canonical mat-vec reads whole row blocks, with odd row counts it reads (and discards) rows past the weight
    if (!strstr(ggml_backend_buft_name(wbuft), "Repacked")) { ggml_new_tensor_2d(cw, type, ne0, 16); }
    // rows that do not start or end on a tile
    ggml_tensor * wv = view ? ggml_view_2d(cw, w, ne0, ne1 - 101, w->nb[1], 70*w->nb[1]) : w;
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, wbuft);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto upload = [&](ggml_tensor * t, const std::vector<uint8_t> & d) {
        // the odd split point is not aligned to a quant block on purpose
        const size_t cut = chunked ? d.size()/3 + 5 : d.size();
        ggml_backend_tensor_set(t, d.data(), 0, cut);
        if (cut < d.size()) {
            ggml_backend_tensor_set(t, d.data() + cut, cut, d.size() - cut);
        }
    };
    upload(w, wd.w);
    if (g) { upload(g, wd.g); }

    ggml_tensor * xt  = id ? ggml_new_tensor_3d(cg, GGML_TYPE_F32, ne0, ep.x_cols, cols) : ggml_new_tensor_2d(cg, GGML_TYPE_F32, ne0, cols);
    // models pass a view of the first entries of a full sort, so the ids of two tokens are n_expert apart
    ggml_tensor * ids_full = id ? ggml_new_tensor_2d(cg, GGML_TYPE_I32, ep.n_expert, cols) : nullptr;
    ggml_tensor * ids      = id ? ggml_view_2d(cg, ids_full, ep.n_used, cols, ids_full->nb[1], 0) : nullptr;
    auto mul = [&](ggml_tensor * weight) { return id ? ggml_mul_mat_id(cg, weight, xt, ids) : ggml_mul_mat(cg, weight, xt); };
    ggml_tensor * out = mul(wv);
    ok = ggml_backend_supports_op(backend, out);
    if (g) { out = ggml_glu_split(cg, mul(g), out, GGML_GLU_OP_SWIGLU); }
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, out);
    std::vector<float> res(ggml_nelements(out)), again(res.size());
    if (ok) {
        ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, backend);
        ggml_backend_tensor_set(xt, x.data(), 0, ggml_nbytes(xt));
        if (id) {
            std::vector<int32_t> full(ggml_nelements(ids_full), (int32_t) ep.n_expert - 1); // the unused expert in the gaps
            for (int64_t t = 0; t < cols; t++) {
                std::copy_n(ep.ids.begin() + t*ep.n_used, ep.n_used, full.begin() + t*ep.n_expert);
            }
            ggml_backend_tensor_set(ids_full, full.data(), 0, ggml_nbytes(ids_full));
        }
        ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        // replays (HIP graphs, counters of the split mat-vecs) must give the same result
        for (int i = 0; i < 3 && ok && wbuft != ggml_backend_cpu_buffer_type(); i++) {
            ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
            ggml_backend_tensor_get(out, again.data(), 0, ggml_nbytes(out));
            if (ok && memcmp(res.data(), again.data(), ggml_nbytes(out)) != 0) {
                printf("  replay %d differs\n", i);
                ok = false;
            }
        }
        ggml_backend_buffer_free(bg);
    }
    ggml_backend_buffer_free(bw);
    ggml_free(cg);
    ggml_free(cw);
    return res;
}

static double nmse(const std::vector<float> & ref, const std::vector<float> & v) {
    double e = 0, r = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(v[i])) { return INFINITY; }
        e += (double)(v[i] - ref[i])*(v[i] - ref[i]);
        r += (double) ref[i]*ref[i];
    }
    return e/r;
}

int main(int argc, char ** argv) {
    // --self-check: run the CPU against itself to test this program without a GPU
    // names of types: only test these
    bool self = false;
    std::vector<const char *> only;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--self-check")) { self = true; } else { only.push_back(argv[i]); }
    }
#ifndef _WIN32
    setenv("GGML_CUDA_REPACK_MOE", "1", 0); // read when the first weight is checked
#endif
    const char * env_tiles = getenv("GGML_CUDA_REPACK_TILES");
    const bool tiles_on = env_tiles == nullptr || atoi(env_tiles) != 0;
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    const ggml_type types[] = { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4 };
    struct shape { int64_t ne0, ne1; std::vector<int64_t> cols; };
    const shape shapes[] = {
        // whole tiles: every kernel width and the limits between the kernels
        { 2048,  256, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 64, 65, 96, 97, 112, 113, 128, 129, 300 } },
        { 6656,  256, { 1, 4, 9, 16, 20 } },    // Muse Glimmer attn_k, split mat-vec
        { 4096, 3840, { 1, 2, 3, 8, 16, 64 } }, // many tiles
        // planes, by default only for the types without tiles
        {  768,   77, { 1, 2, 3, 8, 9, 128 } }, // partial row tiles
        { 4096, 3872, { 1, 2, 3 } },            // enough rows for the 16 and 32 lane mat-vec on 60 CUs
    };
    constexpr int64_t n_distinct = 61; // rows that are quantized, the weights repeat them
    constexpr double max_err  = 5e-4;

    int n_dev = 0, n_test = 0, n_fail = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        ggml_backend_buffer_type_t rb = nullptr;
        if (self) {
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) { continue; }
            rb = ggml_backend_dev_buffer_type(dev);
        } else {
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) { continue; }
            auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
            ggml_backend_buffer_type_t * l = fn ? fn(dev) : nullptr;
            rb = l ? l[0] : nullptr;
        }
        if (!rb) { printf("%s: no repack buffer type, skipped\n", ggml_backend_dev_name(dev)); continue; }
        n_dev++;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        printf("== %s, %s\n", ggml_backend_dev_name(dev), ggml_backend_buft_name(rb));

        for (ggml_type type : types) {
            if (!only.empty() && std::none_of(only.begin(), only.end(), [&](const char * n) { return !strcmp(n, ggml_type_name(type)); })) { continue; }
            const bool tiled_type = type != GGML_TYPE_Q5_1 && type != GGML_TYPE_IQ4_NL && type != GGML_TYPE_MXFP4;
            const bool plane_type = !tiled_type || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0;
            double worst = 0, worst_c = 0;
            int bad = 0;
            for (auto & s : shapes) {
                const int64_t ne0 = s.ne0, ne1 = s.ne1, n_max = s.cols.back();
                if (tiled_type && (tiles_on ? ne1 % 64 != 0 : !plane_type)) {
                    continue; // stays canonical
                }
                std::mt19937 rng(42);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> f(ne0*n_distinct), x(ne0*n_max);
                weight_data wd;
                for (auto * q : { &wd.w, &wd.g }) {
                    for (auto & v : f) { v = nd(rng); }
                    const size_t rs = ggml_row_size(type, ne0);
                    std::vector<uint8_t> rows(rs*n_distinct);
                    ggml_quantize_chunk(type, f.data(), rows.data(), 0, n_distinct, ne0, nullptr);
                    q->resize(rs*ne1);
                    for (int64_t i = 0; i < ne1; i++) {
                        memcpy(q->data() + i*rs, rows.data() + (i % n_distinct)*rs, rs);
                    }
                }
                for (auto & v : x) { v = nd(rng); }
                for (int64_t c : s.cols) {
                    for (int mode = 0; mode < 4; mode++) { // whole upload, chunked upload, GLU fusion, view of some rows
                        bool ok0, ok1, ok2;
                        const bool glu = mode == 2, chunked = mode == 1, view = mode == 3;
                        if (chunked && c != 1 && c != 9) { continue; }
                        // only tiled weights support views of all these types
                        const bool tiled = tiles_on && ne1 % 64 == 0 && tiled_type;
                        if (view && !(tiled && ne0 == 2048 && (c == 1 || c == 9 || c == 33 || c == 128))) { continue; }
                        auto ref   = run(cpu, ggml_backend_cpu_buffer_type(),   type, ne0, ne1, c, glu, false,   view, wd, x, ok0);
                        auto rep   = run(be,  rb,                               type, ne0, ne1, c, glu, chunked, view, wd, x, ok1);
                        auto canon = run(be,  ggml_backend_dev_buffer_type(dev), type, ne0, ne1, c, glu, false,   view, wd, x, ok2);
                        const double e = ok0 && ok1 ? nmse(ref, rep) : INFINITY;
                        worst   = std::max(worst, e);
                        worst_c = std::max(worst_c, ok2 ? nmse(ref, canon) : INFINITY);
                        n_test++;
                        if (!(e <= max_err)) {
                            n_fail++;
                            if (bad++ < 5) {
                                printf("  FAIL %s %dx%d cols=%d mode=%d supported=%d nmse=%g\n", ggml_type_name(type), (int) ne0, (int) ne1, (int) c, mode, ok1, e);
                            }
                        }
                    }
                }
            }
            // MoE experts, the shapes of Qwen 4 with fewer experts
            struct moe_shape { int64_t ne0, ne1, x_cols; };
            for (const moe_shape & s : { moe_shape{ 2048, 512, 1 }, moe_shape{ 512, 2048, 8 }, moe_shape{ 768, 200, 1 } }) {
                if (!plane_type) { break; }
                constexpr int64_t n_expert = 24, n_used = 8;
                const int64_t max_tokens = s.ne0 == 2048 ? 1100 : 300; // the widest one takes the 64 column tile
                std::mt19937 rng(43);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> f(s.ne0*n_distinct), x(s.ne0*s.x_cols*max_tokens);
                weight_data wd;
                for (auto * q : { &wd.w, &wd.g }) {
                    for (auto & v : f) { v = nd(rng); }
                    const size_t rs = ggml_row_size(type, s.ne0);
                    std::vector<uint8_t> rows(rs*n_distinct);
                    ggml_quantize_chunk(type, f.data(), rows.data(), 0, n_distinct, s.ne0, nullptr);
                    q->resize(rs*s.ne1*n_expert);
                    for (int64_t i = 0; i < s.ne1*n_expert; i++) {
                        memcpy(q->data() + i*rs, rows.data() + (i % n_distinct)*rs, rs);
                    }
                }
                for (auto & v : x) { v = nd(rng); }
                for (int64_t c : { (int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 8, (int64_t) 9, (int64_t) 48, (int64_t) 49, (int64_t) 64, max_tokens }) {
                    expert_params ep;
                    ep.n_expert = n_expert;
                    ep.n_used   = n_used;
                    ep.x_cols   = s.x_cols;
                    // the last expert is never used, the first one by every other token
                    std::vector<int32_t> perm(n_expert - 1);
                    for (int64_t t = 0; t < c; t++) {
                        for (size_t e = 0; e < perm.size(); e++) { perm[e] = e; }
                        std::shuffle(perm.begin() + t % 2, perm.end(), rng);
                        ep.ids.insert(ep.ids.end(), perm.begin(), perm.begin() + n_used);
                    }
                    for (int mode = 0; mode < 3; mode++) { // whole upload, chunked upload, GLU fusion
                        bool ok0, ok1, ok2;
                        const bool glu = mode == 2, chunked = mode == 1;
                        if ((chunked && c != 1 && c != 9) || (glu && s.x_cols != 1)) { continue; }
                        auto ref   = run(cpu, ggml_backend_cpu_buffer_type(),    type, s.ne0, s.ne1, c, glu, false,   false, wd, x, ok0, ep);
                        auto rep   = run(be,  rb,                                type, s.ne0, s.ne1, c, glu, chunked, false, wd, x, ok1, ep);
                        auto canon = run(be,  ggml_backend_dev_buffer_type(dev), type, s.ne0, s.ne1, c, glu, false,   false, wd, x, ok2, ep);
                        const double e = ok0 && ok1 ? nmse(ref, rep) : INFINITY;
                        worst   = std::max(worst, e);
                        worst_c = std::max(worst_c, ok2 ? nmse(ref, canon) : INFINITY);
                        n_test++;
                        if (!(e <= max_err)) {
                            n_fail++;
                            if (bad++ < 5) {
                                printf("  FAIL experts %s %dx%d tokens=%d mode=%d supported=%d nmse=%g\n", ggml_type_name(type), (int) s.ne0, (int) s.ne1, (int) c, mode, ok1, e);
                            }
                        }
                    }
                }
            }
            printf("  %-7s %s  worst nmse: repack %.2e, canonical %.2e\n", ggml_type_name(type), bad ? "FAIL" : "ok  ", worst, worst_c);
            fflush(stdout);
        }
        ggml_backend_free(be);
    }
    ggml_backend_free(cpu);
    printf("%d tests, %d failed, %d device(s)\n", n_test, n_fail, n_dev);
    return n_dev == 0 ? 2 : n_fail ? 1 : 0;
}

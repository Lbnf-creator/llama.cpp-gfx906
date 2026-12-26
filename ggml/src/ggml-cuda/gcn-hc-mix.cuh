#pragma once

#include "common-context.cuh"

// The hyper-connection mix of qwen4exp for GCN (gfx906), one or a few tokens:
// MUL_MAT(down) -> SCALE -> VIEW -> SILU -> MUL_MAT(up) -> RESHAPE -> DSV4_HC_PRE(gated) starting at node i.
// Runs in two launches instead of seven and returns the number of nodes to skip, 0 if the nodes do not match.
// GGML_CUDA_GCN_HC_MIX=0 turns it off.
int ggml_cuda_try_fuse_gcn_hc_mix(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

bool ggml_cuda_gcn_hc_mix_enabled();

// The second half of the shared expert of qwen4exp and the scatter into the residual streams, one or a few tokens:
// MUL_MAT(down) -> MUL_MAT(gate_inp) -> SIGMOID -> MUL -> ADD(experts) -> SIGMOID -> SCALE -> DSV4_HC_POST starting at node i.
// GGML_CUDA_GCN_SHEXP=0 turns it off, and the q8_1 rows of DSV4_HC_PRE with it.
int ggml_cuda_try_fuse_gcn_shexp(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// keeps the inputs of the fused kernel alive until its output (called from graph_optimize)
void ggml_cuda_gcn_shexp_add_alloc_deps(int device, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params);

// whether the fused mix writes the q8_1 rows of this DSV4_HC_PRE for the matmuls that read it
bool ggml_cuda_gcn_hc_pre_converts(int device, const ggml_tensor * pre);

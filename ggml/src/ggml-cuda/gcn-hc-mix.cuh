#pragma once

#include "common-context.cuh"

// The hyper-connection mix of qwen4exp for GCN (gfx906), one or a few tokens:
// MUL_MAT(down) -> SCALE -> VIEW -> SILU -> MUL_MAT(up) -> RESHAPE -> DSV4_HC_PRE(gated) starting at node i.
// Runs in two launches instead of seven and returns the number of nodes to skip, 0 if the nodes do not match.
// GGML_CUDA_GCN_HC_MIX=0 turns it off.
int ggml_cuda_try_fuse_gcn_hc_mix(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

bool ggml_cuda_gcn_hc_mix_enabled();

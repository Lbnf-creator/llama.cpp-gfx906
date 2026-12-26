# llama.cpp for AMD MI50, MI60 and Radeon VII (gfx906)

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs large language models faster on AMD gfx906 cards
with ROCm/HIP. These cards offer 16 or 32 GB of fast HBM2 memory at a low price, but upstream has few kernels made for them.
This fork adds them, for dense and for mixture of experts models. No Docker, no changes to ROCm or the driver.

**[Guide: build, start commands, options, troubleshooting](../docs/gfx906.md)**

## Results

Tokens per second, compared with unmodified llama.cpp b13721 of December 26, 2026, built and measured the same way on the same day.

### Standard test: Llama 2 7B Q4_0 on one MI50

This is the test of the public [ROCm scoreboard](https://github.com/ggml-org/llama.cpp/discussions/15021) of llama.cpp, so you
can compare the numbers with those of many other cards.

| MI50, flash attention on | prompt (pp512) | generation (tg128) |
|---|---:|---:|
| scoreboard entry, MI50 32 GB | 1129 | 105.8 |
| llama.cpp b13721 | 1238 | 112.3 |
| **this fork** | **1517** (+23 %) | **117.7** (+5 %) |

### Current models on two MI50 16 GB

Server with real tasks. For llama.cpp the table shows the setting that was fastest for new text:

| model | version | new text | code edit | long prompt |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | llama.cpp, MTP with 2 tokens | 74 | 107 | 1430 |
| | **this fork, MTP, adaptive draft length** | **86** (+15 %) | **171** (+59 %) | **1690** (+18 %) |
| Muse Glimmer 1.5 30B Q5_K_M | llama.cpp, `-sm tensor`, no draft | 38 | 37 | 368 |
| | **this fork, `-sm tensor`, DFlash-2, adaptive** | **54** (+43 %) | **114** (3.0x) | **496** (+35 %) |

"code edit" repeats a given file with small changes, "new text" is the average of six answers.

The same models and two smaller ones without a draft, `llama-bench`:

| model | cards | generation | prompt (2048 tokens) |
|---|---|---:|---:|
| Qwen4-35B-A3B Q4_K_M | 2, `-sm layer` | 60.3 → 76.4 (+27 %) | 1615 → 1965 (+22 %) |
| Muse Glimmer 1.5 30B Q5_K_M | 2, `-sm layer` | 25.5 → 31.2 (+22 %) | 478 → 649 (+36 %) |
| | 2, `-sm tensor` | 38.5 → 43.4 (+13 %) | 383 → 556 (+45 %) |
| Qwen3 8B Q4_K_XL | 1 | 89.3 → 93.7 (+5 %) | 928 → 1272 (+37 %) |
| Qwen3.8 27B Q3_K_XL | 1 | 23.6 → 24.2 (+3 %) | 286 → 324 (+13 %) |

[All measurements](../docs/gfx906.md#speed), also with other settings, long context, and power and temperature.

## What was added

| change | effect on two MI50 | code | origin |
|---|---|---|---|
| **Repacked weights**: quantized weights are rearranged for the 64 lanes of a GCN wave while loading | Muse Glimmer: generation +22 %, prompts +36 % | [`q8_repack/`](../ggml/src/ggml-cuda/q8_repack) | rayakame, mxxm-t, ported and combined here |
| **GCN kernels for expert weights** | Qwen4: prompts +19 %, generation +8 % | [`gcn-q8-gemm.cu`](../ggml/src/ggml-cuda/gcn-q8-gemm.cu), [`moe-vec.cu`](../ggml/src/ggml-cuda/moe-vec.cu) | benpeterson40, centlakestefan |
| **Fused kernels for Qwen4**: the hyper-connections and the shared expert take about 8 instead of 27 kernel starts per layer | Qwen4: generation 67 → 76 without a draft | [`gcn-hc-mix.cu`](../ggml/src/ggml-cuda/gcn-hc-mix.cu) | this fork |
| **Repacked weights with `-sm tensor`**: both cards work on the same layer | Muse Glimmer with `-sm tensor`: generation 38.6 → 43.3 | [`ggml-backend-meta.cpp`](../ggml/src/ggml-backend-meta.cpp) | this fork |
| **Direct card-to-card exchange** instead of copies through host memory | Muse Glimmer with `-sm tensor`: prompts 447 → 556, identical results | [`allreduce.cu`](../ggml/src/ggml-cuda/allreduce.cu) | this fork |
| **Adaptive draft length** `--spec-draft-adaptive`: long drafts for code, short ones for prose | code edits: Qwen4 111 → 150, Muse Glimmer 93 → 113 | [`speculative.cpp`](../common/speculative.cpp) | this fork |
| **Draft model on one card** while the main model uses both | makes DFlash-2 work with `-sm tensor` | [`dflash-add-output.py`](../scripts/gfx906/dflash-add-output.py) | this fork |
| **Test** that compares the repacked kernels with the CPU | 1409 and 1113 cases in two modes, all pass | [`test-repack.cpp`](../tests/gfx906/test-repack.cpp) | this fork |

## Quick start

```sh
git clone -b gfx906-opt https://github.com/Lbnf-creator/llama.cpp-gfx906.git
cd llama.cpp-gfx906
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx906 -DGGML_HIP_GRAPHS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build --config Release -j 14

# Qwen4-35B-A3B on two 16 GB cards, downloads about 35 GB
build/bin/llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --no-mmproj -ngl 99 -sm layer -np 1 -c 65536 --jinja \
    -ot per_layer_token_embd=CPU --min-p 0 --spec-type draft-mtp --spec-draft-n-max 6 --spec-draft-adaptive
```

Then open `http://localhost:8080`. The commands for Muse Glimmer are in the [guide](../docs/gfx906.md#run).

## Status

- Tested on two MI50 16 GB with Ubuntu 24.04 and ROCm 7.1.0 only. MI60 and Radeon VII have the same architecture, but
  were not tested.
- `gfx906-opt` is the branch to use, `master` is an unchanged copy of upstream. New upstream versions are merged by hand
  from time to time, after the tests have passed.
- Everything else works as in llama.cpp, see the [upstream README](../README.md). The downloads and packages linked there do
  not contain these changes.

## Credits and license

MIT, like llama.cpp ([LICENSE](../LICENSE)). Much of the kernel code was written by others and ported here:
[rayakame](https://github.com/rayakame/llama.cpp-gfx906), [mxxm-t](https://github.com/mxxm-t/mx-llama.cpp),
[benpeterson40](https://github.com/benpeterson40/castagna-veloce),
[centlakestefan](https://github.com/centlakestefan/llama.cpp-mi50), iacopPBK and DENEB1312.
Details are in the [guide](../docs/gfx906.md#credits). The port and the additions were written with the help of Claude.

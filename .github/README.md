# llama.cpp for AMD MI50, MI60 and Radeon VII (gfx906)

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs large language models faster on AMD gfx906 cards
with ROCm/HIP. These cards offer 16 or 32 GB of fast HBM2 memory at a low price, but upstream has few kernels made for them.
This fork adds them, for dense and for mixture of experts models. No Docker, no changes to ROCm or the driver.

**[Guide: build, start commands, options, troubleshooting](../docs/gfx906.md)**

## Results

Two Instinct MI50 16 GB, ROCm 7.1.0, tokens per second:

| model | setting | new text | code edit | long prompt |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | no draft | 67 | 66 | 1720 |
| | **MTP, adaptive draft length** | **81** | **158** | **1695** |
| Muse Glimmer 1.5 30B Q5_K_M | no draft, `-sm layer` | 31 | 31 | 638 |
| | **DFlash-2, adaptive draft length, `-sm tensor`** | **53** | **113** | **496** |

"code edit" repeats a given file with small changes, "new text" is the average of four to six answers.

Compared with upstream of the same day, without a draft:

| model | cards | generation | prompt (2048 tokens) |
|---|---|---:|---:|
| Muse Glimmer 1.5 30B Q5_K_M | 2, `-sm layer` | 25.5 → 31.2 | 478 → 651 |
| | 2, `-sm tensor` | 38.6 → 43.3 | 383 → 556 |
| Qwen4-35B-A3B Q4_K_M | 2, `-sm layer` | 61.1 → 66.2 | 1657 → 1967 |
| Qwen3 8B Q4_K_XL | 1 | 89.4 → 93.8 | 930 → 1274 |
| Qwen3.8 27B Q3_K_XL | 1 | 23.6 → 23.8 | 286 → 323 |

[All measurements](../docs/gfx906.md#speed), also with long context, and power and temperature.

## What was added

| change | effect on two MI50 | code | origin |
|---|---|---|---|
| **Repacked weights**: quantized weights are rearranged for the 64 lanes of a GCN wave while loading | Muse Glimmer: generation +22 %, prompts +36 % | [`q8_repack/`](../ggml/src/ggml-cuda/q8_repack) | rayakame, mxxm-t, ported and combined here |
| **GCN kernels for expert weights** | Qwen4: prompts +19 %, generation +8 % | [`gcn-q8-gemm.cu`](../ggml/src/ggml-cuda/gcn-q8-gemm.cu), [`moe-vec.cu`](../ggml/src/ggml-cuda/moe-vec.cu) | benpeterson40, centlakestefan |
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

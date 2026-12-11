# llama-cuda80: llama.cpp on NVIDIA Fermi GPUs with CUDA 8.0

This patch series builds the llama.cpp CUDA backend for NVIDIA GPUs with compute capability 2.x. It targets Fermi cards: sm_21 is built and tested; sm_20 builds with `CMAKE_CUDA_ARCHITECTURES=20` but is untested. It carries the shared old-GPU patches from llama-cuda102 plus fifteen Fermi patches (0010-0024).

## Tested hardware

| Graphics card | Operating system | Result |
|---|---|---|
| GeForce GTX 550 Ti (GF116, 1 GB) | Ubuntu 26.04, NVIDIA 390.157 | All 128 backend operations ran; every case passed except 14 known f16 rope precision cases (see Limits) and 4 too big for 1 GB. Qwen3-0.6B Q4_K_M perplexity was 17.2658 over 16 chunks; greedy output was coherent. |

## Requirements

- NVIDIA Fermi GPU, compute capability 2.0 or 2.1.
- Linux x86-64 and an NVIDIA 390 driver. NVIDIA 390 supports CUDA through 9.1. This project uses the CUDA 8.0 toolkit, the last toolkit that targets Fermi.
- clang 22, lld 22, CMake, Ninja, Git, Perl, Python 3, and standard shell tools.
- CUDA 10.2 headers `cuda_fp16.h` and `cuda_fp16.hpp`. The overlay uses only these two headers from CUDA 10.2; runtime, cuBLAS, ptxas, libdevice, and other toolkit files come from CUDA 8.0. To install CUDA 10.2, see [llama-cuda102](https://github.com/oldcard-lab/llama-cuda102) and its [toolkit install script](https://github.com/oldcard-lab/llama-cuda102/blob/main/scripts/install-cuda-10.2.sh).

## Driver setup

NVIDIA 390 may need community kernel patches to build on current Linux kernels. One maintained source is the RPM Fusion `nvidia-390xx-kmod` patch series. Follow that project's instructions for the target distribution and kernel. Under Secure Boot, sign the kernel module and enroll its Machine Owner Key (MOK), or disable Secure Boot. Driver installation is separate from this repository; the CUDA installer below installs no driver.

## Build

```bash
scripts/install-cuda-8.0.sh
scripts/make-toolkit.sh "$HOME/cuda-8.0" "$HOME/cuda-10.2"
scripts/build.sh work "$HOME/cuda-8.0-clang"
```

The CUDA 8.0 installer is about 1.5 GB. It verifies NVIDIA's published MD5 and the recorded SHA-256 before extracting the toolkit runfile. The Perl `-I.` workaround lets the legacy installer find its modules on current Perl. It installs only into a private prefix and leaves the driver alone.

CUDA 8.0's fatbinary accepts an older option format than clang 22 emits. `make-toolkit.sh` creates an overlay with a wrapper that translates those arguments. It also gives the overlay its own copies of CUDA 8.0's device-functions headers that omit two conflicting unsigned-short half helpers; the CUDA 8.0 installation itself is not modified.

`build.sh` applies the 24 patches to llama.cpp v1.0.0 and builds sm_21 by default. Set `CMAKE_CUDA_ARCHITECTURES=20` to build sm_20. The binaries are in `work/llama.cpp/build/bin`.

## Test

Use a small GGUF model and a plain-text fixture that you are allowed to use for testing:

```bash
scripts/test.sh work ./models/small.gguf ./fixtures/test.txt
```

The script runs selected CUDA backend operations, greedy generation, and perplexity with a 256-token context. Model and fixture are supplied by the user.

## Results

On the GeForce GTX 550 Ti (llama-bench, `-fa 0`):

| Model | Token generation (tg64) |
|---|---|
| LFM2.5-350M Q4_K_M | 69.2 tokens/s |
| Qwen3-0.6B Q4_K_M | 36.0 tokens/s |
| Qwen3-0.6B Q8_0 | 24.7 tokens/s |
| LFM2.5-350M Q8_0 | 45.1 tokens/s |

Qwen3-0.6B Q4_K_M processes a 256-token prompt at 248.9 tokens/s (llama-bench pp256, default batch sizes). Qwen3-1.7B Q3_K_S, a 3-bit 1.7B model that fits the 1 GB card with `-ub 32`, processes a 128-token prompt at 36.7 tokens/s at `-ub 32` (18.9 without patch 0023). Its perplexity is 17.2658 over 16 chunks of GPL-3 text at context 256, and decode perplexity (one token at a time) matches batched within 0.02%. `test-backend-ops` runs all 128 operations; the only failing cases are the 14 f16 rope precision cases described under Limits, and 4 cases need more than 1 GB. These are single recorded results, not speed guarantees for other Fermi cards.

Patch 0012 runs the Kepler matrix-vector kernels on Fermi; without it (`GGML_CUDA_KEPLER_MMV=0`) token generation is about half as fast. Patch 0015 caps the Q8_0 matrix-vector kernel at 42 registers on Fermi, which makes Q8_0 models generate 18-22% faster (`GGML_FERMI_Q8_MINB=1` restores the previous kernel). Patch 0017 adds a Q6_K matrix-vector kernel without warp shuffles, which makes Q4_K_M models (their output and some feed-forward tensors are Q6_K) generate 6-10% faster (`GGML_CUDA_KEPLER_MMV_Q6K=d32` restores the previous kernel). Patches 0021-0022 add a Q4_K matrix-vector kernel for Fermi that quantizes activations to int16 and multiplies with `vmad` (byte by half-word), and make it the default for single-vector Q4_K products with an even block count and a row count that is a multiple of 4: Q4_K_M models generate 7-11% faster, and the results stay within 1e-6 KL divergence of the float path (other shapes keep the previous choice between the `vk2` and `sy` kernels; `GGML_CUDA_KEPLER_MMV_Q4K=vk2` or `=sy` selects one of those for all shapes). Patch 0020 adds an opt-in int8 version (`GGML_CUDA_KEPLER_MMV_Q4K=vm`) that is 3-5% faster still, but int8 activations change the results (decode perplexity no longer matches batched within 0.1%, and some models lose more than others), so it is not the default. Patch 0023 lets Fermi builds run the Kepler prompt GEMM (dequantization in registers instead of dequantize + cuBLAS SGEMM) for prompt batches of up to 64 tokens, which doubles prompt speed at `-ub 32` with the same perplexity; at 128 tokens cuBLAS is faster and stays in use (`GGML_CUDA_FERMI_PP=cublas` restores cuBLAS for all batch sizes). Patch 0024 adds a Q8_0 matrix-vector kernel with int16 activations, like 0021, and makes it the Fermi default: Q8_0 models generate 9-10% faster (`GGML_CUDA_KEPLER_MMV_Q8=ws2` restores the previous kernel).

## Limits

- No flash attention or CUDA graphs.
- FP8 operations run on the CPU.
- The expert-group top-k MoE fusion (DeepSeek-style routing) is declined on Fermi; those graphs run unfused.
- `ROPE_SET_ROWS` with an f16 destination misses test-backend-ops' 1e-7 NMSE limit by up to 16% in some runs (the last-bit sin/cos difference between the GPU and the CPU reference at large rope angles); model perplexities match the Kepler build to four decimals.
- Prompt batches larger than 64 tokens go through cuBLAS 8.0.
- Fermi has no native warp-shuffle instruction. The port emulates shuffles in shared memory.

## Credits and license

The compatibility base includes 6uO's old-GPU CUDA port. This project builds on llama.cpp and ggml. See [NOTICE](NOTICE) and [LICENSE](LICENSE) for attribution and license terms.

How it was made: mostly by AI, under human direction and review. See [docs/AI-USAGE.md](docs/AI-USAGE.md).

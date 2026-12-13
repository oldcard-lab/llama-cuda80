# llama-cuda80: llama.cpp on NVIDIA Fermi GPUs with CUDA 8.0

This patch series builds the llama.cpp CUDA backend for NVIDIA GPUs with compute capability 2.x. It targets Fermi cards: sm_21 is built and tested; sm_20 builds with `CMAKE_CUDA_ARCHITECTURES=20` but is untested. It carries the shared old-GPU patches from llama-cuda102 plus twenty-two Fermi patches (0010-0031).

## Tested hardware

| Graphics card | Operating system | Result |
|---|---|---|
| GeForce GTX 550 Ti (GF116, 1 GB) | Ubuntu 26.04, NVIDIA 390.157 | All 128 backend operations ran; every case passed except 14 known f16 rope precision cases (see Limits) and 4 too big for 1 GB. Qwen3-0.6B Q4_K_M perplexity was 17.2658 over 16 chunks; greedy output was coherent. |
| GeForce GTX 550 Ti (GF116, 1 GB) | Windows 11 Pro (build 26300), NVIDIA 391.35 | Same backend-operation result as Linux (14776 of 14793 cases; the same rope and too-big cases). LFM2.5-350M Q4_K_M perplexity matches Linux exactly (246.9710); generation 66.3 tokens/s (Linux 69.2). |

## Requirements

- NVIDIA Fermi GPU, compute capability 2.0 or 2.1.
- Linux x86-64 and an NVIDIA 390 driver, or Windows x64 with NVIDIA 391.35 (see Windows below). NVIDIA 390 supports CUDA through 9.1. This project uses the CUDA 8.0 toolkit, the last toolkit that targets Fermi.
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

`build.sh` applies the 31 patches to llama.cpp v1.0.0 and builds sm_21 by default. Set `CMAKE_CUDA_ARCHITECTURES=20` to build sm_20. The binaries are in `work/llama.cpp/build/bin`.

## Test

Use a small GGUF model and a plain-text fixture that you are allowed to use for testing:

```bash
scripts/test.sh work ./models/small.gguf ./fixtures/test.txt
```

The script runs selected CUDA backend operations, greedy generation, and perplexity with a 256-token context. Model and fixture are supplied by the user.

## Windows

Tested on Windows 11 Pro with Windows PowerShell 5.1, LLVM clang 22, Visual Studio 2022 Build Tools (the MSVC STL, CRT and OpenMP library), CMake, Ninja and Git.

1. Driver: NVIDIA 391.35 is the last Windows driver for Fermi GeForce cards. NVIDIA lists it for Windows 10; it also loaded on Windows 11 after a reboot.
2. CUDA 8.0 toolkit: run NVIDIA's `cuda_8.0.61_win10.exe` in an elevated shell with only the toolkit subpackages, `-s compiler_8.0 command_line_tools_8.0 cudart_8.0 cublas_8.0 cublas_dev_8.0 curand_8.0 curand_dev_8.0`, and link it to a path without spaces: `New-Item -ItemType Junction -Path C:\cuda-8.0 -Target 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v8.0'`. Check that the installer is signed by NVIDIA Corporation (`Get-AuthenticodeSignature`).
3. CUDA 10.2 for the two fp16 headers: see llama-cuda102's [Windows toolkit install script](https://github.com/oldcard-lab/llama-cuda102/blob/main/scripts/install-cuda-10.2.ps1) (default `C:\cuda-10.2`).
4. Overlay, build and test:

```powershell
scripts\make-toolkit.ps1 C:\cuda-8.0 C:\cuda-10.2 C:\cuda-8.0-clang
scripts\build.ps1 .\work C:\cuda-8.0-clang
scripts\test.ps1 -WorkDir .\work -Model .\models\small.gguf -Text .\fixtures\test.txt -CudaDir C:\cuda-8.0-clang
```

`make-toolkit.ps1` builds the overlay from junctions and hard links (no copy of the toolkit). It compiles `fatbinary-cuda8-wrapper.c` as the overlay's `fatbinary.exe`. Two Windows-specific details are needed for correct results:
- The overlay's copy of `host_defines.h` defines `__launch_bounds__` with clang's attribute. Under `_MSC_VER`, CUDA 8.0 spells it as a `__declspec` that clang ignores, which drops every kernel's register cap; 1024-thread kernels then fail to launch.
- `build.ps1` links with `/OPT:NOICF`. With the CUDA 8.0 runtime, clang launches kernels by the address of their host stub, and lld-link's default identical-code folding merges the stubs of template instantiations with the same parameter list, so a launch can run the wrong kernel.

## Results

On the GeForce GTX 550 Ti (llama-bench, `-fa 0`):

| Model | Token generation (tg64) |
|---|---|
| LFM2.5-350M Q4_K_M | 69.2 tokens/s |
| Qwen3-0.6B Q4_K_M | 36.0 tokens/s |
| Qwen3-0.6B Q8_0 | 24.7 tokens/s |
| LFM2.5-350M Q8_0 | 45.1 tokens/s |
| Qwen3-0.6B Q5_K_M | 33.0 tokens/s |
| Qwen3-0.6B IQ4_XS | 28.9 tokens/s |
| Qwen2.5-0.5B-Instruct Q4_K_M | 33.1 tokens/s |
| gemma-3-270m-it Q4_K_M | 53.6 tokens/s |

Qwen3-0.6B Q4_K_M processes a 256-token prompt at 248.9 tokens/s (llama-bench pp256, default batch sizes). Qwen3-1.7B Q3_K_S, a 3-bit 1.7B model that fits the 1 GB card with `-ub 32`, processes a 128-token prompt at 36.7 tokens/s at `-ub 32` (18.9 without patch 0023). Its perplexity is 17.2658 over 16 chunks of GPL-3 text at context 256, and decode perplexity (one token at a time) matches batched within 0.02%. `test-backend-ops` runs all 128 operations; the only failing cases are the 14 f16 rope precision cases described under Limits, and 4 cases need more than 1 GB. These are single recorded results, not speed guarantees for other Fermi cards.

Patch 0012 runs the Kepler matrix-vector kernels on Fermi; without it (`GGML_CUDA_KEPLER_MMV=0`) token generation is about half as fast. Patch 0015 caps the Q8_0 matrix-vector kernel at 42 registers on Fermi, which makes Q8_0 models generate 18-22% faster (`GGML_FERMI_Q8_MINB=1` restores the previous kernel). Patch 0017 adds a Q6_K matrix-vector kernel without warp shuffles, which makes Q4_K_M models (their output and some feed-forward tensors are Q6_K) generate 6-10% faster (`GGML_CUDA_KEPLER_MMV_Q6K=d32` restores the previous kernel). Patches 0021-0022 add a Q4_K matrix-vector kernel for Fermi that quantizes activations to int16 and multiplies with `vmad` (byte by half-word), and make it the default for single-vector Q4_K products with an even block count and a row count that is a multiple of 4: Q4_K_M models generate 7-11% faster, and the results stay within 1e-6 KL divergence of the float path (other shapes keep the previous choice between the `vk2` and `sy` kernels; `GGML_CUDA_KEPLER_MMV_Q4K=vk2` or `=sy` selects one of those for all shapes). Patch 0020 adds an opt-in int8 version (`GGML_CUDA_KEPLER_MMV_Q4K=vm`) that is 3-5% faster still, but int8 activations change the results (decode perplexity no longer matches batched within 0.1%, and some models lose more than others), so it is not the default. Patch 0023 lets Fermi builds run the Kepler prompt GEMM (dequantization in registers instead of dequantize + cuBLAS SGEMM) for prompt batches of up to 64 tokens, which doubles prompt speed at `-ub 32` with the same perplexity; at 128 tokens cuBLAS is faster and stays in use (`GGML_CUDA_FERMI_PP=cublas` restores cuBLAS for all batch sizes). Patch 0024 adds a Q8_0 matrix-vector kernel with int16 activations, like 0021, and makes it the Fermi default: Q8_0 models generate 9-10% faster (`GGML_CUDA_KEPLER_MMV_Q8=ws2` restores the previous kernel). Patch 0025 extends the int16-activation kernel to Q5_K (the fifth bit comes from one 32-bit `qh` load per row): Qwen3-0.6B Q5_K_M generates at 33.0 tokens/s instead of 22.5 (`GGML_CUDA_KEPLER_MMV_Q5K=q5vk2` restores the previous kernel). Patch 0026 adds one int16-activation kernel for the 32-weight block types Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL and IQ4_XS (IQ4 codebook lookups with two byte permutes). Five of these previously took llama.cpp's generic int8 path, whose decode perplexity drifted 1.1-2.2% from batched perplexity for Q4_0, Q4_1, IQ4_NL and IQ4_XS; with int16 activations the two agree within 0.07%. Qwen3-0.6B generates 40-91% faster in these formats (IQ4_XS 15.1 to 28.8 tokens/s), and models whose 896-wide tensors fall back to Q5_0, such as Qwen2.5-0.5B Q4_K_M, gain 35% (`GGML_CUDA_FERMI_VM16_Q32=0` restores the previous paths). Patch 0027 speeds up short prompt passes: a 64x16 prompt-GEMM tile for 9-16-token batches, an unrolled dequantize fill, and a flat kernel for the K/V pad of no-cache attention (1.1 ms per call before, 48 calls per reranker pass). On a GTX 550 Ti a 16-token pass of Qwen3-1.7B Q3_K_S runs at 24.1 tokens/s instead of 11.8, and the bge-reranker-v2-m3 Q8_0 reranker at 152 instead of 53 (`GGML_CUDA_KEPLER_PP_N16=wide`, `GGML_CUDA_KEPLER_PP_FILL=1` and `GGML_CUDA_PAD_FLAT=0` restore the previous behavior; opt-in `GGML_CUDA_KEPLER_PP_MIN_N=9` sends 2-8-token batches to the int8-activation matrix-vector path). Patch 0028 runs the matrix-vector kernels once per column for batches of 2-8 columns (parallel-slot decoding, 2-8-token prompt passes), which had fallen through to the slow 8-column prompt kernel: on a GTX 550 Ti, two parallel sequences of Qwen3-0.6B Q4_K_M decode at 36.9 tokens/s in total instead of 8.4 (`GGML_CUDA_KEPLER_MMV_NCOLS=0` restores the previous routing). Patch 0029 adds a two-column Q4_K int16 kernel for those batches, which reads each weight once per column pair with results identical to the one-column kernel: two sequences of Qwen3-0.6B Q4_K_M decode at 40.2 tokens/s in total instead of 36.9 (`GGML_CUDA_FERMI_VM16_C2=0` restores the per-column loop). Patch 0030 runs softmax rows of up to about 3000 columns with 128-thread blocks on Fermi instead of one block of up to 1024 threads per row, which ran alone on its SM: a vision encoder's attention softmax (LFM2.5-VL-450M) encodes an image tile in 972 ms instead of 1167 with byte-identical transcriptions, and Qwen3-0.6B Q4_K_M processes prompts 6-18% faster at 0-2048 tokens of context; longer rows keep the previous launch (`GGML_CUDA_FERMI_SMAX_BS=0` restores it for all rows). Patch 0031 runs CONV_2D as the backend's own im2col followed by one cuBLAS SGEMM per image on Fermi instead of the direct kernel with one thread per output element: InsightFace SCRFD (det_10g, 640x640) runs in 308 ms per image instead of 2519, and ArcFace (w600k_r50) in 91 ms per face instead of 1112, faster than a 3-thread CPU run (425 and 155 ms), with unchanged embeddings; shapes whose scratch would exceed 256 MiB keep the direct kernel (`GGML_CUDA_FERMI_CONV2D=direct` keeps it always).

## Settings for a 1 GB card

- 3-bit 1.5-1.7B models: use `-ub 128` where the context allows. Prompt processing is about 1.7x faster than at `-ub 32` (Qwen3-1.7B Q3_K_S 72 instead of 37 tokens/s at `-c 1024`; LFM3-1.7B Q3_K_M 68 at up to `-c 3072`; Qwen2.5-1.5B Q3_K_S 75 at up to `-c 6144`).
- An 8-bit K cache (`-ctk q8_0`) leaves perplexity unchanged and costs 1-5% generation speed; where the KV cache is the limit it allows a third to half more context (LFM3-1.7B 4096 to 6144 tokens, Qwen2.5-1.5B 6144 to 8192). Only K can be quantized: a quantized V cache needs flash attention.
- Avoid `-ctk q4_0`: it raised Qwen3-0.6B perplexity from 17.2 to 64 and Qwen2.5-1.5B from 4.6 to 1845, and costs 15-45% generation speed.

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

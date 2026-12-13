# Patch series provenance

This repository carries 31 patches on llama.cpp v1.0.0 (`b1b770d90d94cad9e9ea5b993bdbc383a522fb28`). Patches 0001–0009 are the shared old-GPU and Kepler series. Patches 0010–0031 add Fermi support, the Fermi launch-limit fixes, the Kepler matrix-vector kernels on Fermi, decline one fusion that faults on Fermi, fix the remaining grid-stride kernels found in review, cap the Q8_0 matrix-vector kernel at 42 registers for occupancy on Fermi, decline a second fusion that is wrong on Fermi, add a shuffle-free Q6_K matrix-vector kernel for Fermi, and fix the issues a review of the series found (Q6_K load alignment, Fermi grid limits for the matrix-vector kernels, f16 rounding of f32 inputs in three unary kernels), and add the follow-ups to that review (a cheaper Q6_K alignment test, grid-z asserts, 64-bit offsets), add an opt-in Q4_K matrix-vector kernel with int8 activations, add a Q4_K matrix-vector kernel with int16 activations that is the Fermi default, run the Kepler prompt GEMM on Fermi for prompt batches of up to 64 tokens, add a Q8_0 matrix-vector kernel with int16 activations that is the Fermi default, and add int16-activation matrix-vector kernels for Q5_K and for Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL and IQ4_XS that are the Fermi default, and speed up short prompt passes on Kepler and Fermi (a 16-column prompt-GEMM tile, an unrolled dequantize fill and a flat K/V pad kernel), and run the matrix-vector kernels per column for 2-8-column batches, with a two-column Q4_K int16 kernel for column pairs, and run softmax rows with smaller blocks on Fermi, and run CONV_2D as im2col + SGEMM on Fermi.

`patches/MANIFEST.json` records the base commit, ordered patch names, SHA-256 for each patch, and the expected Git tree. To verify the series, run:

```bash
python3 scripts/check_series.py --src work/llama.cpp
```

The source clone must contain the pinned base commit. The check applies the patches with `git am --keep-cr` in a temporary worktree, then compares the resulting tree with `5e8ffaf5368d8b2aefa9f04024b8a1ae5845a125`. The patch files and manifest are already present in this repository. Regenerate patches from the development branch; do not edit patch files by hand.

The test results in the README describe a Fermi build on a GeForce GTX 550 Ti with NVIDIA 390.157. Other cards and driver configurations have not been verified here.

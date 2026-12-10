# Fermi architecture constraints

Fermi support in this repository targets compute capability 2.0 and 2.1. Check these limits before changing a CUDA kernel.

| Constraint | Fermi value or behavior |
|---|---|
| X grid dimension | 65,535 blocks |
| Registers per SM | 32,768 32-bit registers |
| Shared memory per SM and block | 48 KiB |
| Warp width | 32 threads |
| Warp shuffle | No native SHFL instruction; the port emulates it through shared memory |
| Texture objects | Not available to this target; use supported texture references or ordinary memory paths |
| FP16 arithmetic | No native half-precision arithmetic |
| CUDA toolkit | CUDA 8.0 is the last toolkit that targets Fermi |
| Driver branch | NVIDIA 390 supports CUDA through 9.1 |

The X grid limit requires grid-stride loops or capped launches for large workloads. Register use can limit occupancy or prevent a launch. Shuffle emulation consumes shared memory; account for it when a kernel also requests dynamic shared memory. Keep flash attention and CUDA graphs disabled for this target.

Values come from NVIDIA's CUDA C Programming Guide (compute capability 2.x) and the tested Fermi port. Check the target GPU and driver before applying these assumptions to another card.

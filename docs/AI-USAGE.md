# How AI was used

AI coding agents helped adapt the shared CUDA compatibility patches and implement the Fermi changes. They also helped with test design, build scripts, and documentation. The project owner set the goals, chose the test hardware, reviewed the results, and is responsible for submitted changes.

The work was checked against a real GeForce GTX 550 Ti. The recorded checks include all 128 backend operations (every case passed except 14 known f16 rope precision cases and 4 too big for 1 GB), greedy generation, and perplexity on Qwen3-0.6B Q4_K_M. See [the README](../README.md) for the measured results and known limits.

AI output is not treated as evidence by itself. The patch manifest verifies the resulting source tree, and the test commands can be rerun by other users with their own model and text fixture.

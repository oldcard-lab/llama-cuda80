# llama-cuda80 repository guidance

This repository contains a public llama.cpp CUDA patch series for NVIDIA Fermi GPUs (sm_20/sm_21) and CUDA 8.0.

## Public-content rule

Only write content suitable for publication. Do not include host names, user paths, private tracker details, IP addresses, credentials, or private benchmark results. Use generic paths such as `$HOME/cuda-8.0` and `./work`. Use American English, plain wording, and short sentences.

## Patch series

`patches/` contains the shared patches 0001–0009 and Fermi patches 0010–0028 (0027 and 0028 also change the Kepler kernels). Regenerate patch files and `patches/MANIFEST.json` from the reviewed development branch. Do not hand-edit patches. The manifest records patch hashes and the expected tree.

Before each commit, run:

```bash
python3 scripts/check_series.py --src work/llama.cpp
python3 scripts/check_repo.py
bash scripts/scan-private.sh
```

The public repository is prepared for a gated release. Do not publish directly.

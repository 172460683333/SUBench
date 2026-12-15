# Third-party notices

## Adapted communication tests

The communication test and utilities in `executor/comm/test_low_latency.py` and `executor/comm/utils.py` include components adapted from the DeepEP test suite.

- Upstream: https://github.com/deepseek-ai/DeepEP
- Copyright (c) 2025 DeepSeek
- License: MIT; the full notice is retained in `LICENSES/DeepEP-MIT.txt`.
- SUBench adaptations include parameterized launching, benchmark reporting, and local artifact handling.

## External dependencies

SGLang, PyTorch, FlashInfer, DeepGEMM, DeepEP, Transformers, NumPy, tqdm, requests, PyYAML, Docker, NVIDIA Container Toolkit, CUDA, and profiling tools are external dependencies, not relicensed by SUBench. Each dependency and container image remains subject to its own license and notices. Model weights and their configurations remain subject to their publishers' terms.

This repository does not distribute experimental datasets, model weights, container images, or profiling captures.

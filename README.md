# SUBench

SUBench provides computation, communication, and serving benchmarks for language model inference.
This repository contains source code only. Experimental results are reported in the paper; measurement files, deployment configuration, and profiling captures are not distributed here.

## Requirements

- Bash, Python, PyYAML, and an authorized Docker installation on each execution node.
- NVIDIA Container Toolkit for Docker GPU access.
- An upstream `lmsysorg/sglang` image selected by the operator for the installed software stack. Supply its compatible tag explicitly; no platform-specific image is selected by this repository.
- The selected benchmark's dependencies in that image: PyTorch, FlashInfer, DeepGEMM, DeepEP, Transformers, NumPy, tqdm, and requests as applicable.
- Model files supplied by the operator when using model configuration or serving benchmarks.
- SSH access between nodes for distributed execution.

Kernel and communication features depend on the chosen libraries and execution environment. Use versions compatible with the installed runtime and the selected benchmark.

## Local configuration

```bash
cp config.yaml config.local.yaml
```

Edit the ignored `config.local.yaml` before execution:

- Set `image` to an upstream `lmsysorg/sglang` image with an explicit compatible tag.
- Set `gpus_per_node` to the number of logical devices to use. `gpu_ids` accepts `all` or logical device indices.
- Fill `ip_list` with your own node endpoints for distributed execution. Discovery defaults to configuration only.
- Set local workspace and model paths. Serving setup requires a non-empty `model_path`; relative paths are resolved from the project directory. Provide network-interface and communication options only if required by your deployment.

The template contains no recorded machine identity or deployment topology. Do not commit your completed configuration, environment files, measurements, or traces.

## Commands

Run the entry point with Bash so that the examples also work with source archives:

```bash
bash subench.sh --help
bash subench.sh execute --help
bash subench.sh setup --help
bash subench.sh serve --help
bash subench.sh bench --help
bash subench.sh cleanup --help
```

### Computation

Workload dimensions below are illustrative inputs, not measured results or device specifications.

```bash
bash subench.sh execute attention --local --config config.local.yaml \
  --attn-type mla --num-q-heads 16 --batch-sizes 1,2 --kv-lens 256

bash subench.sh execute moe --local --config config.local.yaml \
  --hidden-size 1024 --moe-intermediate-size 512 \
  --num-experts 8 --topk 2 --ep-list 1 --gpus 1
```

### Communication

Choose the process count to match the logical devices allocated in your local configuration:

```bash
bash subench.sh execute deepep --local --config config.local.yaml \
  --num-processes "$LOCAL_PROCESS_COUNT" --num-tokens 256
```

### Serving

Define `NODE_COUNT`, `SERVER_COMMAND`, and `SERVER_URL` for your deployment. The server command must use the operator's model and parallelism settings.

```bash
bash subench.sh setup --config config.local.yaml --cur-node "$NODE_COUNT"
bash subench.sh serve --config config.local.yaml --command "$SERVER_COMMAND"
bash subench.sh bench --config config.local.yaml --base-url "$SERVER_URL" --bs 1 --input-len 1024
bash subench.sh cleanup --config config.local.yaml
```

Serving workloads use the `random-ids` input generator by default. Any configured input generator and model remain the operator's responsibility.

## Local outputs

Persistent serving profiler exports are disabled in the configuration template; benchmarks may use in-memory or temporary profiling. Enabling profiling or running external frameworks can generate machine metadata in local logs and captures. Generated artifacts and local configuration are ignored by Git; inspect them before sharing them separately. The source repository does not include a dataset or data-download script.

## License

SUBench code is licensed under Apache-2.0; see [LICENSE](LICENSE).
The communication test includes adapted DeepEP components under the MIT license, retained in [LICENSES/DeepEP-MIT.txt](LICENSES/DeepEP-MIT.txt).
Third-party dependencies, container images, and models retain their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No license is granted here for experimental datasets or model weights.

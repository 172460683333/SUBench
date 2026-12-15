#!/bin/bash
# Modified for the SUBench source distribution: neutral configuration and output.
# =============================================================================
# SUBench Execute Engine
#
# Create Docker containers and run compute or communication benchmarks.
#
# Usage:
#   ./execute_engine.sh <mode> [OPTIONS]
#
# Modes:
#   attention   Run attention decode benchmark (single node)
#   moe         Run MoE expert GEMM benchmark (single node)
#   deepep      Run DeepEP low-latency comm test (multi-node)
#
# Examples:
#   # Attention benchmark (manual dimensions, without model weights)
#   ./execute_engine.sh attention --node <IP> \
#     --attn-type mla --num-q-heads 128 --batch-sizes 1,4,16 --kv-lens 1024,4096
#
#   # Attention benchmark (read dimensions from model configuration)
#   ./execute_engine.sh attention --node <IP> \
#     --model-path /path/to/models --model-name DeepSeek-R1 --num-q-heads 128
#
#   # MoE benchmark
#   ./execute_engine.sh moe --node <IP> \
#     --model-path /path/to/models --model-name DeepSeek-R1 --ep-list 8,16,32
#
#   # DeepEP comm test (multi-node)
#   ./execute_engine.sh deepep --world-size 4 --num-tokens 256
#
# Environment Variables:
#   SUDO_PASSWORD       sudo password (non-root only)
#   CONTAINER_RUNTIME   docker (the only supported runtime)
# =============================================================================

set -euo pipefail

# ---- Paths ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ---- Colors ----
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# ---- Defaults ----
CONFIG_FILE="${PROJECT_ROOT}/config.yaml"
CONTAINER_RUNTIME="${CONTAINER_RUNTIME:-docker}"
if [ "$CONTAINER_RUNTIME" != docker ]; then
    echo "Error: Only Docker is supported." >&2
    exit 1
fi
CONTAINER_NAME="subench_engine"
NODE=""
CLI_WORKSPACE_PATH=""
CLI_MODEL_PATH=""
CLI_IMAGE=""

# ---- Usage ----
usage() {
    cat << 'EOF'
SUBench Execute Engine - Create container and run benchmarks

Usage: execute_engine.sh <mode> [OPTIONS]

Modes:
  attention   Attention decode benchmark (single node, single GPU)
  moe         MoE expert GEMM benchmark (single node, supports multi-GPU)
  deepep      DeepEP low-latency comm test (multi-node)

Common Options:
  --node IP               Target node IP (default: localhost)
  --config FILE           Config file (default: config.yaml)
  --workspace-path PATH   Override workspace path from config
  --model-path PATH       Override model path from config
  --image IMAGE           Override container image from config
  --container-name NAME   Container name (default: subench_engine)
  --keep-container        Don't remove container after execution
  --local                 Run locally without SSH (default if --node not set)

Local benchmark output is retained in results/engine/ using logical rank names.

Attention Options (passed to attention_benchmark.py):
  --model-name NAME       Model directory name under model_path
  --attn-type TYPE        mla or qga (required if no --model-name)
  --num-q-heads N         Number of query heads
  --num-kv-heads N        Number of KV heads (QGA only)
  --head-dim N            Head dimension (QGA only)
  --kv-lora-rank N        KV LoRA rank (MLA only)
  --batch-sizes LIST      Comma-separated batch sizes
  --kv-lens LIST          Comma-separated KV lengths
  --csv PATH              CSV output path (inside container)

MoE Options (passed to moe_benchmark.py):
  --model-name NAME       Model directory name under model_path
  --hidden-size N         Hidden size (manual mode)
  --moe-intermediate-size N
  --num-experts N         Number of experts
  --topk N                Top-K experts
  --ep-list LIST          Comma-separated EP values
  --bs-start N            Batch size start
  --bs-end N              Batch size end
  --gpus N                Number of logical GPUs for independent tasks
  --csv PATH              CSV output path (inside container)

DeepEP Options:
  --world-size N          Number of nodes (omit for a single-node test)
  --num-tokens N          Tokens per test (default: 256)
  --num-processes N       Processes per node (or configure gpus_per_node)

Environment Variables:
  SUDO_PASSWORD           Sudo password (non-root only)
  CONTAINER_RUNTIME       Container runtime: docker
EOF
    exit 0
}

# ---- Parse config ----
parse_config() {
    if [ ! -f "$CONFIG_FILE" ]; then
        echo -e "${RED}Error: Configuration file not found.${NC}"
        exit 1
    fi
    CONFIG_JSON=$(python3 - "$CONFIG_FILE" <<'PYCONFIG'
import json, sys, yaml
try:
    with open(sys.argv[1]) as source:
        print(json.dumps(yaml.safe_load(source) or {}))
except Exception:
    print("Error: Cannot read configuration.", file=sys.stderr)
    sys.exit(1)
PYCONFIG
)
}

get_config_value() {
    local key="$1"
    local default="${2:-}"
    echo "$CONFIG_JSON" | python3 -c "
import sys, json
config = json.load(sys.stdin)
keys = '$key'.split('.')
val = config
for k in keys:
    val = val.get(k, None) if isinstance(val, dict) else None
    if val is None:
        break
print(val if val is not None else '$default')
"
}

get_nccl_env_args() {
    echo "$CONFIG_JSON" | python3 -c "
import sys, json, shlex
config = json.load(sys.stdin)
nccl = config.get('nccl_env', {})
args = ' '.join('-e ' + shlex.quote(f'{k}={v}') for k, v in nccl.items())
print(args)
"
}

# ---- Container helpers ----
quote_arg() { printf '%q' "$1"; }
quote_args() { local arg; for arg in "$@"; do printf '%q ' "$arg"; done; }

run_local() {
    if [ "$(id -u)" -eq 0 ]; then
        bash -c "$1"
    elif [ -n "${SUDO_PASSWORD:-}" ]; then
        printf '%s\n' "$SUDO_PASSWORD" | sudo -S -p '' bash -c "$1"
    else
        sudo -n bash -c "$1"
    fi
}

exec_on_node() {
    local node="$1"
    local cmd="$2"
    if [ "$IS_LOCAL" = "true" ] && [ "$node" = "$NODE" ]; then
        run_local "$cmd"
    else
        python3 "${PROJECT_ROOT}/manager/ssh_util.py" exec_on_node "$node" "$cmd" 2>&1
    fi
}

exec_in_container() {
    local node="$1"
    local container="$2"
    local cmd="$3"
    if [ "$IS_LOCAL" = "true" ] && [ "$node" = "$NODE" ]; then
        run_local "docker exec $(quote_arg "$container") bash -c $(quote_arg "$cmd")"
    else
        python3 "${PROJECT_ROOT}/manager/ssh_util.py" exec_in_container "$node" "$container" "$cmd"
    fi
}

run_benchmark_logged() {
    local benchmark_name="$1"
    local command="$2"
    local log_dir="${PROJECT_ROOT}/results/engine"
    local output_log
    if ! mkdir -p "$log_dir" 2>/dev/null; then
        echo "Error: Cannot create the local benchmark results directory." >&2
        return 1
    fi
    if ! output_log=$(mktemp "${log_dir}/${benchmark_name}_node0_rank0_XXXXXXXX.log" 2>/dev/null); then
        echo "Error: Cannot create a local benchmark log." >&2
        return 1
    fi
    if exec_in_container "$NODE" "$CONTAINER_NAME" "$command" >"$output_log" 2>&1; then
        echo "Benchmark measurements saved in the local results directory."
    else
        echo "Error: Benchmark failed on logical node 0. Diagnostics saved locally." >&2
        return 1
    fi
}

ensure_container() {
    local node="$1"
    local container_name="$2"

    local logical_rank="${3:-0}"
    echo -e "${YELLOW}[1/3] Checking Docker container on logical node ${logical_rank}...${NC}"

    local running_check
    running_check=$(exec_on_node "$node" \
        "docker inspect --format '{{.State.Running}}' $(quote_arg "$container_name")" 2>/dev/null || true)

    if [ "$running_check" = true ]; then
        echo -e "  ${GREEN}Container already running${NC}"
        return 0
    fi

    echo "  Container not running, creating..."
    exec_on_node "$node" "docker rm -f $(quote_arg "$container_name") >/dev/null 2>&1 || true" >/dev/null 2>&1 || true

    local env_args
    env_args=$(get_nccl_env_args)

    local vol_args="-v $(quote_arg "${WORKSPACE_PATH}:${WORKSPACE_PATH}")"
    if [ -n "$MODEL_PATH" ]; then
        vol_args="$vol_args -v $(quote_arg "${MODEL_PATH}:${MODEL_PATH}")"
    fi

    local gpu_args="$DOCKER_GPU_ARGS"
    local shm_args=""
    if [ -n "$SHM_SIZE" ]; then
        shm_args="--shm-size $(quote_arg "$SHM_SIZE")"
    fi
    local run_cmd="docker run -td --name $(quote_arg "$container_name") --net host --ipc host $gpu_args $shm_args $env_args $vol_args $(quote_arg "$IMAGE") sleep infinity"

    local result
    if result=$(exec_on_node "$node" "$run_cmd" 2>&1); then
        echo -e "  ${GREEN}Docker container created${NC}"
    else
        echo -e "  ${RED}Failed to create container${NC}"
        echo "  Check the configured Docker runtime and image."
        exit 1
    fi
}

cleanup_container() {
    local node="$1"
    local container_name="$2"
    if [ "$KEEP_CONTAINER" = "true" ]; then
        echo -e "${YELLOW}Keeping Docker container for further tests${NC}"
        return 0
    fi
    echo -e "${YELLOW}Cleaning up Docker container${NC}"
    exec_on_node "$node" "docker rm -f $(quote_arg "$container_name") >/dev/null 2>&1 || true" >/dev/null 2>&1 || true
    echo -e "  ${GREEN}Done${NC}"
}

# ================================================================
# Mode: attention
# ================================================================
run_attention() {
    local model_name=""
    local extra_args=()

    # Parse attention-specific args
    while [[ $# -gt 0 ]]; do
        case $1 in
            --model-name) model_name="$2"; shift 2 ;;
            --attn-type|--num-q-heads|--num-kv-heads|--head-dim|\
            --kv-lora-rank|--qk-nope-head-dim|--qk-rope-head-dim|\
            --batch-sizes|--batch-start|--batch-end|--batch-step|\
            --kv-lens|--page-size|--warmup-iters|--bench-iters|--csv)
                extra_args+=("$1" "$2"); shift 2 ;;
            *) echo -e "${RED}Unknown attention option: $1${NC}"; exit 1 ;;
        esac
    done

    # Build python command
    local py_cmd="python $(quote_arg "${WORKSPACE_PATH}/executor/compute/attention_benchmark.py")"
    if [ -n "$model_name" ] && [ -n "$MODEL_PATH" ]; then
        py_cmd="$py_cmd --model $(quote_arg "${MODEL_PATH}/${model_name}")"
    fi
    py_cmd="$py_cmd $(quote_args ${extra_args[@]+"${extra_args[@]}"})"

    ensure_container "$NODE" "$CONTAINER_NAME"

    echo -e "${YELLOW}[2/3] Running attention benchmark...${NC}"
    local benchmark_status=0
    run_benchmark_logged attention "$py_cmd" || benchmark_status=$?

    echo -e "${YELLOW}[3/3] Cleanup...${NC}"
    cleanup_container "$NODE" "$CONTAINER_NAME"
    [ "$benchmark_status" -eq 0 ] || return "$benchmark_status"
    echo -e "${GREEN}Attention benchmark completed!${NC}"
}

# ================================================================
# Mode: moe
# ================================================================
run_moe() {
    local model_name=""
    local extra_args=()

    while [[ $# -gt 0 ]]; do
        case $1 in
            --model-name) model_name="$2"; shift 2 ;;
            --hidden-size|--moe-intermediate-size|--num-experts|--topk|\
            --ep-list|--batch-sizes|--bs-start|--bs-end|--bs-step|\
            --gemm-types|--num-runs|--num-warmup|--gpus|--csv)
                extra_args+=("$1" "$2"); shift 2 ;;
            --skip-correctness)
                extra_args+=("$1"); shift ;;
            *) echo -e "${RED}Unknown moe option: $1${NC}"; exit 1 ;;
        esac
    done

    local py_cmd="python $(quote_arg "${WORKSPACE_PATH}/executor/compute/moe_benchmark.py")"
    if [ -n "$model_name" ] && [ -n "$MODEL_PATH" ]; then
        py_cmd="$py_cmd --model $(quote_arg "${MODEL_PATH}/${model_name}")"
    fi
    py_cmd="$py_cmd $(quote_args ${extra_args[@]+"${extra_args[@]}"})"

    ensure_container "$NODE" "$CONTAINER_NAME"

    echo -e "${YELLOW}[2/3] Running MoE benchmark...${NC}"
    local benchmark_status=0
    run_benchmark_logged moe "$py_cmd" || benchmark_status=$?

    echo -e "${YELLOW}[3/3] Cleanup...${NC}"
    cleanup_container "$NODE" "$CONTAINER_NAME"
    [ "$benchmark_status" -eq 0 ] || return "$benchmark_status"
    echo -e "${GREEN}MoE benchmark completed!${NC}"
}

# ================================================================
# Mode: deepep
# ================================================================
run_deepep() {
    local world_size=""
    local num_tokens="256"
    local num_processes="$(get_config_value gpus_per_node)"
    local extra_args=()

    while [[ $# -gt 0 ]]; do
        case $1 in
            --world-size) world_size="$2"; shift 2 ;;
            --num-tokens) num_tokens="$2"; shift 2 ;;
            --num-processes) num_processes="$2"; shift 2 ;;
            --hidden|--num-topk|--num-experts)
                extra_args+=("$1" "$2"); shift 2 ;;
            --allow-mnnvl|--disable-nvlink|--use-logfmt|--pressure-test|--no-kineto-profile)
                extra_args+=("$1"); shift ;;
            *) echo -e "${RED}Unknown deepep option: $1${NC}"; exit 1 ;;
        esac
    done

    if ! [[ "$num_processes" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: Set --num-processes or a positive gpus_per_node." >&2
        return 1
    fi
    if ! [[ "$num_tokens" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: --num-tokens must be a positive integer." >&2
        return 1
    fi

    if [ -z "$world_size" ]; then
        # Single-node mode: run test_low_latency.py directly in container
        echo -e "${YELLOW}Single-node DeepEP test (no --world-size)${NC}"
        ensure_container "$NODE" "$CONTAINER_NAME"

        local py_cmd="python $(quote_arg "${WORKSPACE_PATH}/executor/comm/test_low_latency.py") --num-processes $num_processes --num-tokens $num_tokens $(quote_args ${extra_args[@]+"${extra_args[@]}"})"

        echo -e "${YELLOW}[2/3] Running DeepEP test...${NC}"
        local benchmark_status=0
        run_benchmark_logged deepep "$py_cmd" || benchmark_status=$?

        echo -e "${YELLOW}[3/3] Cleanup...${NC}"
        cleanup_container "$NODE" "$CONTAINER_NAME"
        [ "$benchmark_status" -eq 0 ] || return "$benchmark_status"
        echo -e "${GREEN}DeepEP test completed!${NC}"
    else
        if ! [[ "$world_size" =~ ^[1-9][0-9]*$ ]]; then
            echo "Error: --world-size must be a positive logical node count." >&2
            return 1
        fi
        # Multi-node mode: use launch script
        echo -e "${YELLOW}Multi-node DeepEP test (world_size=$world_size)${NC}"

        # Read nodelist: try existing file first, then auto-discover
        local nodelist_file="${WORKSPACE_PATH}/tmp/nodelist"
        if [ ! -f "$nodelist_file" ]; then
            nodelist_file=$(ls "${WORKSPACE_PATH}/tmp/nodelist_"* 2>/dev/null | head -1 || true)
        fi

        if [ -z "$nodelist_file" ] || [ ! -f "$nodelist_file" ]; then
            echo "  No existing nodelist found, auto-discovering nodes..."
            local discovered_ips
            discovered_ips=$(python3 "${PROJECT_ROOT}/manager/node_discovery.py" --config "$CONFIG_FILE" 2>/dev/null)

            if [ -z "$discovered_ips" ]; then
                echo -e "${RED}Error: Auto-discovery failed. Set ip_list in config.yaml or run 'subench.sh setup' first.${NC}"
                exit 1
            fi

            # Detect local IP (master): first IP that matches a local interface
            local local_ip
            local_ip=$(python3 -c "
import subprocess, re
discovered = '''$discovered_ips'''.split()
try:
    result = subprocess.run(['hostname', '-I'], capture_output=True, text=True)
    local_ips = result.stdout.strip().split()
except:
    local_ips = []
# Find first discovered IP that is local
for ip in discovered:
    if ip in local_ips:
        print(ip)
        break
else:
    # Fallback: use first discovered IP
    print(discovered[0] if discovered else '')
" 2>/dev/null)

            if [ -z "$local_ip" ]; then
                echo -e "${RED}Error: Cannot determine local IP from discovered nodes${NC}"
                exit 1
            fi

            echo "  Discovered logical nodes for the test."

            # Write temporary nodelist (master first, then others)
            mkdir -p "${WORKSPACE_PATH}/tmp" 2>/dev/null || true
            nodelist_file="${WORKSPACE_PATH}/tmp/nodelist_auto"
            echo "$local_ip" > "$nodelist_file"
            for ip in $discovered_ips; do
                if [ "$ip" != "$local_ip" ]; then
                    echo "$ip" >> "$nodelist_file"
                fi
            done
            echo "  Node selection recorded."
        fi

        NODE_IPS=()
        while IFS= read -r selected_node || [ -n "$selected_node" ]; do
            [[ "$selected_node" =~ ^[[:space:]]*$ ]] || NODE_IPS+=("$selected_node")
        done < "$nodelist_file"
        if [ "${#NODE_IPS[@]}" -lt "$world_size" ]; then
            echo -e "${RED}Error: nodelist has ${#NODE_IPS[@]} nodes, need $world_size${NC}"
            exit 1
        fi

        # Ensure containers on all nodes
        for (( rank=0; rank<world_size; rank++ )); do
            local node_ip="${NODE_IPS[$rank]}"
            local cname="${CONTAINER_NAME}_rank${rank}"
            ensure_container "$node_ip" "$cname" "$rank"
        done

        # Launch test via the launch script
        echo -e "${YELLOW}[2/3] Launching DeepEP test across $world_size nodes...${NC}"
        NODELIST_FILE="$nodelist_file" \
        CONTAINER_PREFIX="$CONTAINER_NAME" \
        CONTAINER_RUNTIME="$CONTAINER_RUNTIME" \
        TEST_SCRIPT="${WORKSPACE_PATH}/executor/comm/test_low_latency.py" \
        bash "${SCRIPT_DIR}/comm/launch_deepep_ll_test_from_master.sh" "$world_size" "$num_tokens" --num-processes "$num_processes" ${extra_args[@]+"${extra_args[@]}"}

        echo -e "${YELLOW}[3/3] Cleanup...${NC}"
        if [ "$KEEP_CONTAINER" != "true" ]; then
            for (( rank=0; rank<world_size; rank++ )); do
                local node_ip="${NODE_IPS[$rank]}"
                local cname="${CONTAINER_NAME}_rank${rank}"
                cleanup_container "$node_ip" "$cname"
            done
        fi
        echo -e "${GREEN}DeepEP multi-node test completed!${NC}"
    fi
}

# ================================================================
# Main
# ================================================================
if [ $# -eq 0 ]; then
    usage
fi

MODE="$1"
shift

if [ "$MODE" = "--help" ] || [ "$MODE" = "-h" ]; then
    usage
fi

# Parse common options first, collect mode-specific args
KEEP_CONTAINER=false
IS_LOCAL=false
MODE_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --node) NODE="$2"; shift 2 ;;
        --config) CONFIG_FILE="$2"; shift 2 ;;
        --workspace-path) CLI_WORKSPACE_PATH="$2"; shift 2 ;;
        --model-path) CLI_MODEL_PATH="$2"; shift 2 ;;
        --image) CLI_IMAGE="$2"; shift 2 ;;
        --container-name) CONTAINER_NAME="$2"; shift 2 ;;
        --keep-container) KEEP_CONTAINER=true; shift ;;
        --local) IS_LOCAL=true; shift ;;
        *) MODE_ARGS+=("$1"); shift ;;
    esac
done

# If no --node, assume local
if [ -z "$NODE" ]; then
    IS_LOCAL=true
    NODE="localhost"
fi

# Parse config
parse_config

# Resolve paths
IMAGE="${CLI_IMAGE:-$(get_config_value image)}"
WORKSPACE_PATH="${CLI_WORKSPACE_PATH:-$(get_config_value workspace_path .)}"
MODEL_PATH="${CLI_MODEL_PATH:-$(get_config_value model_path)}"

# Resolve workspace to absolute path
if [[ "$WORKSPACE_PATH" == "." ]]; then
    WORKSPACE_PATH="$PROJECT_ROOT"
elif [[ "$WORKSPACE_PATH" != /* ]]; then
    WORKSPACE_PATH="$(cd "$PROJECT_ROOT" && cd "$WORKSPACE_PATH" && pwd)"
fi

GPU_IDS="$(get_config_value gpu_ids all)"
SHM_SIZE="$(get_config_value shm_size)"
if [ -z "$IMAGE" ] || [[ "$IMAGE" == *'<'* ]]; then
    echo "Error: Set --image 'lmsysorg/sglang:<compatible-tag>' or configure a compatible image." >&2
    exit 1
fi
python3 "${PROJECT_ROOT}/manager/ssh_util.py" validate_image "$IMAGE"
DOCKER_GPU_ARGS=$(python3 "${PROJECT_ROOT}/manager/ssh_util.py" docker_gpu_args "$GPU_IDS")

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}  SUBench Execute Engine${NC}"
echo -e "${GREEN}======================================${NC}"
echo "  Mode      : $MODE"


echo "  Runtime   : Docker"



echo -e "${GREEN}======================================${NC}"
echo ""

# Dispatch to mode handler
case "$MODE" in
    attention) run_attention ${MODE_ARGS[@]+"${MODE_ARGS[@]}"} ;;
    moe)      run_moe ${MODE_ARGS[@]+"${MODE_ARGS[@]}"} ;;
    deepep)   run_deepep ${MODE_ARGS[@]+"${MODE_ARGS[@]}"} ;;
    *)
        echo -e "${RED}Unknown mode: $MODE${NC}"
        echo "Available modes: attention, moe, deepep"
        exit 1
        ;;
esac

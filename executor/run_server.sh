#!/bin/bash
# Modified for the SUBench source distribution: neutral configuration and output.
#
# run_server.sh - Launch distributed SGLang server across containers
#
# Usage: ./run_server.sh --command "python -m sglang.launch_server ..." [--master-ip IP] [--config config.yaml]
#
# This script:
# 1. Reads configuration and node list from run_container.sh
# 2. Cleans previous processes on all nodes
# 3. Parses the command to extract TP/EP/port/dist-init-addr
# 4. Adds missing parameters from config (model-path, host, etc.)
# 5. Launches server on each node with proper --node-rank
# 6. Redirects output to logs (master/worker)
# 7. Polls health endpoint to verify server is ready
#

set -e

quote_arg() { printf '%q' "$1"; }
command_value() {
    python3 -c 'import shlex,sys; a=shlex.split(sys.argv[1]); key=sys.argv[2]; print(next((a[i+1] for i,x in enumerate(a[:-1]) if x==key), ""))' "$COMMAND" "$1"
}

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
CONFIG_FILE="config.yaml"
COMMAND=""
MASTER_IP=""
PD_MODE=""  # Empty = unified mode
CLI_WORKSPACE_PATH=""
CLI_MODEL_PATH=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            printf '%s\n' \
                'SUBench SGLang server launcher' \
                'Usage: run_server.sh --command "python -m sglang.launch_server ..." [OPTIONS]' \
                '  --config FILE          Configuration file' \
                '  --master-ip HOST       Configured master address; defaults to the first configured node' \
                '  --pd prefill|decode    Optional disaggregated service role' \
                '  --workspace-path PATH  Override the configured workspace' \
                '  --model-path PATH      Override the configured model directory'
            exit 0
            ;;
        --command)
            COMMAND="$2"
            shift 2
            ;;
        --master-ip)
            MASTER_IP="$2"
            shift 2
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --workspace-path)
            CLI_WORKSPACE_PATH="$2"
            shift 2
            ;;
        --model-path)
            CLI_MODEL_PATH="$2"
            shift 2
            ;;
        --pd)
            PD_MODE="$2"
            if [[ "$PD_MODE" != "prefill" && "$PD_MODE" != "decode" ]]; then
                echo -e "${RED}Error: --pd must be 'prefill' or 'decode'${NC}"
                exit 1
            fi
            shift 2
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Usage: run_server.sh --command \"...\" --master-ip IP [OPTIONS]"
            echo "  --workspace-path PATH  Override workspace path"
            echo "  --model-path PATH      Override model path"
            echo "  --pd {prefill|decode}  PD disaggregation mode"
            echo "  --config FILE          Config file (default: config.yaml)"
            exit 1
            ;;
    esac
done

# Validate required arguments
if [ -z "$COMMAND" ]; then
    echo -e "${RED}Error: --command is required${NC}"
    echo "Usage: run_server.sh --command \"...\" [--master-ip IP] [--pd {prefill|decode}] [--config FILE]"
    echo ""
    echo "Examples:"
    echo "  run_server.sh --command \"python -m sglang.launch_server ...\"                             # Auto-detect master"
    echo "  run_server.sh --master-ip <master-host> --command \"python -m sglang.launch_server ...\"             # Unified"
    echo "  run_server.sh --master-ip <master-host> --pd prefill --command \"python -m sglang.launch_server ...\" # Prefill"
    echo "  run_server.sh --master-ip <decode-host> --pd decode --command \"python -m sglang.launch_server ...\"  # Decode"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# Auto-detect master IP if not provided
if [ -z "$MASTER_IP" ]; then
    DISCOVERED_IPS=$(python3 manager/node_discovery.py --config "$CONFIG_FILE" 2>/dev/null)
    MASTER_IP=$(printf '%s\n' "$DISCOVERED_IPS" | awk 'NF {print $1; exit}')
    if [ -z "$MASTER_IP" ]; then
        echo -e "${RED}Error: Cannot auto-detect master IP. Provide --master-ip explicitly.${NC}"
        exit 1
    fi
    echo "Selected logical master node."
fi

# Auto-complete master IP: if only last octet given, match from discovered nodes
if [[ "$MASTER_IP" =~ ^[0-9]+$ ]]; then
    DISCOVERED_IPS=$(python3 manager/node_discovery.py --config "$CONFIG_FILE" 2>/dev/null)
    MATCHED_IP=$(echo "$DISCOVERED_IPS" | tr ' ' '\n' | grep "\.${MASTER_IP}$" | head -1)
    if [ -n "$MATCHED_IP" ]; then
        MASTER_IP="$MATCHED_IP"
        echo "Resolved logical master node."
    else
        echo -e "${RED}Error: Cannot resolve the requested logical master node.${NC}"
        echo "  Check the configured node list."
        exit 1
    fi
fi

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}SGLang Server Launcher${NC}"
echo -e "${GREEN}======================================${NC}"
echo "Configuration selected."

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo -e "${RED}Error: Configuration file not found.${NC}"
    exit 1
fi

# Parse configuration first to get workspace path
echo -e "${YELLOW}[1/6] Reading configuration...${NC}"
CONFIG=$(python3 - "$CONFIG_FILE" <<'PYCONFIG'
import json, sys, yaml
try:
    with open(sys.argv[1]) as source:
        print(json.dumps(yaml.safe_load(source) or {}))
except Exception:
    print("Error: Cannot read configuration.", file=sys.stderr)
    sys.exit(1)
PYCONFIG
)

WORKSPACE_PATH="${CLI_WORKSPACE_PATH:-$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config['workspace_path'])")}"
MODEL_PATH="${CLI_MODEL_PATH:-$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config['model_path'])")}"
MODEL_NAME=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config['model_name'])")
if [[ "$WORKSPACE_PATH" != /* ]]; then
    WORKSPACE_PATH="$PROJECT_ROOT/$WORKSPACE_PATH"
fi

# Master IP must be provided via CLI
echo "  Master: logical node 0"

# Check if node list exists
if [ -n "$PD_MODE" ]; then
    NODE_LIST_FILE="$WORKSPACE_PATH/tmp/nodelist_${PD_MODE}_${MASTER_IP}"
else
    NODE_LIST_FILE="$WORKSPACE_PATH/tmp/nodelist_${MASTER_IP}"
fi
if [ ! -f "$NODE_LIST_FILE" ]; then
    echo -e "${RED}Error: Deployment node record not found.${NC}"
    echo "  Prepare the logical nodes before launching the service."
    if [ -n "$PD_MODE" ]; then
        echo "  Use the setup command with the selected service mode."
    else
        echo "  Use the setup command before launching the service."
    fi
    exit 1
fi

# Read node list
NODES=($(cat "$NODE_LIST_FILE"))
NNODES=${#NODES[@]}
echo "Nodes: $NNODES"

# Read SGLang default parameters
# Read SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK from nccl_env (not from sglang_defaults)
MAX_DISPATCH_TOKENS=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('nccl_env', {}).get('SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK', '256'))")
MEM_FRACTION=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('mem_fraction_static', 0.9))")
PAGE_SIZE=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('page_size', 32))")
LOAD_FORMAT=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('load_format', 'auto'))")
TRUST_REMOTE_CODE=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(str(config.get('sglang_defaults', {}).get('trust_remote_code', False)).lower())")
TOOL_CALL_PARSER=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); val=config.get('sglang_defaults', {}).get('tool_call_parser'); print(val if val else '')")
DISABLE_RADIX=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('disable_radix_cache', False))")
DISABLE_SHARED_FUSION=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('disable_shared_experts_fusion', False))")
EP_REDUNDANT=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('ep_num_redundant_experts', 0))")
DEEPEP_MODE=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('deepep_mode', 'auto'))")
DECODE_LOG_INTERVAL=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('decode_log_interval', 40))")
WATCHDOG_TIMEOUT=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('watchdog_timeout', 600))")
CUDA_GRAPH_MAX_BS=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('cuda_graph_max_bs', 256))")
CUDA_GRAPH_BS=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('cuda_graph_bs', 256))")
DISABLE_CUDA_GRAPH=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('disable_cuda_graph', False))")
CHUNKED_PREFILL_BASE=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('sglang_defaults', {}).get('chunked_prefill_base_size', 16384))")

echo "  Workspace configured."
echo "  Model configured."
echo "  Master: logical node 0"
echo "  Max dispatch tokens per rank: $MAX_DISPATCH_TOKENS"

# Authentication: Root user runs directly, non-root uses sudo (NOPASSWD or SUDO_PASSWORD env var)
SUDO_PASSWORD="${SUDO_PASSWORD:-}"

# Parse command to extract parameters
echo -e "${YELLOW}[2/6] Parsing command parameters...${NC}"
TP_SIZE=$(command_value --tp-size)
EP_SIZE=$(command_value --ep-size)
DP_SIZE=$(command_value --dp-size)
PORT=$(command_value --port)
DIST_INIT_ADDR=$(command_value --dist-init-addr)
CMD_DEEPEP_MODE=$(command_value --deepep-mode)

# Use SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK from config
DEEPEP_MAX_DISPATCH_TOKENS="$MAX_DISPATCH_TOKENS"

echo "  TP size: ${TP_SIZE:-not specified}"
echo "  EP size: ${EP_SIZE:-not specified}"
echo "  DP size: ${DP_SIZE:-not specified}"
echo "  Port: ${PORT:-not specified}"
echo "  Distributed initialization configured."

# Apply logical defaults for missing parallel configuration.
TP_SIZE=${TP_SIZE:-1}
DP_SIZE=${DP_SIZE:-1}

# Check if using DeepEP - if so, EP defaults to TP (SGLang auto-adjusts EP=TP for DeepEP)
USE_DEEPEP=$(echo "$COMMAND" | grep -o "deepep" || echo "")
if [ -n "$USE_DEEPEP" ] && [ -z "$EP_SIZE" ]; then
    EP_SIZE=$TP_SIZE
    echo "  DeepEP detected: EP size auto-set to TP size ($EP_SIZE)"
else
    EP_SIZE=${EP_SIZE:-1}
fi

# Construct parallel configuration string
TPEPDP="TP${TP_SIZE}EP${EP_SIZE}DP${DP_SIZE}"
echo "  Parallel configuration: $TPEPDP"

echo "  DeepEP max dispatch tokens per rank: $DEEPEP_MAX_DISPATCH_TOKENS"

# Augment command with missing parameters
echo -e "${YELLOW}[4/7] Augmenting command with missing parameters...${NC}"
AUGMENTED_CMD="$COMMAND"
if ! echo "$COMMAND" | grep -q -- "--model-path" && { [ -z "$MODEL_PATH" ] || [ -z "$MODEL_NAME" ]; }; then
    echo "Error: Configure the model directory and model name." >&2
    exit 1
fi

# Add model-path if not present
if ! echo "$AUGMENTED_CMD" | grep -q -- "--model-path"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --model-path $(quote_arg "$MODEL_PATH/$MODEL_NAME")"
    echo "  Added configured model path."
fi

# Add host if not present
if ! echo "$AUGMENTED_CMD" | grep -q -- "--host"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --host 0.0.0.0"
    echo "  Added wildcard listen address."
fi

# Add load-format if not present
if ! echo "$AUGMENTED_CMD" | grep -q -- "--load-format"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --load-format $LOAD_FORMAT"
    echo "  Added --load-format $LOAD_FORMAT"
fi

# Add trust-remote-code if true and not present
if [ "$TRUST_REMOTE_CODE" = "true" ] && ! echo "$AUGMENTED_CMD" | grep -q -- "--trust-remote-code"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --trust-remote-code"
    echo "  Added --trust-remote-code"
fi

# Add tool-call-parser if specified and not present
if [ -n "$TOOL_CALL_PARSER" ] && ! echo "$AUGMENTED_CMD" | grep -q -- "--tool-call-parser"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --tool-call-parser $TOOL_CALL_PARSER"
    echo "  Added --tool-call-parser $TOOL_CALL_PARSER"
fi

# Add disable-radix-cache (ALWAYS - for all modes)
if ! echo "$AUGMENTED_CMD" | grep -q -- "--disable-radix-cache"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --disable-radix-cache"
    echo "  Added --disable-radix-cache (required for all modes)"
fi

# Add attention data parallelism only when explicitly configured.
ENABLE_DP_ATTENTION=$(echo "$CONFIG" | python3 -c "import json,sys; print(str(json.load(sys.stdin).get('sglang_defaults', {}).get('enable_dp_attention', False)).lower())")
if [ "$ENABLE_DP_ATTENTION" = true ] && ! echo "$AUGMENTED_CMD" | grep -q -- "--enable-dp-attention"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --enable-dp-attention"
    echo "  Added configured attention data parallelism."
fi

# Add disable-shared-experts-fusion if true and not present
if [ "$DISABLE_SHARED_FUSION" = "True" ] && ! echo "$AUGMENTED_CMD" | grep -q -- "--disable-shared-experts-fusion"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --disable-shared-experts-fusion"
    echo "  Added --disable-shared-experts-fusion"
fi

# Add mem-fraction-static if not present
if ! echo "$AUGMENTED_CMD" | grep -q -- "--mem-fraction-static"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --mem-fraction-static $MEM_FRACTION"
    echo "  Added --mem-fraction-static $MEM_FRACTION"
fi

# Add page-size if not present
if ! echo "$AUGMENTED_CMD" | grep -q -- "--page-size"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --page-size $PAGE_SIZE"
    echo "  Added --page-size $PAGE_SIZE"
fi

# Add ep-num-redundant-experts if non-zero and not present
if [ "$EP_REDUNDANT" -gt 0 ] && ! echo "$AUGMENTED_CMD" | grep -q -- "--ep-num-redundant-experts"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --ep-num-redundant-experts $EP_REDUNDANT"
    echo "  Added --ep-num-redundant-experts $EP_REDUNDANT"
fi

# Add deepep-mode if not auto and not present
if [ "$DEEPEP_MODE" != "auto" ] && ! echo "$AUGMENTED_CMD" | grep -q -- "--deepep-mode"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --deepep-mode $DEEPEP_MODE"
    echo "  Added --deepep-mode $DEEPEP_MODE"
fi

# Add decode-log-interval if not present (20 for unified, 1 for PD mode)
if ! echo "$AUGMENTED_CMD" | grep -q -- "--decode-log-interval"; then
    if [ -n "$PD_MODE" ]; then
        AUGMENTED_CMD="$AUGMENTED_CMD --decode-log-interval 1"
        echo "  Added --decode-log-interval 1 (PD mode)"
    else
        AUGMENTED_CMD="$AUGMENTED_CMD --decode-log-interval $DECODE_LOG_INTERVAL"
        echo "  Added --decode-log-interval $DECODE_LOG_INTERVAL (unified mode)"
    fi
fi

# Add watchdog-timeout if not present (ALWAYS - for all modes)
if ! echo "$AUGMENTED_CMD" | grep -q -- "--watchdog-timeout"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --watchdog-timeout $WATCHDOG_TIMEOUT"
    echo "  Added --watchdog-timeout $WATCHDOG_TIMEOUT"
fi

# Add PD-specific parameters if in PD mode
if [ -n "$PD_MODE" ]; then
    echo "  PD mode detected: $PD_MODE"

    # Add --disaggregation-mode
    if ! echo "$AUGMENTED_CMD" | grep -q -- "--disaggregation-mode"; then
        AUGMENTED_CMD="$AUGMENTED_CMD --disaggregation-mode $PD_MODE"
        echo "  Added --disaggregation-mode $PD_MODE"
    fi

    # Add --disaggregation-ib-device
    if ! echo "$AUGMENTED_CMD" | grep -q -- "--disaggregation-ib-device"; then
        IB_DEVICE=$(python3 -c "
import yaml
try:
    with open('$CONFIG_FILE', 'r') as f:
        config = yaml.safe_load(f)
        print(config.get('disaggregation', {}).get('ib_device', ''))
except:
    print('')
")
        if [ -n "$IB_DEVICE" ]; then
            AUGMENTED_CMD="$AUGMENTED_CMD --disaggregation-ib-device $(quote_arg "$IB_DEVICE")"
            echo "  Added configured communication device."
        fi
    fi
fi

# Add chunked-prefill-size if not present (base * DP, where base depends on deepep-mode)
if ! echo "$AUGMENTED_CMD" | grep -q -- "--chunked-prefill-size"; then
    # Determine which deepep-mode is being used (from command or config)
    EFFECTIVE_DEEPEP_MODE="${CMD_DEEPEP_MODE:-$DEEPEP_MODE}"

    # If deepep-mode is low_latency, use DEEPEP_MAX_DISPATCH_TOKENS as base
    # Otherwise, use chunked_prefill_base_size from config
    if [ "$EFFECTIVE_DEEPEP_MODE" = "low_latency" ]; then
        CHUNKED_PREFILL_SIZE=$((DEEPEP_MAX_DISPATCH_TOKENS * DP_SIZE))
        echo "  Added --chunked-prefill-size $CHUNKED_PREFILL_SIZE ($DEEPEP_MAX_DISPATCH_TOKENS * DP=$DP_SIZE) [deepep-mode: low_latency]"
    else
        CHUNKED_PREFILL_SIZE=$((CHUNKED_PREFILL_BASE * DP_SIZE))
        echo "  Added --chunked-prefill-size $CHUNKED_PREFILL_SIZE ($CHUNKED_PREFILL_BASE * DP=$DP_SIZE)"
    fi

    AUGMENTED_CMD="$AUGMENTED_CMD --chunked-prefill-size $CHUNKED_PREFILL_SIZE"
fi

# Note: cuda-graph parameters are NOT automatically added
# Users should specify these explicitly in their command if needed

# Keep explicit rendezvous settings; otherwise use the selected master.
if ! echo "$AUGMENTED_CMD" | grep -q -- "--dist-init-addr"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --dist-init-addr $(quote_arg "${MASTER_IP}:31000")"
fi
if ! echo "$AUGMENTED_CMD" | grep -q -- "--nnodes"; then
    AUGMENTED_CMD="$AUGMENTED_CMD --nnodes $NNODES"
fi

# Generate timestamp for logs in MMDD_hhmm format
MMDD=$(date +%m%d)
HHMM=$(date +%H%M)
TIMESTAMP="${MMDD}_${HHMM}"
echo "  Log timestamp: $TIMESTAMP (MMDD_hhmm format)"

# Select the logical master node.
MASTER_NODE="${NODES[0]}"

# Read profiler configuration
ENABLE_NSYS=$(python3 <<EOF
import yaml
with open('$CONFIG_FILE', 'r') as f:
    config = yaml.safe_load(f)
    print(config.get('profiler_config', {}).get('enable_nsys', False))
EOF
)

ENABLE_TORCH_PROFILER=$(python3 <<EOF
import yaml
with open('$CONFIG_FILE', 'r') as f:
    config = yaml.safe_load(f)
    print(config.get('profiler_config', {}).get('enable_torch_profiler', False))
EOF
)

NSYS_OUTPUT_PATH=$(python3 <<EOF
import yaml
with open('$CONFIG_FILE', 'r') as f:
    config = yaml.safe_load(f)
    print(config.get('profiler_config', {}).get('nsys_output_path', './result/nsys_traces'))
EOF
)

TORCH_PROFILER_OUTPUT_PATH=$(python3 <<EOF
import yaml
with open('$CONFIG_FILE', 'r') as f:
    config = yaml.safe_load(f)
    print(config.get('profiler_config', {}).get('torch_profiler_output_path', './result/traces'))
EOF
)

# Display profiler configuration
echo ""
echo -e "${YELLOW}Profiler Configuration:${NC}"
echo "  enable_nsys: $ENABLE_NSYS"
echo "  enable_torch_profiler: $ENABLE_TORCH_PROFILER"
if [ "$ENABLE_TORCH_PROFILER" = "True" ]; then
    echo "  Framework trace output configured."
fi
if [ "$ENABLE_NSYS" = "True" ]; then
    echo "  System trace output configured."
fi
echo ""

# Launch server on each node
echo -e "${YELLOW}[5/7] Launching servers...${NC}"
RANK=0
for NODE in "${NODES[@]}"; do
    if [ -n "$PD_MODE" ]; then
        CONTAINER_NAME="subench_sglang_${PD_MODE}_rank${RANK}"
    else
        CONTAINER_NAME="subench_sglang_benchmark_rank${RANK}"
    fi
    echo "  Launching server on logical node $RANK (rank $RANK)..."

    # Build command with node-rank
    NODE_CMD="$AUGMENTED_CMD --node-rank $RANK"

    # Determine log directory and file path
    if [ -n "$PD_MODE" ]; then
        LOG_DIR="$WORKSPACE_PATH/log/${PD_MODE}"
    else
        LOG_DIR="$WORKSPACE_PATH/log/worker"
    fi
    mkdir -p "$LOG_DIR" 2>/dev/null || true
    LOG_FILE="${LOG_DIR}/${TIMESTAMP}_${TPEPDP}_node${RANK}_rank${RANK}.log"

    # Set environment variables
    ENV_VARS="PYTHONUNBUFFERED=1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$DEEPEP_MAX_DISPATCH_TOKENS"

    # Add PyTorch profiler environment variable if enabled
    if [ "$ENABLE_TORCH_PROFILER" = "True" ]; then
        mkdir -p "$WORKSPACE_PATH/$TORCH_PROFILER_OUTPUT_PATH" 2>/dev/null || true
        ENV_VARS="$ENV_VARS SGLANG_TORCH_PROFILER_DIR=$WORKSPACE_PATH/$TORCH_PROFILER_OUTPUT_PATH"
    fi

    # Build launch command with nsys wrapper if enabled
    if [ "$ENABLE_NSYS" = "True" ]; then
        # Create nsys output directory
        mkdir -p "$WORKSPACE_PATH/$NSYS_OUTPUT_PATH" 2>/dev/null || true

        # Build nsys command
        NSYS_CMD="nsys profile \
            --capture-range=cudaProfilerApi \
            --capture-range-end=stop \
            --cuda-graph-trace=node \
            --output=$WORKSPACE_PATH/$NSYS_OUTPUT_PATH/rank${RANK}_\$(date +%Y%m%d_%H%M%S).nsys-rep \
            --export=none \
            --force-overwrite=true"

        LAUNCH_CMD="cd $(quote_arg "$WORKSPACE_PATH") && $ENV_VARS stdbuf -oL -eL nohup $NSYS_CMD $NODE_CMD > $(quote_arg "$LOG_FILE") 2>&1 < /dev/null &"
    else
        LAUNCH_CMD="cd $(quote_arg "$WORKSPACE_PATH") && $ENV_VARS stdbuf -oL -eL nohup $NODE_CMD > $(quote_arg "$LOG_FILE") 2>&1 < /dev/null &"
    fi

    # Execute in container (in background using &)
    python3 manager/ssh_util.py exec_in_container "$NODE" "$CONTAINER_NAME" \
        "$LAUNCH_CMD" >/dev/null 2>&1 || {
        echo "Error: Service launch failed on logical node $RANK." >&2
        exit 1
    }


    echo -e "    ${GREEN}Service command submitted for rank $RANK.${NC}"

    RANK=$((RANK + 1))
    sleep 0.1  # Small delay between launches
done

# Poll the selected service without printing endpoint or raw server output.
echo "Waiting for the logical master service."
if [ -n "$PORT" ]; then
    MAX_WAIT=600
    START_TIME=$(date +%s)
    while ! curl -fsS --connect-timeout 5 --max-time 5 "http://${MASTER_IP}:${PORT}/health" >/dev/null 2>&1; do
        if [ $(($(date +%s) - START_TIME)) -ge "$MAX_WAIT" ]; then
            echo "Error: Service readiness timeout on logical node 0." >&2
            exit 1
        fi
        sleep 5
    done
    echo "Service is ready on logical node 0."
else
    echo "Service commands submitted; configure a service port for readiness checks."
fi
echo "Deployment contains $NNODES logical nodes."
echo "Logs use logical node and rank identifiers in the configured log directory."

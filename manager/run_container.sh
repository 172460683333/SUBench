#!/bin/bash
# Modified for the SUBench source distribution: neutral configuration and output.
#
# run_container.sh - Launch Docker containers on multiple nodes
#
# Usage: ./run_container.sh --cur-node 4 [--master-ip node-a] [--config config.yaml]
#
# This script:
# 1. Checks GPU availability on nodes from ip_list
# 2. Selects N nodes with free GPUs (prioritizing by ip_list order)
# 3. Launches Docker containers on selected nodes
# 4. Creates log directories with proper permissions
# 5. Saves node list for run_server.sh
#

set -e

usage() {
    cat <<'EOF'
Usage: run_container.sh --cur-node N [OPTIONS]

Prepare Docker containers for a serving deployment on configured nodes.

Options:
  --cur-node N           Positive number of nodes to prepare
  --master-ip HOST       Master node endpoint (default: first configured node)
  --config FILE          Local configuration file
  --workspace-path PATH  Override the workspace directory
  --model-path PATH      Override the model directory (required for serving)
  --image IMAGE          Official lmsysorg/sglang image with an explicit tag
  --pd prefill|decode    Prepare a disaggregated serving deployment
  -h, --help             Show this help and exit
EOF
}

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
CONFIG_FILE="config.yaml"
CUR_NODE=""
MASTER_IP=""
PD_MODE=""  # Empty = unified mode, "prefill" or "decode" = PD mode
CLI_WORKSPACE_PATH=""
CLI_MODEL_PATH=""
CLI_IMAGE=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            usage
            exit 0
            ;;
        --cur-node)
            CUR_NODE="$2"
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
        --image)
            CLI_IMAGE="$2"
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
            echo -e "${RED}Unknown option${NC}"
            echo "Usage: run_container.sh --cur-node N --master-ip IP [OPTIONS]"
            echo "  --workspace-path PATH  Override workspace path"
            echo "  --model-path PATH      Override model path"
            echo "  --image IMAGE          Override container image"
            echo "  --pd {prefill|decode}  PD disaggregation mode"
            echo "  --config FILE          Config file (default: config.yaml)"
            exit 1
            ;;
    esac
done

# Setup master logging - log all terminal output to master log file
# Create log directory first
LOG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/log/master"
mkdir -p "$LOG_DIR" 2>/dev/null || true
MASTER_LOG="$LOG_DIR/$(date +%Y%m%d%H%M).log"

# Redirect all output (stdout and stderr) to both terminal and log file
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "Master logging initialized"
echo ""

# Validate required arguments
if [ -z "$CUR_NODE" ]; then
    echo -e "${RED}Error: --cur-node is required${NC}"
    echo "Usage: run_container.sh --cur-node N [--master-ip IP] [--pd {prefill|decode}] [--config FILE]"
    echo ""
    echo "Examples:"
    echo "  run_container.sh --cur-node 4                                    # Select configured master"
    echo "  run_container.sh --cur-node 4 --master-ip node-a                    # Unified mode"
    echo "  run_container.sh --cur-node 2 --master-ip node-a --pd prefill       # PD prefill cluster"
    echo "  run_container.sh --cur-node 2 --master-ip node-b --pd decode        # PD decode cluster"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# Use only user-configured nodes by default; environment discovery is opt-in.
if [ -z "$MASTER_IP" ]; then
    DISCOVERED_IPS=$(python3 manager/node_discovery.py --config "$CONFIG_FILE" 2>/dev/null)
    read -r MASTER_IP _ <<< "$DISCOVERED_IPS"
    if [ -z "$MASTER_IP" ]; then
        echo -e "${RED}Error: Configure nodes or provide --master-ip explicitly.${NC}"
        exit 1
    fi
    echo "Selected the first configured node as master"
fi

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}SGLang Container Launcher${NC}"
echo -e "${GREEN}======================================${NC}"
echo "Nodes to launch: $CUR_NODE"
echo "Master node configured"
echo "Configuration selected"

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo -e "${RED}Error: Configuration file not found${NC}"
    exit 1
fi

# Parse configuration
echo -e "${YELLOW}[1/9] Reading configuration...${NC}"
CONFIG=$(python3 - "$CONFIG_FILE" <<'PYCONFIG'
import json
import sys
import yaml
try:
    with open(sys.argv[1], 'r') as source:
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError("Expected a configuration mapping")
    print(json.dumps(config))
except Exception:
    print("Error: Unable to read configuration", file=sys.stderr)
    sys.exit(2)
PYCONFIG
)

# Master IP must be provided via CLI (no config fallback)
echo "  Master node configured"

# Read configured node addresses
IP_LIST=$(python3 manager/node_discovery.py --config "$CONFIG_FILE" 2>/dev/null)
if [ -z "$IP_LIST" ]; then
    echo -e "${RED}Error: No configured nodes. Set ip_list in config.yaml.${NC}"
    exit 1
fi
echo "  Configured nodes loaded"
IMAGE="${CLI_IMAGE:-$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config['image'])")}"
WORKSPACE_PATH="${CLI_WORKSPACE_PATH:-$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('workspace_path') or '.')")}"
MODEL_PATH="${CLI_MODEL_PATH:-$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('model_path') or '')")}"
GPUS_PER_NODE=$(echo "$CONFIG" | python3 -c "import sys, json; config=json.load(sys.stdin); print(config.get('gpus_per_node'))")

# Docker bind mounts require absolute container paths. Resolve relative settings
# against this source tree without requiring a matching local model directory.
if [[ "$WORKSPACE_PATH" == "." ]]; then
    WORKSPACE_PATH="$PROJECT_ROOT"
elif [[ "$WORKSPACE_PATH" != /* ]]; then
    WORKSPACE_PATH="$PROJECT_ROOT/$WORKSPACE_PATH"
fi
if [ -z "$MODEL_PATH" ]; then
    echo -e "${RED}Error: Configure model_path before preparing a serving deployment${NC}"
    exit 1
fi
if [[ "$MODEL_PATH" != /* ]]; then
    MODEL_PATH="$PROJECT_ROOT/$MODEL_PATH"
fi

if ! [[ "$CUR_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo -e "${RED}Error: --cur-node must be a positive integer${NC}"
    exit 1
fi
if ! [[ "$GPUS_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo -e "${RED}Error: Configure a positive integer gpus_per_node${NC}"
    exit 1
fi
python3 manager/ssh_util.py validate_image "$IMAGE"
GPU_IDS=$(echo "$CONFIG" | python3 -c "import sys, json; print(json.load(sys.stdin).get('gpu_ids', 'all'))")
GPU_ARGS=$(python3 manager/ssh_util.py docker_gpu_args "$GPU_IDS")
SHM_SIZE=$(echo "$CONFIG" | python3 -c "import sys, json; print(json.load(sys.stdin).get('shm_size') or '')")
SHM_ARGS=""
if [ -n "$SHM_SIZE" ]; then
    printf -v SHM_ARGS -- '--shm-size %q' "$SHM_SIZE"
fi
printf -v IMAGE_ARG '%q' "$IMAGE"
printf -v WORKSPACE_MOUNT '%q' "$WORKSPACE_PATH:$WORKSPACE_PATH"
printf -v MODEL_MOUNT '%q' "$MODEL_PATH:$MODEL_PATH"
echo "  Launch configuration validated"

# Read sudo password from environment variable or config (with default fallback)
# Authentication: Root user runs directly, non-root uses sudo (NOPASSWD or SUDO_PASSWORD env var)
SUDO_PASSWORD="${SUDO_PASSWORD:-}"

# Validate master_ip is in ip_list
echo -e "${YELLOW}[2/9] Validating master node...${NC}"
IP_VALID=false
for IP in $IP_LIST; do
    if [ "$IP" == "$MASTER_IP" ]; then
        IP_VALID=true
        break
    fi
done

if [ "$IP_VALID" == "false" ]; then
    echo -e "${RED}Error: Master node is not in ip_list${NC}"
    exit 1
fi
echo "  Master node is valid"

# Check for existing deployments (conflict detection)
echo -e "${YELLOW}[3/9] Checking for node conflicts...${NC}"
OCCUPIED_NODES=()
EXISTING_DEPLOYMENTS=()

# Find all nodelist files
for NODELIST in "$WORKSPACE_PATH/tmp/nodelist_"*; do
    if [ -f "$NODELIST" ]; then
        DEPLOYMENT_IP=$(basename "$NODELIST" | sed 's/nodelist_//')
        EXISTING_DEPLOYMENTS+=("$DEPLOYMENT_IP")

        # Read nodes used by this deployment
        while IFS= read -r NODE; do
            OCCUPIED_NODES+=("$NODE")
        done < "$NODELIST"
    fi
done

if [ ${#EXISTING_DEPLOYMENTS[@]} -gt 0 ]; then
    echo "  Found ${#EXISTING_DEPLOYMENTS[@]} existing deployment(s)"
    echo "  Occupied node records loaded"
else
    echo "  No existing deployments found"
fi

# Check if master_ip is already in use by another deployment
for DEPLOY in "${EXISTING_DEPLOYMENTS[@]}"; do
    if [ "$DEPLOY" == "$MASTER_IP" ]; then
        echo -e "${RED}Error: Master node already has an active deployment${NC}"
        echo "  Clean the existing deployment before launching"
        exit 1
    fi
done

# Check GPU availability on all nodes (excluding already occupied)
echo -e "${YELLOW}[4/9] Checking GPU availability (parallel)...${NC}"

# Create temp directory for GPU check results
GPU_CHECK_DIR=$(mktemp -d)
trap "rm -rf $GPU_CHECK_DIR" EXIT

# Launch GPU checks in parallel
NODE_INDEX=0
for NODE in $IP_LIST; do
    NODE_LABEL="node $NODE_INDEX"
    NODE_INDEX=$((NODE_INDEX + 1))
    # Skip if node is occupied by another deployment
    NODE_OCCUPIED=false
    for OCCUPIED in "${OCCUPIED_NODES[@]}"; do
        if [ "$NODE" == "$OCCUPIED" ]; then
            NODE_OCCUPIED=true
            break
        fi
    done

    if [ "$NODE_OCCUPIED" == "true" ]; then
        echo -e "  $NODE_LABEL - ${YELLOW}Occupied by another deployment (skipped)${NC}"
        continue
    fi

    echo "  Checking $NODE_LABEL..."
    # Launch check in background
    (
        RESULT=$(python3 manager/ssh_util.py check_gpu "$NODE" --gpus "$GPUS_PER_NODE" 2>/dev/null | grep -E '^\{.*\}$' | tail -1)
        if [ -z "$RESULT" ]; then
            RESULT='{"all_free": false}'
        fi
        echo "$RESULT" > "$GPU_CHECK_DIR/$NODE"
    ) &
    sleep 0.1
done

# Wait for all checks to complete
wait

# Collect results
AVAILABLE_NODES=()
NODE_INDEX=0
for NODE in $IP_LIST; do
    NODE_LABEL="node $NODE_INDEX"
    NODE_INDEX=$((NODE_INDEX + 1))
    if [ -f "$GPU_CHECK_DIR/$NODE" ]; then
        RESULT=$(cat "$GPU_CHECK_DIR/$NODE")
        ALL_FREE=$(echo "$RESULT" | python3 -c "import sys, json; data=json.load(sys.stdin); print(str(data.get('all_free', False)))" 2>/dev/null || echo "False")

        if [ "$ALL_FREE" == "True" ]; then
            echo -e "  $NODE_LABEL: ${GREEN}Available${NC}"
            AVAILABLE_NODES+=("$NODE")
        else
            echo -e "  $NODE_LABEL: ${YELLOW}Requested resources unavailable${NC}"
        fi
    fi
done

echo "Available nodes: ${#AVAILABLE_NODES[@]}"

# Check if master_ip is available
echo -e "${YELLOW}[5/9] Validating master node availability...${NC}"
MASTER_AVAILABLE=false
for NODE in "${AVAILABLE_NODES[@]}"; do
    if [ "$NODE" == "$MASTER_IP" ]; then
        MASTER_AVAILABLE=true
        break
    fi
done

if [ "$MASTER_AVAILABLE" == "false" ]; then
    echo -e "${RED}Error: Master node is not available${NC}"
    echo "  Possible reasons:"
    echo "    - GPUs are occupied on this node"
    echo "    - Node is already used by another deployment"
    echo "    - Node is unreachable"
    exit 1
fi

# Check if we have enough nodes (including master)
if [ ${#AVAILABLE_NODES[@]} -lt $CUR_NODE ]; then
    echo -e "${RED}Error: Not enough available nodes${NC}"
    echo "  Requested: $CUR_NODE"
    echo "  Available: ${#AVAILABLE_NODES[@]}"
    exit 1
fi

# Select nodes: master MUST be first (rank 0)
echo -e "${YELLOW}[6/9] Selecting nodes...${NC}"
SELECTED_NODES=()

# First: Add master node as rank 0
SELECTED_NODES+=("$MASTER_IP")
echo "  Node 0 selected as master"

# Then: Select remaining nodes from available pool
RANK=1
for NODE in "${AVAILABLE_NODES[@]}"; do
    if [ ${#SELECTED_NODES[@]} -ge $CUR_NODE ]; then
        break
    fi

    # Skip master (already added)
    if [ "$NODE" == "$MASTER_IP" ]; then
        continue
    fi

    SELECTED_NODES+=("$NODE")
    echo "  Node $RANK selected"
    RANK=$((RANK + 1))
done

if [ ${#SELECTED_NODES[@]} -ne $CUR_NODE ]; then
    echo -e "${RED}Error: Failed to select $CUR_NODE nodes${NC}"
    exit 1
fi

# Create log directories with proper user permissions
echo -e "${YELLOW}[7/9] Creating log directories...${NC}"
ACTUAL_USER=$(whoami)
mkdir -p "$WORKSPACE_PATH/log/master" 2>/dev/null || true
mkdir -p "$WORKSPACE_PATH/log/worker" 2>/dev/null || true
mkdir -p "$WORKSPACE_PATH/result" 2>/dev/null || true
mkdir -p "$WORKSPACE_PATH/result/traces" 2>/dev/null || true
echo "  Log directories created"

# Get NCCL environment variables
NCCL_ENV=$(echo "$CONFIG" | python3 -c 'import json,sys; config=json.load(sys.stdin); print("\n".join(f"{key}={value}" for key,value in config.get("nccl_env", {}).items()))')

# Launch containers on selected nodes
echo -e "${YELLOW}[8/9] Launching containers...${NC}"
RANK=0
for NODE in "${SELECTED_NODES[@]}"; do
    if [ -n "$PD_MODE" ]; then
        CONTAINER_NAME="subench_sglang_${PD_MODE}_rank${RANK}"
    else
        CONTAINER_NAME="subench_sglang_benchmark_rank${RANK}"
    fi
    echo "  Checking container on node $RANK..."

    # Check if container is already running (|| true to prevent set -e from exiting)
    RUNNING_CHECK=$(python3 manager/ssh_util.py exec_on_node "$NODE" \
        "docker ps | grep -w $CONTAINER_NAME | grep -w Up" 2>/dev/null || true)

    if [ -n "$RUNNING_CHECK" ]; then
        echo -e "    ${GREEN}Container already running${NC}"
    else
        echo "    Container not running, creating new one..."

        # Clean old container if exists (remote_utils will add sudo automatically)
        python3 manager/ssh_util.py exec_on_node "$NODE" \
            "docker rm -f $CONTAINER_NAME 2>/dev/null || true" >/dev/null 2>&1 || true

        # Build environment variables string
        ENV_ARGS=""
        while IFS= read -r ENV_LINE; do
            if [ -n "$ENV_LINE" ]; then
                printf -v ENV_VALUE '%q' "$ENV_LINE"
                ENV_ARGS="$ENV_ARGS -e $ENV_VALUE"
            fi
        done <<< "$NCCL_ENV"

        # Add PD-specific environment variables if in PD mode
        if [ -n "$PD_MODE" ]; then
            PD_ENV=$(echo "$CONFIG" | python3 -c 'import json,sys; config=json.load(sys.stdin); print("\n".join(f"{key}={value}" for key,value in config.get("disaggregation", {}).get("pd_env", {}).items()))')
            while IFS= read -r ENV_LINE; do
                if [ -n "$ENV_LINE" ]; then
                    printf -v ENV_VALUE '%q' "$ENV_LINE"
                    ENV_ARGS="$ENV_ARGS -e $ENV_VALUE"
                fi
            done <<< "$PD_ENV"
        fi

        # Launch container
        DOCKER_CMD="docker run -td \
--name $CONTAINER_NAME \
--net host \
--ipc host \
--privileged \
$SHM_ARGS \
$GPU_ARGS \
$ENV_ARGS \
-v $WORKSPACE_MOUNT \
-v $MODEL_MOUNT \
$IMAGE_ARG \
sleep infinity"

        # Launch container (remote_utils will add sudo automatically)
        if python3 manager/ssh_util.py exec_on_node "$NODE" \
            "$DOCKER_CMD" >/dev/null 2>&1; then
            echo -e "    ${GREEN}Container launched${NC}"
        else
            echo -e "    ${RED}Failed to launch container on node $RANK${NC}"
            exit 1
        fi
    fi

    RANK=$((RANK + 1))
done

# Clean all SGLang and Python processes (part of container setup)
RANK=0
for NODE in "${SELECTED_NODES[@]}"; do
    if [ -n "$PD_MODE" ]; then
        CONTAINER_NAME="subench_sglang_${PD_MODE}_rank${RANK}"
    else
        CONTAINER_NAME="subench_sglang_benchmark_rank${RANK}"
    fi
    echo "  Cleaning processes on node $RANK..."

    # Clean processes ONLY in container (not on host to avoid affecting other users)
    python3 manager/ssh_util.py exec_in_container "$NODE" "$CONTAINER_NAME" \
        "pkill -9 -f sglang 2>/dev/null || true; pkill -9 python 2>/dev/null || true" >/dev/null 2>&1 || true

    RANK=$((RANK + 1))
done
echo -e "  ${GREEN}Processes cleaned${NC}"

# Install dependencies in containers (part of container setup)
RANK=0
for NODE in "${SELECTED_NODES[@]}"; do
    if [ -n "$PD_MODE" ]; then
        CONTAINER_NAME="subench_sglang_${PD_MODE}_rank${RANK}"
    else
        CONTAINER_NAME="subench_sglang_benchmark_rank${RANK}"
    fi
    echo "  Installing dependencies on node $RANK..."

    # Install sentencepiece, netifaces and other dependencies
    if [ -n "$PD_MODE" ]; then
        # Install PD-specific dependencies in addition to standard ones
        python3 manager/ssh_util.py exec_in_container "$NODE" "$CONTAINER_NAME" \
            "pip install sentencepiece netifaces uv mooncake-transfer-engine -q" >/dev/null 2>&1 &
    else
        # Install standard dependencies only
        python3 manager/ssh_util.py exec_in_container "$NODE" "$CONTAINER_NAME" \
            "pip install sentencepiece netifaces -q" >/dev/null 2>&1 &
    fi

    RANK=$((RANK + 1))
done

# Wait for all installations to complete
echo "  Waiting for installations to complete..."
wait
if [ -n "$PD_MODE" ]; then
    echo -e "  ${GREEN}Dependencies installed (including PD: uv, mooncake-transfer-engine)${NC}"
else
    echo -e "  ${GREEN}Dependencies installed${NC}"
fi

# Save selected nodes to file
echo -e "${YELLOW}[9/9] Saving node list...${NC}"
mkdir -p "$WORKSPACE_PATH/tmp" 2>/dev/null || true
if [ -n "$PD_MODE" ]; then
    NODE_LIST_FILE="$WORKSPACE_PATH/tmp/nodelist_${PD_MODE}_${MASTER_IP}"
else
    NODE_LIST_FILE="$WORKSPACE_PATH/tmp/nodelist_${MASTER_IP}"
fi
rm -f "$NODE_LIST_FILE"
for NODE in "${SELECTED_NODES[@]}"; do
    echo "$NODE" >> "$NODE_LIST_FILE"
done
echo "  Deployment node record saved"

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}Container launch completed!${NC}"
echo -e "${GREEN}======================================${NC}"
echo "Selected nodes:"
RANK=0
for NODE in "${SELECTED_NODES[@]}"; do
    if [ -n "$PD_MODE" ]; then
        CONTAINER_NAME="subench_sglang_${PD_MODE}_rank${RANK}"
    else
        CONTAINER_NAME="subench_sglang_benchmark_rank${RANK}"
    fi
    echo "  Node $RANK ready"
    RANK=$((RANK + 1))
done
echo ""
echo "Next steps:"
echo "  Start the server with your selected model and launch command."
echo "  Run the benchmark client, then clean the deployment when finished."

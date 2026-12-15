#!/bin/bash
# Modified for the SUBench source distribution: neutral configuration and output.
# Launch a DeepEP test in Docker containers using configured node addresses.
# Usage: launch_deepep_ll_test_from_master.sh WORLD_SIZE [NUM_TOKENS] --num-processes N [TEST_OPTIONS]
# NODELIST_FILE, MASTER_ADDR, MASTER_PORT, TEST_SCRIPT, CONTAINER_PREFIX,
# and LOG_DIR are optional user configuration. Addresses are not printed.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
NODELIST_FILE="${NODELIST_FILE:-${PROJECT_ROOT}/tmp/nodelist}"
MASTER_PORT="${MASTER_PORT:-12345}"
TEST_SCRIPT="${TEST_SCRIPT:-${SCRIPT_DIR}/test_low_latency.py}"
CONTAINER_PREFIX="${CONTAINER_PREFIX:-subench_engine}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/log/deepep}"
if [ "${CONTAINER_RUNTIME:-docker}" != docker ]; then
    echo "Error: Only Docker is supported." >&2
    exit 1
fi
if [ $# -lt 1 ]; then
    echo "Usage: launch_deepep_ll_test_from_master.sh WORLD_SIZE [NUM_TOKENS] --num-processes N [TEST_OPTIONS]"
    exit 1
fi
WORLD_SIZE="$1"; shift
NUM_TOKENS=256
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then NUM_TOKENS="$1"; shift; fi
NUM_PROCESSES="${NUM_PROCESSES:-}"
TEST_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --num-processes)
            [ $# -ge 2 ] || { echo "Error: --num-processes requires a value." >&2; exit 1; }
            NUM_PROCESSES="$2"; shift 2 ;;
        *) TEST_ARGS+=("$1"); shift ;;
    esac
done
for count in "$WORLD_SIZE" "$NUM_TOKENS" "$NUM_PROCESSES"; do
    if ! [[ "$count" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: Set positive node, token and process counts." >&2
        exit 1
    fi
done
if [ ! -f "$NODELIST_FILE" ]; then
    echo "Error: Configured node list is unavailable." >&2
    exit 1
fi
NODE_IPS=()
while IFS= read -r node || [ -n "$node" ]; do
    [[ "$node" =~ ^[[:space:]]*$ ]] || NODE_IPS+=("$node")
done < "$NODELIST_FILE"
if [ "${#NODE_IPS[@]}" -lt "$WORLD_SIZE" ]; then
    echo "Error: Configured node list has too few logical nodes." >&2
    exit 1
fi
MASTER_ADDR="${MASTER_ADDR:-${NODE_IPS[0]}}"
PIDS=()
echo "Launching DeepEP on $WORLD_SIZE logical nodes with $NUM_PROCESSES processes per node."
for ((rank=0; rank<WORLD_SIZE; rank++)); do
    container_name="${CONTAINER_PREFIX}_rank${rank}"
    log_file="${LOG_DIR}/rank${rank}.log"
    printf -v test_command '%q ' python "$TEST_SCRIPT" --num-processes "$NUM_PROCESSES" --num-tokens "$NUM_TOKENS" ${TEST_ARGS[@]+"${TEST_ARGS[@]}"}
    printf -v environment 'export MASTER_ADDR=%q MASTER_PORT=%q WORLD_SIZE=%q RANK=%q; ' "$MASTER_ADDR" "$MASTER_PORT" "$WORLD_SIZE" "$rank"
    printf -v log_setup 'mkdir -p %q; ' "$LOG_DIR"
    printf -v redirection '> %q 2>&1' "$log_file"
    command="${log_setup}${environment}${test_command}${redirection}"
    python3 "${PROJECT_ROOT}/manager/ssh_util.py" exec_in_container "${NODE_IPS[$rank]}" "$container_name" "$command" >/dev/null 2>&1 &
    PIDS[$rank]=$!
    echo "Submitted logical node $rank (rank $rank)."
done
ALL_SUCCESS=true
for ((rank=0; rank<WORLD_SIZE; rank++)); do
    if wait "${PIDS[$rank]}"; then
        echo "Logical node $rank (rank $rank) completed."
    else
        echo "Error: Test failed on logical node $rank (rank $rank)." >&2
        ALL_SUCCESS=false
    fi
done
if ! "$ALL_SUCCESS"; then exit 1; fi
echo "All logical nodes completed. Logs use rank identifiers in the configured log directory."

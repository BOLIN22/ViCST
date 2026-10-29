#!/bin/bash
set -euo pipefail

declare -a PIDS=()
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
VICST_WORKDIR="${VICST_WORKDIR:-$REPO_DIR/vicst-workdir}"
mkdir -p -- "$VICST_WORKDIR"
VICST_WORKDIR="$(cd -- "$VICST_WORKDIR" && pwd -P)"
OWNED_CACHE_DIR=""

###############################################################################
# Configuration -- override via env before running
###############################################################################
MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
LOG_PATH="${LOG_PATH:-$VICST_WORKDIR/logs}"
ALLOWED_LOCAL_MEDIA_PATH="${ALLOWED_LOCAL_MEDIA_PATH:-$VICST_WORKDIR/data}"
mkdir -p "$LOG_PATH"

ENCODE_PORT="${ENCODE_PORT:-19534}"
PREFILL_DECODE_PORT="${PREFILL_DECODE_PORT:-19535}"
PROXY_PORT="${PROXY_PORT:-10001}"

GPU_E="${GPU_E:-0}"
GPU_PD="${GPU_PD:-1}"

EC_SHARED_STORAGE_PATH="${EC_SHARED_STORAGE_PATH:-}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-12000}"   # wait_for_server timeout

NUM_PROMPTS="${NUM_PROMPTS:-100}"    # retained for env compatibility

###############################################################################
# Helpers
###############################################################################
START_TIME=$(date +"%Y%m%d_%H%M%S")
ENC_LOG=$LOG_PATH/encoder_${START_TIME}.log
PD_LOG=$LOG_PATH/pd_${START_TIME}.log
PROXY_LOG=$LOG_PATH/proxy_${START_TIME}.log

wait_for_server() {
    local port=$1
    local health_url="http://127.0.0.1:${port}/health"
    local models_url="http://127.0.0.1:${port}/v1/models"
    timeout "$TIMEOUT_SECONDS" bash -c '
        while true; do
            status="$(curl -o /dev/null -sS -w "%{http_code}" "$1" || true)"
            if [[ "$status" =~ ^2[0-9][0-9]$ ]]; then
                exit 0
            fi
            if [[ "$status" == "404" ]]; then
                until curl -fsS "$2" >/dev/null; do
                    sleep 1
                done
                exit 0
            fi
            sleep 1
        done
    ' _ "$health_url" "$models_url"
}

cleanup() {
    local exit_code=${1:-$?}
    trap - EXIT INT TERM USR1

    echo "Stopping EPD child processes..."

    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            echo "Sending SIGTERM to child PID $pid"
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done

    local deadline=$((SECONDS + 20))
    while (( SECONDS < deadline )); do
        local any_alive=0
        for pid in "${PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                any_alive=1
                break
            fi
        done
        if (( any_alive == 0 )); then
            break
        fi
        sleep 1
    done

    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            echo "Sending SIGKILL to remaining child PID $pid"
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done

    for pid in "${PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done

    # Only a mktemp directory created by this launcher is eligible for removal.
    # An explicit caller-supplied empty cache is retained for artifact inspection.
    if [[ -n "$OWNED_CACHE_DIR" && ! -L "$OWNED_CACHE_DIR" ]]; then
        case "$OWNED_CACHE_DIR" in
            "$VICST_WORKDIR"/cache/launch.??????)
                rm -rf -- "$OWNED_CACHE_DIR"
                ;;
        esac
    fi
    echo "EPD child processes stopped."
    exit "$exit_code"
}

trap 'cleanup $?' EXIT
trap 'cleanup 130' INT
trap 'cleanup 143' TERM
trap 'cleanup 138' USR1

if [[ -z "$EC_SHARED_STORAGE_PATH" ]]; then
    mkdir -p -- "$VICST_WORKDIR/cache"
    EC_SHARED_STORAGE_PATH="$(mktemp -d "$VICST_WORKDIR/cache/launch.XXXXXX")"
    OWNED_CACHE_DIR="$EC_SHARED_STORAGE_PATH"
else
    # Never clear a user-selected path. Refuse symlinks and non-empty caches.
    if [[ -L "$EC_SHARED_STORAGE_PATH" ]]; then
        echo "Refusing symlink EC_SHARED_STORAGE_PATH: $EC_SHARED_STORAGE_PATH" >&2
        exit 1
    fi
    mkdir -p -- "$EC_SHARED_STORAGE_PATH"
    EC_SHARED_STORAGE_PATH="$(cd -- "$EC_SHARED_STORAGE_PATH" && pwd -P)"
    if [[ -n "$(find "$EC_SHARED_STORAGE_PATH" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "EC_SHARED_STORAGE_PATH must be empty: $EC_SHARED_STORAGE_PATH" >&2
        exit 1
    fi
fi
export EC_SHARED_STORAGE_PATH
echo "Using EC cache folder: $EC_SHARED_STORAGE_PATH"

###############################################################################
# Encoder worker
###############################################################################
VLLM_EPD_WORKER_ROLE=encoder \
CUDA_VISIBLE_DEVICES="$GPU_E" vllm serve "$MODEL" \
    --gpu-memory-utilization 0.01 \
    --port "$ENCODE_PORT" \
    --enforce-eager \
    --enable-request-id-headers \
    --no-enable-prefix-caching \
    --max-num-batched-tokens 114688 \
    --max-num-seqs 128 \
    --allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH" \
    --ec-transfer-config '{
        "ec_connector": "ECExampleConnector",
        "ec_role": "ec_producer",
        "ec_connector_extra_config": {
            "shared_storage_path": "'"$EC_SHARED_STORAGE_PATH"'"
        }
    }' \
    >"${ENC_LOG}" 2>&1 &

PIDS+=($!)

###############################################################################
# Prefill+Decode worker
###############################################################################
VLLM_EPD_WORKER_ROLE=pd \
CUDA_VISIBLE_DEVICES="$GPU_PD" vllm serve "$MODEL" \
    --gpu-memory-utilization 0.70 \
    --port "$PREFILL_DECODE_PORT" \
    --enforce-eager \
    --enable-request-id-headers \
    --max-num-seqs 128 \
    --allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH" \
    --ec-transfer-config '{
        "ec_connector": "ECExampleConnector",
        "ec_role": "ec_consumer",
        "ec_connector_extra_config": {
            "shared_storage_path": "'"$EC_SHARED_STORAGE_PATH"'"
        }
    }' \
    >"${PD_LOG}" 2>&1 &

PIDS+=($!)

echo "Waiting for encoder /health on port $ENCODE_PORT"
wait_for_server "$ENCODE_PORT"
echo "Waiting for PD /health on port $PREFILL_DECODE_PORT"
wait_for_server "$PREFILL_DECODE_PORT"

###############################################################################
# Proxy
###############################################################################
VLLM_EPD_WORKER_ROLE=proxy \
python "$SCRIPT_DIR/disagg_epd_proxy.py" \
    --host "0.0.0.0" \
    --port "$PROXY_PORT" \
    --encode-servers-urls "http://localhost:$ENCODE_PORT" \
    --prefill-servers-urls "disable" \
    --decode-servers-urls "http://localhost:$PREFILL_DECODE_PORT" \
    >"${PROXY_LOG}" 2>&1 &

PIDS+=($!)

echo "Waiting for proxy /health on port $PROXY_PORT"
wait_for_server "$PROXY_PORT"
echo "All services are up!"

###############################################################################
# Keep services alive; benchmark is intentionally skipped.
###############################################################################
echo "EPD services are up and benchmark is skipped."
echo "Proxy URL: http://127.0.0.1:${PROXY_PORT}"
echo "Encoder URL: http://127.0.0.1:${ENCODE_PORT}"
echo "PD URL: http://127.0.0.1:${PREFILL_DECODE_PORT}"
echo "Press Ctrl+C to stop all services."

wait

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
LAUNCH_SCRIPT="${E1_LAUNCH_SCRIPT:-$SCRIPT_DIR/disagg_1e1pd_no_bench.sh}"
BENCH_SCRIPT="$SCRIPT_DIR/bench_e1_encoder_runtime.py"
ANALYZE_SCRIPT="$SCRIPT_DIR/analyze_e1_encoder_runtime.py"
PYTHON_BIN="${PYTHON_BIN:-python}"
VICST_WORKDIR="${VICST_WORKDIR:-$REPO_DIR/vicst-workdir}"
mkdir -p -- "$VICST_WORKDIR"
VICST_WORKDIR="$(cd -- "$VICST_WORKDIR" && pwd -P)"

OUTPUT_ROOT="${E1_OUTPUT_ROOT:-$VICST_WORKDIR/data/e1_results}"
ALLOWED_LOCAL_MEDIA_PATH="${ALLOWED_LOCAL_MEDIA_PATH:-$VICST_WORKDIR/data}"
IMAGE_SOURCE="${E1_IMAGE_SOURCE:-$VICST_WORKDIR/data/mixed/images/warmup.jpg}"
VIDEO_360P="${E1_VIDEO_360P:-$VICST_WORKDIR/data/mixed/videos/resolution_sweep/test3_360p.mp4}"
VIDEO_540P="${E1_VIDEO_540P:-$VICST_WORKDIR/data/mixed/videos/resolution_sweep/test3_540p.mp4}"
SWEEP_ID="${E1_SWEEP_ID:-e1_$(date +%Y%m%d_%H%M%S)}"
SWEEP_DIR="$OUTPUT_ROOT/$SWEEP_ID"
ENCODE_PORT_VALUE="${ENCODE_PORT:-19534}"
PREFILL_DECODE_PORT_VALUE="${PREFILL_DECODE_PORT:-19535}"
PROXY_PORT_VALUE="${PROXY_PORT:-10001}"

IMAGE_SIZES=(224x224 336x336 448x448 560x560 672x672 784x784 896x896 1008x1008)
VIDEO_RESOLUTIONS=(360p 540p)
FIXED_T_VALUES=(1 2 4 8)

ACTIVE_LAUNCHER_PID=""
ACTIVE_LAUNCHER_PGID=""
ACTIVE_LAUNCHER_SUPERVISOR_PID=""
ACTIVE_LAUNCHER_SESSION_FILE=""

usage() {
    cat <<'EOF'
Usage:
  run_e1_encoder_runtime_sweep.sh image WIDTHxHEIGHT
  run_e1_encoder_runtime_sweep.sh video {360p|540p} {1|2|4|8}
  run_e1_encoder_runtime_sweep.sh all
  run_e1_encoder_runtime_sweep.sh analyze INPUT_ROOT OUTPUT_DIR

Environment overrides:
  E1_OUTPUT_ROOT, E1_SWEEP_ID, E1_IMAGE_SOURCE, E1_VIDEO_360P,
  E1_VIDEO_540P, GPU_E, GPU_PD, MODEL, ENCODE_PORT,
  PREFILL_DECODE_PORT, PROXY_PORT, PYTHON_BIN, ALLOWED_LOCAL_MEDIA_PATH.
EOF
}

process_group_exists() {
    local pgid=$1
    [[ "$pgid" =~ ^[1-9][0-9]*$ ]] && kill -0 -- "-$pgid" 2>/dev/null
}

process_is_running_non_zombie() {
    local pid=$1
    local state
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 1
    if [[ ! -r "/proc/$pid/status" ]]; then
        kill -0 "$pid" 2>/dev/null
        return
    fi
    state="$(awk '/^State:/ { print $2; exit }' "/proc/$pid/status")" || return 0
    [[ "$state" != "Z" && "$state" != "X" ]]
}

wait_for_process_group_exit() {
    local pgid=$1
    local timeout_seconds=$2
    local deadline=$((SECONDS + timeout_seconds))
    while (( SECONDS < deadline )); do
        if ! process_group_exists "$pgid"; then
            return 0
        fi
        sleep 0.2
    done
    ! process_group_exists "$pgid"
}

wait_for_process_exit_or_zombie() {
    local pid=$1
    local timeout_seconds=$2
    local deadline=$((SECONDS + timeout_seconds))
    while (( SECONDS < deadline )); do
        if ! process_is_running_non_zombie "$pid"; then
            return 0
        fi
        sleep 0.2
    done
    ! process_is_running_non_zombie "$pid"
}

cleanup_active_launcher() {
    local launcher_pid=$ACTIVE_LAUNCHER_PID
    local launcher_pgid=$ACTIVE_LAUNCHER_PGID
    local supervisor_pid=$ACTIVE_LAUNCHER_SUPERVISOR_PID
    local term_timeout=${E1_PROCESS_GROUP_TERM_TIMEOUT_SECONDS:-30}
    local kill_timeout=${E1_PROCESS_GROUP_KILL_TIMEOUT_SECONDS:-5}
    local reap_timeout=${E1_SUPERVISOR_REAP_TIMEOUT_SECONDS:-5}
    local cleanup_status=0

    # Clear global ownership first so nested/repeated INT, TERM, EXIT, or
    # stop_stack cleanup calls are idempotent.
    ACTIVE_LAUNCHER_PID=""
    ACTIVE_LAUNCHER_PGID=""
    ACTIVE_LAUNCHER_SUPERVISOR_PID=""
    ACTIVE_LAUNCHER_SESSION_FILE=""

    if [[ -n "$launcher_pgid" ]] && process_group_exists "$launcher_pgid"; then
        echo "Sending SIGTERM to owned E1 process group $launcher_pgid"
        kill -TERM -- "-$launcher_pgid" 2>/dev/null || true
        if ! wait_for_process_group_exit "$launcher_pgid" "$term_timeout"; then
            echo "E1 process group $launcher_pgid survived ${term_timeout}s; sending SIGKILL" >&2
            kill -KILL -- "-$launcher_pgid" 2>/dev/null || true
            if ! wait_for_process_group_exit "$launcher_pgid" "$kill_timeout"; then
                echo "E1 process group $launcher_pgid survived SIGKILL" >&2
                cleanup_status=1
            fi
        fi
    fi

    # setsid --fork --wait reaps the session leader. The E1 runner then reaps
    # that setsid supervisor. Only call wait after /proc says it has exited or
    # is a zombie, so this wait cannot block indefinitely.
    if [[ -n "$supervisor_pid" ]]; then
        if ! wait_for_process_exit_or_zombie "$supervisor_pid" "$reap_timeout"; then
            echo "setsid supervisor $supervisor_pid did not exit; sending SIGKILL" >&2
            kill -KILL "$supervisor_pid" 2>/dev/null || true
            if ! wait_for_process_exit_or_zombie "$supervisor_pid" "$kill_timeout"; then
                echo "setsid supervisor $supervisor_pid could not be reaped safely" >&2
                cleanup_status=1
            fi
        fi
        if ! process_is_running_non_zombie "$supervisor_pid"; then
            wait "$supervisor_pid" 2>/dev/null || true
        fi
    elif [[ -n "$launcher_pid" ]]; then
        echo "Missing setsid supervisor for launcher $launcher_pid" >&2
        cleanup_status=1
    fi

    return "$cleanup_status"
}

trap 'cleanup_active_launcher || true' EXIT
trap 'cleanup_active_launcher || true; exit 130' INT
trap 'cleanup_active_launcher || true; exit 143' TERM

probe_open_epd_ports() {
    "$PYTHON_BIN" - \
        "$ENCODE_PORT_VALUE" \
        "$PREFILL_DECODE_PORT_VALUE" \
        "$PROXY_PORT_VALUE" <<'PY'
import socket
import sys

names = ("ENCODE_PORT", "PREFILL_DECODE_PORT", "PROXY_PORT")
try:
    ports = [int(value) for value in sys.argv[1:]]
except ValueError as exc:
    raise SystemExit(f"invalid EPD port value: {exc}") from exc

if len(ports) != len(names) or any(port < 1 or port > 65535 for port in ports):
    raise SystemExit(f"EPD ports must be integers in [1, 65535], got {ports}")

for name, port in zip(names, ports):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            print(f"{name}={port}")
PY
}

require_epd_ports_unused() {
    local occupied
    if ! occupied="$(probe_open_epd_ports)"; then
        echo "Unable to verify EPD port availability; refusing to launch." >&2
        return 1
    fi
    if [[ -n "$occupied" ]]; then
        echo "Refusing to launch because these EPD ports are occupied:" >&2
        while IFS= read -r line; do
            echo "  $line" >&2
        done <<<"$occupied"
        return 1
    fi
}

wait_for_proxy() {
    local launcher_pid=$1
    local proxy_port=$PROXY_PORT_VALUE
    local deadline=$((SECONDS + ${E1_STARTUP_TIMEOUT_SECONDS:-1800}))
    while (( SECONDS < deadline )); do
        if ! kill -0 "$launcher_pid" 2>/dev/null; then
            echo "EPD launcher exited before proxy readiness" >&2
            return 1
        fi
        if curl -fsS "http://127.0.0.1:${proxy_port}/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "Timed out waiting for EPD proxy on port ${proxy_port}" >&2
    return 1
}

validate_output_location() {
    mkdir -p "$OUTPUT_ROOT"
    local output_real allowed_real
    output_real="$(realpath -m "$OUTPUT_ROOT")"
    allowed_real="$(realpath -m "$ALLOWED_LOCAL_MEDIA_PATH")"
    case "$output_real" in
        "$allowed_real"|"$allowed_real"/*) ;;
        *)
            echo "E1_OUTPUT_ROOT must be inside ALLOWED_LOCAL_MEDIA_PATH so the server can read prepared images." >&2
            echo "output=$output_real allowed=$allowed_real" >&2
            return 1
            ;;
    esac
}

record_provenance() {
    local config_dir=$1
    local modality=$2
    local label=$3
    local fixed_t=${4:-}
    {
        echo "experiment=E1_encoder_runtime_proxy_validation"
        echo "created_at=$(date --iso-8601=seconds)"
        echo "modality=$modality"
        echo "label=$label"
        echo "fixed_t=$fixed_t"
        echo "hostname=$(hostname)"
        echo "repo_dir=$REPO_DIR"
        echo "model=${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
        echo "gpu_e=${GPU_E:-0}"
        echo "gpu_pd=${GPU_PD:-1}"
        echo "encode_port=${ENCODE_PORT:-19534}"
        echo "prefill_decode_port=${PREFILL_DECODE_PORT:-19535}"
        echo "proxy_port=${PROXY_PORT:-10001}"
        echo "trace_flag=VLLM_EPD_TRACE_ENCODER_RUNTIME=1"
        echo "launch_script=$LAUNCH_SCRIPT"
        echo "image_source=$IMAGE_SOURCE"
        echo "video_360p=$VIDEO_360P"
        echo "video_540p=$VIDEO_540P"
    } >"$config_dir/provenance.env"
    git -C "$REPO_DIR" rev-parse HEAD >"$config_dir/git_commit.txt"
    git -C "$REPO_DIR" status --short >"$config_dir/git_status_short.txt"
}

start_stack() {
    local config_dir=$1
    local modality=$2
    local fixed_t=${3:-0}
    local log_dir="$config_dir/logs"
    local cache_dir="$config_dir/ec_cache"
    local session_file="$config_dir/launcher_session_leader.pid"
    local session_start_timeout=${E1_SESSION_START_TIMEOUT_SECONDS:-10}
    local session_start_deadline
    local session_leader
    require_epd_ports_unused
    if ! command -v setsid >/dev/null 2>&1; then
        echo "setsid is required to own and clean up the E1 process group" >&2
        return 1
    fi
    if [[ -e "$session_file" ]]; then
        echo "Refusing to reuse existing launcher session file: $session_file" >&2
        return 1
    fi
    mkdir -p "$log_dir"

    export VLLM_DEEP_TRACE=0
    export VLLM_PREFILL_READY_STATE_COMPARE=0
    export VLLM_EPD_TRACE_PHASE_MARKER=0
    export VLLM_EPD_TRACE_IMAGE_ADMISSION=0
    export VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS=0
    export VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET=0
    export VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS=0
    export VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T=1
    export VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T=0
    export VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD=0

    if [[ "$modality" == "video" ]]; then
        export VLLM_USE_PREFILL_READY_MMSTATE=1
        export VLLM_PREFILL_READY_MMSTATE_STRICT=1
        export VLLM_EPD_VIDEO_CHUNK_ENABLE=1
        export VLLM_EPD_VIDEO_CHUNK_MODE=post_processor_visual_encoder
        export VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY=fixed_t
        export VLLM_EPD_VIDEO_CHUNK_SIZE_T="$fixed_t"
        export VLLM_EPD_VIDEO_CHUNK_STRICT=1
        export VLLM_EPD_VIDEO_CHUNK_YIELD=1
        export VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY=none
    else
        export VLLM_USE_PREFILL_READY_MMSTATE=0
        export VLLM_PREFILL_READY_MMSTATE_STRICT=0
        export VLLM_EPD_VIDEO_CHUNK_ENABLE=0
        export VLLM_EPD_VIDEO_CHUNK_MODE=post_processor_visual_encoder
        export VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY=fixed_t
        export VLLM_EPD_VIDEO_CHUNK_SIZE_T=0
        export VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T=1
        export VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T=0
        export VLLM_EPD_VIDEO_CHUNK_STRICT=0
        export VLLM_EPD_VIDEO_CHUNK_YIELD=0
        export VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY=none
    fi
    export VLLM_EPD_TRACE_ENCODER_RUNTIME=1
    export ENCODE_PORT="$ENCODE_PORT_VALUE"
    export PREFILL_DECODE_PORT="$PREFILL_DECODE_PORT_VALUE"
    export PROXY_PORT="$PROXY_PORT_VALUE"
    export LOG_PATH="$log_dir"
    export EC_SHARED_STORAGE_PATH="$cache_dir"
    export ALLOWED_LOCAL_MEDIA_PATH

    # The setsid supervisor remains a direct child of this runner and reaps the
    # session leader. The leader and every normal vLLM multiprocessing
    # descendant inherit one owned process group, recorded before exec.
    setsid --fork --wait bash -c '
        printf "%s\n" "$$" >"$1"
        exec bash "$2"
    ' e1-launcher-session "$session_file" "$LAUNCH_SCRIPT" \
        >"$config_dir/launcher.log" 2>&1 &
    ACTIVE_LAUNCHER_SUPERVISOR_PID=$!
    ACTIVE_LAUNCHER_SESSION_FILE=$session_file

    session_start_deadline=$((SECONDS + session_start_timeout))
    while [[ ! -s "$session_file" ]] && (( SECONDS < session_start_deadline )); do
        if ! process_is_running_non_zombie "$ACTIVE_LAUNCHER_SUPERVISOR_PID"; then
            echo "setsid supervisor exited before recording the session leader" >&2
            return 1
        fi
        sleep 0.1
    done
    if [[ ! -s "$session_file" ]]; then
        echo "Timed out waiting for the E1 launcher session leader" >&2
        return 1
    fi
    read -r session_leader <"$session_file"
    if [[ ! "$session_leader" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid E1 launcher session leader: $session_leader" >&2
        return 1
    fi
    ACTIVE_LAUNCHER_PID=$session_leader
    ACTIVE_LAUNCHER_PGID=$session_leader
    {
        echo "launcher_setsid_supervisor_pid=$ACTIVE_LAUNCHER_SUPERVISOR_PID"
        echo "launcher_session_leader_pid=$ACTIVE_LAUNCHER_PID"
        echo "launcher_process_group_id=$ACTIVE_LAUNCHER_PGID"
    } >>"$config_dir/provenance.env"
    wait_for_proxy "$ACTIVE_LAUNCHER_PID"
}

stop_stack() {
    local cleanup_status=0
    local shutdown_timeout=${E1_SHUTDOWN_TIMEOUT_SECONDS:-60}
    local deadline=$((SECONDS + shutdown_timeout))
    local occupied
    cleanup_active_launcher || cleanup_status=$?
    while (( SECONDS < deadline )); do
        if ! occupied="$(probe_open_epd_ports)"; then
            echo "Unable to verify EPD port closure; shutdown is not safe." >&2
            return 1
        fi
        if [[ -z "$occupied" ]]; then
            return "$cleanup_status"
        fi
        sleep 1
    done
    if ! occupied="$(probe_open_epd_ports)"; then
        echo "Unable to verify EPD port closure; shutdown is not safe." >&2
        return 1
    fi
    if [[ -z "$occupied" ]]; then
        return "$cleanup_status"
    fi
    echo "EPD shutdown timed out; these ports remain occupied:" >&2
    while IFS= read -r line; do
        echo "  $line" >&2
    done <<<"$occupied"
    return 1
}

analyze_config_strictly() {
    local config_dir=$1
    "$PYTHON_BIN" "$ANALYZE_SCRIPT" \
        --input-root "$config_dir" \
        --output-dir "$config_dir/analysis" \
        --skip-plots
}

run_image_config() {
    local size=$1
    local config_dir="$SWEEP_DIR/image_${size}"
    if [[ -e "$config_dir" ]]; then
        echo "Refusing to overwrite existing configuration directory: $config_dir" >&2
        return 1
    fi
    mkdir -p "$config_dir"
    record_provenance "$config_dir" image "$size"
    start_stack "$config_dir" image 0
    local benchmark_status=0
    "$PYTHON_BIN" "$BENCH_SCRIPT" \
        --modality image \
        --output-dir "$config_dir" \
        --proxy-url "http://127.0.0.1:${PROXY_PORT:-10001}" \
        --image-source "$IMAGE_SOURCE" \
        --image-size "$size" || benchmark_status=$?
    stop_stack
    if (( benchmark_status != 0 )); then
        echo "Image benchmark failed for $size with status $benchmark_status" >&2
        return "$benchmark_status"
    fi
    analyze_config_strictly "$config_dir"
}

video_path_for_resolution() {
    case "$1" in
        360p) echo "$VIDEO_360P" ;;
        540p) echo "$VIDEO_540P" ;;
        *) echo "Unsupported video resolution label: $1" >&2; return 2 ;;
    esac
}

run_video_config() {
    local resolution=$1
    local fixed_t=$2
    case "$fixed_t" in 1|2|4|8) ;; *) echo "fixed T' must be one of 1, 2, 4, 8" >&2; return 2 ;; esac
    local video_path config_dir
    video_path="$(video_path_for_resolution "$resolution")"
    config_dir="$SWEEP_DIR/video_${resolution}_t${fixed_t}"
    if [[ -e "$config_dir" ]]; then
        echo "Refusing to overwrite existing configuration directory: $config_dir" >&2
        return 1
    fi
    mkdir -p "$config_dir"
    record_provenance "$config_dir" video "$resolution" "$fixed_t"
    start_stack "$config_dir" video "$fixed_t"
    local benchmark_status=0
    "$PYTHON_BIN" "$BENCH_SCRIPT" \
        --modality video \
        --output-dir "$config_dir" \
        --proxy-url "http://127.0.0.1:${PROXY_PORT:-10001}" \
        --video-path "$video_path" \
        --resolution-label "$resolution" \
        --fixed-t "$fixed_t" || benchmark_status=$?
    stop_stack
    if (( benchmark_status != 0 )); then
        echo "Video benchmark failed for ${resolution}, T'=${fixed_t} with status $benchmark_status" >&2
        return "$benchmark_status"
    fi
    analyze_config_strictly "$config_dir"
}

run_aggregate_analysis() {
    local input_root=$1
    local output_dir=$2
    "$PYTHON_BIN" "$ANALYZE_SCRIPT" --input-root "$input_root" --output-dir "$output_dir"
}

main() {
    local command=${1:-}
    case "$command" in
        image)
            [[ $# -eq 2 ]] || { usage >&2; return 2; }
            validate_output_location
            mkdir -p "$SWEEP_DIR"
            run_image_config "$2"
            run_aggregate_analysis "$SWEEP_DIR" "$SWEEP_DIR/analysis"
            ;;
        video)
            [[ $# -eq 3 ]] || { usage >&2; return 2; }
            validate_output_location
            mkdir -p "$SWEEP_DIR"
            run_video_config "$2" "$3"
            run_aggregate_analysis "$SWEEP_DIR" "$SWEEP_DIR/analysis"
            ;;
        all)
            [[ $# -eq 1 ]] || { usage >&2; return 2; }
            validate_output_location
            mkdir -p "$SWEEP_DIR"
            for size in "${IMAGE_SIZES[@]}"; do
                run_image_config "$size"
            done
            for resolution in "${VIDEO_RESOLUTIONS[@]}"; do
                for fixed_t in "${FIXED_T_VALUES[@]}"; do
                    run_video_config "$resolution" "$fixed_t"
                done
            done
            run_aggregate_analysis "$SWEEP_DIR" "$SWEEP_DIR/analysis"
            ;;
        analyze)
            [[ $# -eq 3 ]] || { usage >&2; return 2; }
            run_aggregate_analysis "$2" "$3"
            ;;
        *)
            usage >&2
            return 2
            ;;
    esac
    echo "E1 output: $SWEEP_DIR"
}

main "$@"

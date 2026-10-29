#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-trial orchestrator for the vLLM EPD multimodal benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib import error, request


RESERVED_BENCHMARK_ARGS = {
    "--marker-dir",
    "--output-json",
    "--request-id-prefix",
    "--proxy-url",
}

KNOWN_ENV_VARS = {
    "MODEL",
    "GPU_E",
    "GPU_PD",
    "ALLOWED_LOCAL_MEDIA_PATH",
    "EC_SHARED_STORAGE_PATH",
    "LOG_PATH",
    "VLLM_EPD_PHASE_MARKER_DIR",
    "ENCODE_PORT",
    "PREFILL_DECODE_PORT",
    "PROXY_PORT",
    "TIMEOUT_SECONDS",
}


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    cache_dir: Path
    logs_dir: Path
    marker_dir: Path
    results_dir: Path
    launcher_log: Path
    benchmark_stdout_log: Path
    benchmark_stderr_log: Path
    benchmark_json: Path
    metadata_json: Path


def split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" not in argv:
        return argv, []
    idx = argv.index("--")
    return argv[:idx], argv[idx + 1 :]


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", name.strip())
    cleaned = cleaned.strip(".-")
    return cleaned or "experiment"


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def experiment_dir(output_root: Path, experiment_name: str, stamp: str) -> Path:
    return output_root / sanitize_name(experiment_name) / stamp


def make_run_paths(exp_dir: Path, run_index: int) -> RunPaths:
    run_dir = exp_dir / f"run_{run_index:02d}"
    return RunPaths(
        run_dir=run_dir,
        cache_dir=run_dir / "cache",
        logs_dir=run_dir / "logs",
        marker_dir=run_dir / "phase_markers",
        results_dir=run_dir / "results",
        launcher_log=run_dir / "launcher.log",
        benchmark_stdout_log=run_dir / "benchmark.stdout.log",
        benchmark_stderr_log=run_dir / "benchmark.stderr.log",
        benchmark_json=run_dir / "results" / "benchmark.json",
        metadata_json=run_dir / "metadata.json",
    )


def ensure_run_dirs(paths: RunPaths) -> None:
    for path in (
        paths.cache_dir,
        paths.logs_dir,
        paths.marker_dir,
        paths.results_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


def validate_reserved_benchmark_args(args: list[str]) -> None:
    for arg in args:
        key = arg.split("=", 1)[0]
        if key in RESERVED_BENCHMARK_ARGS:
            raise ValueError(
                f"benchmark passthrough argument {key!r} is reserved for "
                "run_epd_trials.py"
            )


def relevant_environment(env: dict[str, str]) -> dict[str, str]:
    keys = {key for key in env if key.startswith("VLLM_")}
    keys.update(KNOWN_ENV_VARS)
    return {key: env[key] for key in sorted(keys) if key in env}


def build_benchmark_command(
    *,
    python_executable: str,
    benchmark_script: Path,
    passthrough_args: list[str],
    paths: RunPaths,
    request_id_prefix: str,
    proxy_port: int,
) -> list[str]:
    validate_reserved_benchmark_args(passthrough_args)
    return [
        python_executable,
        str(benchmark_script),
        *passthrough_args,
        "--marker-dir",
        str(paths.marker_dir),
        "--output-json",
        str(paths.benchmark_json),
        "--request-id-prefix",
        request_id_prefix,
        "--proxy-url",
        f"http://127.0.0.1:{proxy_port}",
    ]


def build_launch_command(launch_script: Path) -> list[str]:
    return ["bash", str(launch_script)]


def service_url(port: int, path: str) -> str:
    return f"http://127.0.0.1:{port}{path}"


def http_status(url: str, timeout_s: float = 2.0) -> int | None:
    try:
        with request.urlopen(url, timeout=timeout_s) as resp:
            return getattr(resp, "status", resp.getcode())
    except error.HTTPError as exc:
        return exc.code
    except Exception:
        return None


def service_ready(port: int) -> tuple[bool, str, int | None]:
    health = service_url(port, "/health")
    status = http_status(health)
    if status is not None and 200 <= status < 300:
        return True, "/health", status
    if status == 404:
        models = service_url(port, "/v1/models")
        model_status = http_status(models)
        return (
            model_status is not None and 200 <= model_status < 300,
            "/v1/models",
            model_status,
        )
    return False, "/health", status


def poll_readiness(
    *,
    process: subprocess.Popen,
    ports: dict[str, int],
    timeout_s: float,
) -> tuple[bool, dict[str, dict[str, Any]], str | None]:
    deadline = time.monotonic() + timeout_s
    details: dict[str, dict[str, Any]] = {}
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False, details, f"launcher exited before readiness: {process.returncode}"
        all_ready = True
        for name, port in ports.items():
            ready, endpoint, status = service_ready(port)
            details[name] = {
                "ready": ready,
                "endpoint": endpoint,
                "port": port,
                "status": status,
            }
            all_ready = all_ready and ready
        if all_ready:
            return True, details, None
        time.sleep(1.0)
    return False, details, "startup readiness timed out"


def port_accepting(port: int, timeout_s: float = 1.0) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout_s):
            return True
    except OSError:
        return False


def occupied_ports(ports: dict[str, int]) -> dict[str, int]:
    return {
        name: port
        for name, port in ports.items()
        if port_accepting(port, timeout_s=1.0)
    }


def validate_distinct_ports(ports: dict[str, int]) -> None:
    seen: dict[int, str] = {}
    duplicates: list[str] = []
    for name, port in ports.items():
        if port in seen:
            duplicates.append(f"{seen[port]}={port} and {name}={port}")
        seen[port] = name
    if duplicates:
        raise ValueError(
            "ENCODE_PORT, PREFILL_DECODE_PORT, and PROXY_PORT must be distinct: "
            + "; ".join(duplicates)
        )


def configured_ports(env: dict[str, str]) -> dict[str, int]:
    return {
        "encoder": int(env.get("ENCODE_PORT", "19534")),
        "pd": int(env.get("PREFILL_DECODE_PORT", "19535")),
        "proxy": int(env.get("PROXY_PORT", "10001")),
    }


def wait_ports_closed(ports: dict[str, int], timeout_s: float) -> tuple[bool, dict[str, bool]]:
    deadline = time.monotonic() + timeout_s
    status = {name: True for name in ports}
    while time.monotonic() < deadline:
        status = {name: port_accepting(port) for name, port in ports.items()}
        if not any(status.values()):
            return True, status
        time.sleep(0.5)
    status = {name: port_accepting(port) for name, port in ports.items()}
    return not any(status.values()), status


def process_group_exists(pgid: int) -> bool:
    if os.name != "posix":
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def safe_killpg(pgid: int, sig: signal.Signals) -> tuple[bool, str | None]:
    try:
        os.killpg(pgid, sig)
        return True, None
    except ProcessLookupError:
        return False, None
    except PermissionError as exc:
        return False, f"PermissionError: {exc}"


def poll_launcher(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    try:
        process.poll()
    except Exception:
        pass


def wait_process_group_gone(
    pgid: int, process: subprocess.Popen | None, timeout_s: float
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        poll_launcher(process)
        if not process_group_exists(pgid):
            return True
        time.sleep(0.25)
    poll_launcher(process)
    return not process_group_exists(pgid)


def stop_process_group(
    *,
    process: subprocess.Popen | None,
    pgid: int | None,
    ports: dict[str, int],
    shutdown_timeout_s: float,
) -> tuple[bool, dict[str, Any]]:
    info: dict[str, Any] = {
        "pgid": pgid,
        "process_group_existed_before_shutdown": False,
        "sent_sigterm": False,
        "sent_sigkill": False,
        "sigterm_error": None,
        "sigkill_error": None,
        "process_group_gone": True,
        "launcher_returncode": None,
        "ports_closed": False,
        "ports_accepting_after_shutdown": {},
    }
    try:
        if os.name == "posix" and pgid is not None:
            existed = process_group_exists(pgid)
            info["process_group_existed_before_shutdown"] = existed
            if existed:
                sent, err = safe_killpg(pgid, signal.SIGTERM)
                info["sent_sigterm"] = sent
                info["sigterm_error"] = err
                gone = wait_process_group_gone(pgid, process, shutdown_timeout_s)
                if not gone:
                    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
                    sent, err = safe_killpg(pgid, sigkill)
                    info["sent_sigkill"] = sent
                    info["sigkill_error"] = err
                    gone = wait_process_group_gone(pgid, process, shutdown_timeout_s)
                info["process_group_gone"] = gone
            else:
                info["process_group_gone"] = True
        elif process is not None and process.poll() is None:
            process.terminate()
            info["sent_sigterm"] = True
            try:
                process.wait(timeout=shutdown_timeout_s)
            except subprocess.TimeoutExpired:
                process.kill()
                info["sent_sigkill"] = True
                process.wait(timeout=shutdown_timeout_s)

        if process is not None:
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
            info["launcher_returncode"] = process.returncode
        poll_launcher(process)
        if os.name == "posix" and pgid is not None:
            info["process_group_gone"] = not process_group_exists(pgid)
    except Exception as exc:  # noqa: BLE001 - metadata must still be written
        info["shutdown_exception"] = f"{type(exc).__name__}: {exc}"
        poll_launcher(process)
        info["process_group_gone"] = (
            pgid is None or os.name != "posix" or not process_group_exists(pgid)
        )

    try:
        ports_closed, port_status = wait_ports_closed(ports, shutdown_timeout_s)
    except Exception as exc:  # noqa: BLE001
        ports_closed = False
        port_status = {}
        info["port_check_exception"] = f"{type(exc).__name__}: {exc}"
    info["ports_closed"] = ports_closed
    info["ports_accepting_after_shutdown"] = port_status
    complete = bool(info["process_group_gone"] and ports_closed)
    return complete, info


def run_git(repo_dir: Path, args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return completed.stdout.strip()
    except Exception:
        return None


def git_metadata(repo_dir: Path) -> dict[str, Any]:
    status = run_git(repo_dir, ["status", "--porcelain"])
    return {
        "commit": run_git(repo_dir, ["rev-parse", "HEAD"]),
        "dirty": None if status is None else bool(status),
    }


def request_is_successful(item: dict[str, Any], *, require_content_ttft: bool) -> bool:
    if item.get("status") != 200:
        return False
    if item.get("error"):
        return False
    if item.get("request_exception"):
        return False
    if item.get("stream_completed") is not True:
        return False
    if require_content_ttft and item.get("content_ttft_ms") is None:
        return False
    return True


def formal_requests_from_benchmark(
    run_id: str, data: dict[str, Any]
) -> list[dict[str, Any]]:
    formal = data.get("formal", {})
    formal_media_urls = data.get("formal_media_urls", {})
    video_url = (
        formal_media_urls.get("video") if isinstance(formal_media_urls, dict) else None
    )
    image_urls = (
        formal_media_urls.get("images") if isinstance(formal_media_urls, dict) else []
    )
    if not isinstance(image_urls, list):
        image_urls = []
    rows: list[dict[str, Any]] = []
    video = formal.get("video")
    if isinstance(video, dict):
        rows.append(request_row(run_id, "video", 0, video, video_url))
    for idx, image in enumerate(formal.get("images", [])):
        if isinstance(image, dict):
            media_url = image_urls[idx] if idx < len(image_urls) else None
            rows.append(request_row(run_id, "image", idx, image, media_url))
    return rows


def request_row(
    run_id: str,
    request_type: str,
    ordinal: int,
    item: dict[str, Any],
    media_url: str | None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "request_type": request_type,
        "request_ordinal": ordinal,
        "request_id": item.get("request_id"),
        "media_url": media_url,
        "status": item.get("status"),
        "error": item.get("error"),
        "stream_ttft_ms": item.get("stream_ttft_ms"),
        "content_ttft_ms": item.get("content_ttft_ms"),
        "total_latency_ms": item.get("total_latency_ms"),
        "content_chars": item.get("content_chars"),
    }


def validate_benchmark_success(data: dict[str, Any]) -> str | None:
    if data.get("success") is not True:
        return "benchmark top-level success is not true"
    formal = data.get("formal", {})
    if not isinstance(formal, dict):
        return "formal result object is missing"
    video = formal.get("video")
    if not isinstance(video, dict):
        return "formal video request failed or is missing"
    if not request_is_successful(video, require_content_ttft=True):
        return "formal video request failed success criteria"
    images = formal.get("images")
    if not isinstance(images, list) or not images:
        return "formal image requests are missing"
    for idx, image in enumerate(images):
        if not isinstance(image, dict):
            return f"formal image request {idx} failed or is missing"
        if not request_is_successful(image, require_content_ttft=True):
            return f"formal image request {idx} failed success criteria"
    return None


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def sample_std(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return statistics.stdev(values)


def run_level_metrics(
    run_id: str, success: bool, benchmark: dict[str, Any] | None, failure_reason: str | None
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "success": success,
        "video_stream_ttft_ms": None,
        "video_content_ttft_ms": None,
        "video_total_latency_ms": None,
        "image_count": 0,
        "image_mean_content_ttft_ms": None,
        "image_median_content_ttft_ms": None,
        "image_max_content_ttft_ms": None,
        "image_mean_total_latency_ms": None,
        "image_max_total_latency_ms": None,
        "failure_reason": failure_reason,
    }
    if not success or benchmark is None:
        return row
    formal = benchmark["formal"]
    video = formal["video"]
    images = formal["images"]
    image_content = [
        float(item["content_ttft_ms"])
        for item in images
        if item.get("content_ttft_ms") is not None
    ]
    image_total = [
        float(item["total_latency_ms"])
        for item in images
        if item.get("total_latency_ms") is not None
    ]
    row.update(
        {
            "video_stream_ttft_ms": video.get("stream_ttft_ms"),
            "video_content_ttft_ms": video.get("content_ttft_ms"),
            "video_total_latency_ms": video.get("total_latency_ms"),
            "image_count": len(images),
            "image_mean_content_ttft_ms": mean(image_content),
            "image_median_content_ttft_ms": median(image_content),
            "image_max_content_ttft_ms": max(image_content) if image_content else None,
            "image_mean_total_latency_ms": mean(image_total),
            "image_max_total_latency_ms": max(image_total) if image_total else None,
        }
    )
    return row


def summarize_run_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    metrics = [
        "video_stream_ttft_ms",
        "video_content_ttft_ms",
        "video_total_latency_ms",
        "image_mean_content_ttft_ms",
        "image_median_content_ttft_ms",
        "image_max_content_ttft_ms",
        "image_mean_total_latency_ms",
        "image_max_total_latency_ms",
    ]
    successful = [row for row in rows if row.get("success")]
    summary: dict[str, dict[str, Any]] = {}
    for metric in metrics:
        values = [
            float(row[metric])
            for row in successful
            if row.get(metric) is not None and row.get(metric) != ""
        ]
        summary[metric] = {
            "successful_count": len(values),
            "mean": mean(values),
            "sample_std": sample_std(values),
            "median": median(values),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def read_benchmark_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def warmup_and_formal_urls(data: dict[str, Any] | None) -> dict[str, Any]:
    if not data:
        return {}
    return {
        "warmup_urls": data.get("warmup_urls"),
        "formal_media_urls": data.get("formal_media_urls"),
    }


def run_one_trial(
    *,
    run_index: int,
    experiment_name: str,
    sanitized_experiment_name: str,
    repo_dir: Path,
    paths: RunPaths,
    launch_script: Path,
    benchmark_script: Path,
    python_executable: str,
    passthrough_args: list[str],
    startup_timeout_s: float,
    shutdown_timeout_s: float,
    base_env: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    ensure_run_dirs(paths)
    run_id = f"run_{run_index:02d}"
    env = base_env.copy()
    env.update(
        {
            "EC_SHARED_STORAGE_PATH": str(paths.cache_dir),
            "LOG_PATH": str(paths.logs_dir),
            "VLLM_EPD_PHASE_MARKER_DIR": str(paths.marker_dir),
        }
    )
    ports = configured_ports(env)
    launch_command = build_launch_command(launch_script)
    benchmark_command = build_benchmark_command(
        python_executable=python_executable,
        benchmark_script=benchmark_script,
        passthrough_args=passthrough_args,
        paths=paths,
        request_id_prefix=f"{sanitized_experiment_name}-run{run_index:02d}",
        proxy_port=ports["proxy"],
    )
    metadata: dict[str, Any] = {
        "experiment_name": experiment_name,
        "run_index": run_index,
        "run_id": run_id,
        "start_time": datetime.now().isoformat(timespec="seconds"),
        "end_time": None,
        "launch_command": launch_command,
        "benchmark_command": benchmark_command,
        "git": git_metadata(repo_dir),
        "python_version": sys.version,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "model": env.get("MODEL"),
        "gpu_e": env.get("GPU_E"),
        "gpu_pd": env.get("GPU_PD"),
        "ports": ports,
        "environment": relevant_environment(env),
        "paths": {
            "cache": str(paths.cache_dir),
            "logs": str(paths.logs_dir),
            "phase_markers": str(paths.marker_dir),
            "results": str(paths.results_dir),
        },
        "media": {},
        "launcher_pid": None,
        "process_group_id": None,
        "launcher_exit_status": None,
        "readiness": {},
        "benchmark_exit_status": None,
        "shutdown": {},
        "prelaunch_port_check": {},
        "safe_to_continue": True,
        "infrastructure_fatal": False,
        "success": False,
        "failure_reason": None,
    }
    process: subprocess.Popen | None = None
    pgid: int | None = None
    launcher_started = False
    benchmark_data: dict[str, Any] | None = None
    failure_reason: str | None = None

    try:
        occupied = occupied_ports(ports)
        metadata["prelaunch_port_check"] = {
            "ports": ports,
            "occupied": occupied,
            "all_free": not occupied,
        }
        if occupied:
            failure_reason = (
                "pre-launch port check failed; occupied ports: "
                + ", ".join(f"{name}={port}" for name, port in occupied.items())
            )
            metadata["safe_to_continue"] = False
            metadata["infrastructure_fatal"] = True
            raise RuntimeError(failure_reason)

        with paths.launcher_log.open("w", encoding="utf-8") as launcher_log:
            process = subprocess.Popen(
                launch_command,
                cwd=str(launch_script.parent),
                env=env,
                stdout=launcher_log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            launcher_started = True
            metadata["launcher_pid"] = process.pid
            if hasattr(os, "getpgid"):
                pgid = os.getpgid(process.pid)
                metadata["process_group_id"] = pgid
            ready, readiness, reason = poll_readiness(
                process=process,
                ports=ports,
                timeout_s=startup_timeout_s,
            )
            metadata["readiness"] = readiness
            if not ready:
                failure_reason = reason or "startup readiness failed"
            else:
                with paths.benchmark_stdout_log.open(
                    "w", encoding="utf-8"
                ) as stdout_log, paths.benchmark_stderr_log.open(
                    "w", encoding="utf-8"
                ) as stderr_log:
                    completed = subprocess.run(
                        benchmark_command,
                        cwd=str(benchmark_script.parent),
                        env=env,
                        stdout=stdout_log,
                        stderr=stderr_log,
                        text=True,
                    )
                metadata["benchmark_exit_status"] = completed.returncode
                if completed.returncode != 0:
                    failure_reason = f"benchmark exited with {completed.returncode}"
                if not paths.benchmark_json.exists():
                    failure_reason = failure_reason or "benchmark JSON missing"
                else:
                    try:
                        benchmark_data = read_benchmark_json(paths.benchmark_json)
                        metadata["media"] = warmup_and_formal_urls(benchmark_data)
                    except Exception as exc:  # noqa: BLE001
                        failure_reason = failure_reason or f"benchmark JSON invalid: {exc}"
                    if benchmark_data is not None:
                        validation_failure = validate_benchmark_success(benchmark_data)
                        if validation_failure:
                            failure_reason = failure_reason or validation_failure
    except Exception as exc:  # noqa: BLE001
        failure_reason = failure_reason or str(exc)
    finally:
        if launcher_started:
            shutdown_completed, shutdown_info = stop_process_group(
                process=process,
                pgid=pgid,
                ports=ports,
                shutdown_timeout_s=shutdown_timeout_s,
            )
        else:
            shutdown_completed = True
            shutdown_info = {
                "not_required": True,
                "reason": "launcher was not started",
                "ports_accepting_after_shutdown": {
                    name: port_accepting(port) for name, port in ports.items()
                },
            }
        metadata["shutdown"] = shutdown_info
        if process is not None:
            metadata["launcher_exit_status"] = process.returncode
        if not shutdown_completed:
            failure_reason = failure_reason or "EPD shutdown did not complete"
            metadata["safe_to_continue"] = False
            metadata["infrastructure_fatal"] = True
        metadata["success"] = failure_reason is None and shutdown_completed
        metadata["failure_reason"] = failure_reason
        metadata["end_time"] = datetime.now().isoformat(timespec="seconds")
        paths.metadata_json.write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
    return metadata, benchmark_data if metadata["success"] else None


def write_aggregate_outputs(
    *,
    exp_dir: Path,
    run_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
    summary: dict[str, dict[str, Any]],
) -> None:
    write_csv(
        exp_dir / "raw_requests.csv",
        request_rows,
        [
            "run_id",
            "request_type",
            "request_ordinal",
            "request_id",
            "media_url",
            "status",
            "error",
            "stream_ttft_ms",
            "content_ttft_ms",
            "total_latency_ms",
            "content_chars",
        ],
    )
    write_csv(
        exp_dir / "raw_runs.csv",
        run_rows,
        [
            "run_id",
            "success",
            "video_stream_ttft_ms",
            "video_content_ttft_ms",
            "video_total_latency_ms",
            "image_count",
            "image_mean_content_ttft_ms",
            "image_median_content_ttft_ms",
            "image_max_content_ttft_ms",
            "image_mean_total_latency_ms",
            "image_max_total_latency_ms",
            "failure_reason",
        ],
    )
    summary_rows = [
        {"metric": metric, **values} for metric, values in sorted(summary.items())
    ]
    write_csv(
        exp_dir / "summary.csv",
        summary_rows,
        ["metric", "successful_count", "mean", "sample_std", "median", "min", "max"],
    )
    (exp_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    orchestrator_argv, passthrough_args = split_argv(argv)
    parser = argparse.ArgumentParser()
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--launch-script",
        default=str(script_dir / "disagg_1e1pd_no_bench.sh"),
    )
    parser.add_argument(
        "--benchmark-script",
        default=str(script_dir / "bench_1vNi_phase_marker_stream.py"),
    )
    parser.add_argument("--startup-timeout-s", type=float, default=1800.0)
    parser.add_argument("--shutdown-timeout-s", type=float, default=60.0)
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(orchestrator_argv)
    validate_reserved_benchmark_args(passthrough_args)
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.startup_timeout_s <= 0:
        parser.error("--startup-timeout-s must be > 0")
    if args.shutdown_timeout_s <= 0:
        parser.error("--shutdown-timeout-s must be > 0")
    return args, passthrough_args


def validate_startup_inputs(args: argparse.Namespace, env: dict[str, str]) -> None:
    launch_script = Path(args.launch_script)
    benchmark_script = Path(args.benchmark_script)
    if not launch_script.exists():
        raise ValueError(f"launch script does not exist: {launch_script}")
    if not benchmark_script.exists():
        raise ValueError(f"benchmark script does not exist: {benchmark_script}")
    validate_distinct_ports(configured_ports(env))


def print_dry_run(
    *,
    args: argparse.Namespace,
    passthrough_args: list[str],
    exp_dir: Path,
    sanitized_experiment_name: str,
) -> None:
    base_env = os.environ.copy()
    launch_script = Path(args.launch_script).resolve()
    benchmark_script = Path(args.benchmark_script).resolve()
    proxy_port = int(base_env.get("PROXY_PORT", "10001"))
    print(f"Experiment directory: {exp_dir}")
    for run_index in range(1, args.runs + 1):
        paths = make_run_paths(exp_dir, run_index)
        overrides = {
            "EC_SHARED_STORAGE_PATH": str(paths.cache_dir),
            "LOG_PATH": str(paths.logs_dir),
            "VLLM_EPD_PHASE_MARKER_DIR": str(paths.marker_dir),
        }
        print(f"\n{paths.run_dir}")
        print(f"Environment overrides: {json.dumps(overrides, sort_keys=True)}")
        print(f"Launch command: {build_launch_command(launch_script)}")
        bench_cmd = build_benchmark_command(
            python_executable=args.python_executable,
            benchmark_script=benchmark_script,
            passthrough_args=passthrough_args,
            paths=paths,
            request_id_prefix=f"{sanitized_experiment_name}-run{run_index:02d}",
            proxy_port=proxy_port,
        )
        print(f"Benchmark command: {bench_cmd}")


def main(argv: list[str] | None = None) -> int:
    args, passthrough_args = parse_args(sys.argv[1:] if argv is None else argv)
    base_env = os.environ.copy()
    try:
        validate_startup_inputs(args, base_env)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    exp_dir = experiment_dir(
        Path(args.output_root).resolve(), args.experiment_name, timestamp()
    )
    sanitized_experiment_name = sanitize_name(args.experiment_name)
    if args.dry_run:
        print_dry_run(
            args=args,
            passthrough_args=passthrough_args,
            exp_dir=exp_dir,
            sanitized_experiment_name=sanitized_experiment_name,
        )
        return 0

    exp_dir.mkdir(parents=True, exist_ok=False)
    repo_dir = Path(__file__).resolve().parents[3]
    launch_script = Path(args.launch_script).resolve()
    benchmark_script = Path(args.benchmark_script).resolve()
    experiment_config = {
        "experiment_name": args.experiment_name,
        "experiment_semantics": "runtime-warm, workload-media-cold",
        "runs": args.runs,
        "output_root": str(Path(args.output_root).resolve()),
        "experiment_dir": str(exp_dir),
        "launch_script": str(launch_script),
        "benchmark_script": str(benchmark_script),
        "startup_timeout_s": args.startup_timeout_s,
        "shutdown_timeout_s": args.shutdown_timeout_s,
        "python_executable": args.python_executable,
        "fail_fast": args.fail_fast,
        "benchmark_passthrough_args": passthrough_args,
        "environment": relevant_environment(base_env),
        "git": git_metadata(repo_dir),
    }
    (exp_dir / "experiment_config.json").write_text(
        json.dumps(experiment_config, indent=2, sort_keys=True), encoding="utf-8"
    )

    run_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []

    for run_index in range(1, args.runs + 1):
        paths = make_run_paths(exp_dir, run_index)
        print(f"Starting run_{run_index:02d}...")
        metadata, benchmark = run_one_trial(
            run_index=run_index,
            experiment_name=args.experiment_name,
            sanitized_experiment_name=sanitized_experiment_name,
            repo_dir=repo_dir,
            paths=paths,
            launch_script=launch_script,
            benchmark_script=benchmark_script,
            python_executable=args.python_executable,
            passthrough_args=passthrough_args,
            startup_timeout_s=args.startup_timeout_s,
            shutdown_timeout_s=args.shutdown_timeout_s,
            base_env=base_env,
        )
        run_id = f"run_{run_index:02d}"
        run_rows.append(
            run_level_metrics(
                run_id,
                bool(metadata["success"]),
                benchmark,
                metadata.get("failure_reason"),
            )
        )
        if metadata["success"] and benchmark is not None:
            request_rows.extend(formal_requests_from_benchmark(run_id, benchmark))
            print(f"{run_id} succeeded")
        else:
            print(f"{run_id} failed: {metadata.get('failure_reason')}")
            if not metadata.get("safe_to_continue", True):
                print("Stopping: infrastructure isolation failure is not safe to continue")
                break
            if args.fail_fast:
                break

    summary = summarize_run_rows(run_rows)
    write_aggregate_outputs(
        exp_dir=exp_dir,
        run_rows=run_rows,
        request_rows=request_rows,
        summary=summary,
    )

    successful = sum(1 for row in run_rows if row["success"])
    print("\nFinal summary")
    print(f"Experiment directory: {exp_dir}")
    print(f"Successful trials: {successful}/{len(run_rows)}")
    for metric in (
        "video_content_ttft_ms",
        "video_total_latency_ms",
        "image_mean_content_ttft_ms",
        "image_mean_total_latency_ms",
    ):
        stats = summary[metric]
        print(
            f"{metric}: mean={stats['mean']} sample_std={stats['sample_std']} "
            f"median={stats['median']}"
        )
    return 0 if successful == len(run_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

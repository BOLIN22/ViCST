#!/usr/bin/env python3
"""Run the E2 A0/A1/A5 TTFT-decomposition experiment.

This wrapper intentionally delegates each individual cell to run_epd_trials.py.
That existing orchestrator owns port checks, process-group lifecycle, isolated
cache/log/result directories, and post-run cleanup verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from ablation_configs import DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_ROOT, ablation_configs


EXPECTED_DATA_ROOT_TEXT = DEFAULT_DATA_ROOT.as_posix()
EXPECTED_DATA_ROOT = Path(EXPECTED_DATA_ROOT_TEXT)
EXPECTED_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

CONFIG_ORDER = (
    ("A0", "A1", "A5"),
    ("A1", "A5", "A0"),
    ("A5", "A0", "A1"),
    ("A0", "A5", "A1"),
    ("A5", "A1", "A0"),
    ("A1", "A0", "A5"),
    ("A0", "A1", "A5"),
    ("A1", "A5", "A0"),
    ("A5", "A0", "A1"),
    ("A0", "A5", "A1"),
)
PILOT_ORDER = (CONFIG_ORDER[0],)

CONTROLLED_KEYS = (
    "VLLM_USE_PREFILL_READY_MMSTATE",
    "VLLM_PREFILL_READY_MMSTATE_STRICT",
    "VLLM_PREFILL_READY_STATE_COMPARE",
    "VLLM_DEEP_TRACE",
    "VLLM_EPD_TRACE_PHASE_MARKER",
    "VLLM_EPD_TRACE_IMAGE_ADMISSION",
    "VLLM_EPD_TRACE_ENCODER_RUNTIME",
    "VLLM_EPD_VIDEO_CHUNK_ENABLE",
    "VLLM_EPD_VIDEO_CHUNK_MODE",
    "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY",
    "VLLM_EPD_VIDEO_CHUNK_SIZE_T",
    "VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS",
    "VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T",
    "VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T",
    "VLLM_EPD_VIDEO_CHUNK_STRICT",
    "VLLM_EPD_VIDEO_CHUNK_YIELD",
    "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY",
    "VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD",
    "VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET",
    "VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS",
)

COMMON_TRACE_ENV = {
    "VLLM_PREFILL_READY_STATE_COMPARE": "0",
    "VLLM_DEEP_TRACE": "1",
    "VLLM_EPD_TRACE_PHASE_MARKER": "1",
    "VLLM_EPD_TRACE_IMAGE_ADMISSION": "1",
    # E1 measured CUDA runtime. Synchronizing the GPU is forbidden in E2.
    "VLLM_EPD_TRACE_ENCODER_RUNTIME": "0",
    "VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS": "0",
}

DISABLED_CHUNK_ENV = {
    "VLLM_EPD_VIDEO_CHUNK_ENABLE": "0",
    "VLLM_EPD_VIDEO_CHUNK_MODE": "post_processor_visual_encoder",
    "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY": "fixed_t",
    "VLLM_EPD_VIDEO_CHUNK_SIZE_T": "0",
    "VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS": "0",
    "VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T": "1",
    "VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T": "0",
    "VLLM_EPD_VIDEO_CHUNK_STRICT": "0",
    "VLLM_EPD_VIDEO_CHUNK_YIELD": "0",
    "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY": "none",
    "VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD": "0",
    "VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET": "0",
}

CONFIG_ENV = {
    "A0": {
        **COMMON_TRACE_ENV,
        "VLLM_USE_PREFILL_READY_MMSTATE": "0",
        "VLLM_PREFILL_READY_MMSTATE_STRICT": "0",
        **DISABLED_CHUNK_ENV,
    },
    "A1": {
        **COMMON_TRACE_ENV,
        "VLLM_USE_PREFILL_READY_MMSTATE": "1",
        "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
        **DISABLED_CHUNK_ENV,
    },
    "A5": {
        **COMMON_TRACE_ENV,
        "VLLM_USE_PREFILL_READY_MMSTATE": "1",
        "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
        "VLLM_EPD_VIDEO_CHUNK_ENABLE": "1",
        "VLLM_EPD_VIDEO_CHUNK_MODE": "post_processor_visual_encoder",
        "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY": "target_visual_tokens",
        "VLLM_EPD_VIDEO_CHUNK_SIZE_T": "0",
        "VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS": "2000",
        "VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T": "1",
        "VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T": "0",
        "VLLM_EPD_VIDEO_CHUNK_STRICT": "1",
        "VLLM_EPD_VIDEO_CHUNK_YIELD": "1",
        "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY": "image_token_budget",
        "VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD": "0",
        "VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET": "1000",
    },
}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def run_git(repo_dir: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return result.stdout.strip()
    except Exception:
        return None


def git_metadata(repo_dir: Path) -> dict[str, Any]:
    status = run_git(repo_dir, "status", "--porcelain")
    return {
        "commit": run_git(repo_dir, "rev-parse", "HEAD"),
        "branch": run_git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD"),
        "status_porcelain": status,
        "dirty": bool(status),
    }


def source_metadata(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "sha256": digest}


def write_json_atomic(path: Path, value: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def validate_recovered_configs() -> None:
    historical = ablation_configs()
    expected_subsets = {
        "A0": {
            "VLLM_USE_PREFILL_READY_MMSTATE": "0",
            "VLLM_PREFILL_READY_MMSTATE_STRICT": "0",
            "VLLM_EPD_VIDEO_CHUNK_ENABLE": "0",
            "VLLM_EPD_VIDEO_CHUNK_YIELD": "0",
        },
        "A1": {
            "VLLM_USE_PREFILL_READY_MMSTATE": "1",
            "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
            "VLLM_EPD_VIDEO_CHUNK_ENABLE": "0",
            "VLLM_EPD_VIDEO_CHUNK_YIELD": "0",
        },
        "A5": {
            "VLLM_USE_PREFILL_READY_MMSTATE": "1",
            "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
            "VLLM_EPD_VIDEO_CHUNK_ENABLE": "1",
            "VLLM_EPD_VIDEO_CHUNK_MODE": "post_processor_visual_encoder",
            "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY": "target_visual_tokens",
            "VLLM_EPD_VIDEO_CHUNK_SIZE_T": "0",
            "VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS": "2000",
            "VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T": "1",
            "VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T": "0",
            "VLLM_EPD_VIDEO_CHUNK_STRICT": "1",
            "VLLM_EPD_VIDEO_CHUNK_YIELD": "1",
            "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY": "image_token_budget",
            "VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET": "1000",
            "VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS": "0",
        },
    }
    for config_id, subset in expected_subsets.items():
        actual = historical[config_id].env
        mismatches = {
            key: {"expected": value, "actual": actual.get(key)}
            for key, value in subset.items()
            if actual.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                f"historical {config_id} settings changed: {json.dumps(mismatches)}"
            )
        missing = set(CONTROLLED_KEYS) - set(CONFIG_ENV[config_id])
        if missing:
            raise RuntimeError(f"{config_id} does not pin controls: {sorted(missing)}")


def build_command(
    *,
    python: str,
    trials_script: Path,
    launcher: Path,
    benchmark: Path,
    cell_root: Path,
    experiment_name: str,
    data_root: Path,
    model: str,
    startup_timeout_s: float,
    shutdown_timeout_s: float,
) -> list[str]:
    return [
        python,
        str(trials_script),
        "--runs",
        "1",
        "--experiment-name",
        experiment_name,
        "--output-root",
        str(cell_root),
        "--launch-script",
        str(launcher),
        "--benchmark-script",
        str(benchmark),
        "--startup-timeout-s",
        str(startup_timeout_s),
        "--shutdown-timeout-s",
        str(shutdown_timeout_s),
        "--fail-fast",
        "--",
        "--num-images",
        "4",
        "--image-start-index",
        "0",
        "--image-dir",
        str(data_root / "mixed" / "images"),
        "--image-pattern",
        "test_{idx}.jpg",
        "--trigger-event",
        "video_pre_encoder_ready",
        "--marker-timeout-s",
        "120",
        "--request-timeout-s",
        "900",
        "--post-warmup-settle-s",
        "1.0",
        "--post-marker-delay-ms",
        "0",
        "--image-send-interval-ms",
        "0",
        "--max-tokens",
        "32",
        "--warmup-image-url",
        str(data_root / "mixed" / "images" / "warmup.jpg"),
        "--warmup-video-url",
        str(data_root / "mixed" / "videos" / "test0.mp4"),
        "--video-url",
        str(data_root / "mixed" / "videos" / "resolution_sweep" / "test3_540p.mp4"),
        "--model",
        model,
    ]


def discover_completed_run(
    cell_root: Path, before: set[Path]
) -> tuple[Path, Path, Path]:
    after = {path.resolve() for path in cell_root.iterdir() if path.is_dir()}
    experiment_name_dirs = sorted(after - before)
    if len(experiment_name_dirs) != 1:
        raise RuntimeError(
            f"expected exactly one newly-created experiment-name directory under "
            f"{cell_root}, found {len(experiment_name_dirs)}: {experiment_name_dirs}"
        )
    experiment_name_dir = experiment_name_dirs[0]
    timestamp_dirs = sorted(
        path.resolve() for path in experiment_name_dir.iterdir() if path.is_dir()
    )
    if len(timestamp_dirs) != 1:
        raise RuntimeError(
            f"expected exactly one timestamp directory under {experiment_name_dir}, "
            f"found {len(timestamp_dirs)}: {timestamp_dirs}"
        )
    experiment_dir = timestamp_dirs[0]
    run_dir = experiment_dir / "run_01"
    if not run_dir.is_dir():
        raise RuntimeError(f"required run directory missing: {run_dir}")
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.is_file():
        raise RuntimeError(f"required run metadata missing: {metadata_path}")
    return experiment_dir, run_dir, metadata_path


def self_test_run_discovery() -> None:
    def expect_failure(root: Path, before: set[Path], needle: str) -> None:
        try:
            discover_completed_run(root, before)
        except RuntimeError as exc:
            if needle not in str(exc):
                raise AssertionError(f"expected {needle!r}, got {exc}") from exc
        else:
            raise AssertionError(f"expected discovery failure containing {needle!r}")

    with tempfile.TemporaryDirectory(prefix="e2_run_discovery_") as temp:
        base = Path(temp)

        valid = base / "valid"
        valid.mkdir()
        old_dir = valid / "preexisting"
        old_dir.mkdir()
        before = {old_dir.resolve()}
        expected_experiment = valid / "e2_b01_o1_A0" / "20260922_184917"
        expected_run = expected_experiment / "run_01"
        expected_run.mkdir(parents=True)
        expected_metadata = expected_run / "metadata.json"
        expected_metadata.write_text("{}", encoding="utf-8")
        actual = discover_completed_run(valid, before)
        expected = (
            expected_experiment.resolve(),
            expected_run.resolve(),
            expected_metadata.resolve(),
        )
        if actual != expected:
            raise AssertionError(f"unexpected discovery result: {actual} != {expected}")

        zero_experiment = base / "zero_experiment"
        zero_experiment.mkdir()
        expect_failure(zero_experiment, set(), "experiment-name directory")

        multiple_experiments = base / "multiple_experiments"
        multiple_experiments.mkdir()
        (multiple_experiments / "one").mkdir()
        (multiple_experiments / "two").mkdir()
        expect_failure(multiple_experiments, set(), "experiment-name directory")

        zero_timestamp = base / "zero_timestamp"
        (zero_timestamp / "experiment").mkdir(parents=True)
        expect_failure(zero_timestamp, set(), "timestamp directory")

        multiple_timestamps = base / "multiple_timestamps" / "experiment"
        (multiple_timestamps / "stamp_one").mkdir(parents=True)
        (multiple_timestamps / "stamp_two").mkdir()
        expect_failure(multiple_timestamps.parent, set(), "timestamp directory")

        missing_run = base / "missing_run" / "experiment" / "stamp"
        missing_run.mkdir(parents=True)
        expect_failure(missing_run.parents[1], set(), "run directory missing")

        missing_metadata = base / "missing_metadata" / "experiment" / "stamp" / "run_01"
        missing_metadata.mkdir(parents=True)
        expect_failure(
            missing_metadata.parents[2], set(), "run metadata missing"
        )
    print("E2 run-directory discovery self-test passed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT / "e2_ttft_decomposition"),
    )
    parser.add_argument("--data-root", default=str(EXPECTED_DATA_ROOT))
    parser.add_argument("--model", default=EXPECTED_MODEL)
    parser.add_argument("--gpu-e", default="0")
    parser.add_argument("--gpu-pd", default="1")
    parser.add_argument("--encode-port", default="19534")
    parser.add_argument("--pd-port", default="19535")
    parser.add_argument("--proxy-port", default="10001")
    parser.add_argument("--startup-timeout-s", type=float, default=1800.0)
    parser.add_argument("--shutdown-timeout-s", type=float, default=60.0)
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument(
        "--launcher", default=str(script_dir / "disagg_1e1pd_no_bench.sh")
    )
    parser.add_argument(
        "--benchmark", default=str(script_dir / "bench_1vNi_phase_marker_stream.py")
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="run one A0/A1/A5 trace-schema preflight block",
    )
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--self-test-layout", action="store_true")
    args = parser.parse_args(argv)
    if args.pilot and args.skip_analysis:
        parser.error("--pilot requires pilot validation; do not use --skip-analysis")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test_layout:
        self_test_run_discovery()
        return 0
    validate_recovered_configs()
    script_dir = Path(__file__).resolve().parent
    repo_dir = script_dir.parents[2]
    trials_script = script_dir / "run_epd_trials.py"
    analyzer = script_dir / "analyze_e2_ttft_decomposition.py"
    launcher = Path(args.launcher).resolve()
    benchmark = Path(args.benchmark).resolve()
    data_root = Path(args.data_root).resolve()
    for required in (trials_script, analyzer, launcher, benchmark):
        if not required.is_file():
            raise FileNotFoundError(required)

    execution_order = PILOT_ORDER if args.pilot else CONFIG_ORDER
    mode = "pilot" if args.pilot else "formal"
    if args.dry_run:
        print(f"mode: {mode}")
        for block_index, order in enumerate(execution_order, start=1):
            print(f"block {block_index:02d}: {' -> '.join(order)}")
        print(json.dumps(CONFIG_ENV, indent=2, sort_keys=True))
        return 0

    expected_launcher = (script_dir / "disagg_1e1pd_no_bench.sh").resolve()
    expected_benchmark = (script_dir / "bench_1vNi_phase_marker_stream.py").resolve()
    if launcher != expected_launcher:
        raise ValueError(f"E2 requires launcher {expected_launcher}; got {launcher}")
    if benchmark != expected_benchmark:
        raise ValueError(f"E2 requires benchmark {expected_benchmark}; got {benchmark}")
    if args.model != EXPECTED_MODEL:
        raise ValueError(f"E2 requires model {EXPECTED_MODEL}; got {args.model}")
    ports = [str(args.encode_port), str(args.pd_port), str(args.proxy_port)]
    if len(set(ports)) != len(ports):
        raise ValueError("encoder, PD, and proxy ports must be distinct")
    required_media = [
        data_root / "mixed" / "images" / "warmup.jpg",
        data_root / "mixed" / "videos" / "test0.mp4",
        data_root / "mixed" / "videos" / "resolution_sweep" / "test3_540p.mp4",
        *(data_root / "mixed" / "images" / f"test_{idx}.jpg" for idx in range(4)),
    ]
    missing_media = [str(path) for path in required_media if not path.is_file()]
    if missing_media:
        raise FileNotFoundError(f"required E2 media missing: {missing_media}")
    initial_git = git_metadata(repo_dir)
    if not initial_git.get("commit") or initial_git.get("status_porcelain") is None:
        raise RuntimeError("cannot capture required Git commit/status provenance")

    suite_name = "e2_ttft_decomposition_pilot" if args.pilot else "e2_ttft_decomposition"
    suite_dir = Path(args.output_root).resolve() / f"{suite_name}_{timestamp()}"
    suite_dir.mkdir(parents=True, exist_ok=False)
    cells_root = suite_dir / "cells"
    cells_root.mkdir()
    manifest_path = suite_dir / "e2_suite_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "E2 TTFT decomposition",
        "mode": mode,
        "created_at": now_iso(),
        "completed_at": None,
        "status": "running",
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "repo_dir": str(repo_dir),
        "git": initial_git,
        "sources": {
            "runner": source_metadata(Path(__file__).resolve()),
            "analyzer": source_metadata(analyzer),
            "trial_orchestrator": source_metadata(trials_script),
            "launcher": source_metadata(launcher),
            "benchmark": source_metadata(benchmark),
            "ablation_configs": source_metadata(script_dir / "ablation_configs.py"),
        },
        "statistical_unit": "validation-only" if args.pilot else "run/block",
        "required_blocks": len(execution_order),
        "required_configs": ["A0", "A1", "A5"],
        "balanced_order": [list(order) for order in execution_order],
        "config_env": CONFIG_ENV,
        "workload": {
            "data_root": data_root.as_posix(),
            "num_videos": 1,
            "num_images": 4,
            "video": str(
                data_root
                / "mixed"
                / "videos"
                / "resolution_sweep"
                / "test3_540p.mp4"
            ),
            "images": [
                str(data_root / "mixed" / "images" / f"test_{idx}.jpg")
                for idx in range(4)
            ],
            "trigger_event": "video_pre_encoder_ready",
            "post_marker_delay_ms": 0,
            "image_send_interval_ms": 0,
            "max_tokens": 32,
            "temperature": 0,
            "seed": 0,
        },
        "cells": [],
    }
    write_json_atomic(manifest_path, manifest)

    base_env = os.environ.copy()
    base_env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "MODEL": args.model,
            "GPU_E": str(args.gpu_e),
            "GPU_PD": str(args.gpu_pd),
            "ENCODE_PORT": str(args.encode_port),
            "PREFILL_DECODE_PORT": str(args.pd_port),
            "PROXY_PORT": str(args.proxy_port),
            "ALLOWED_LOCAL_MEDIA_PATH": str(data_root),
        }
    )

    try:
        for block_index, order in enumerate(execution_order, start=1):
            for within_order, config_id in enumerate(order, start=1):
                cell_name = f"block_{block_index:02d}_order_{within_order}_{config_id}"
                cell_root = cells_root / cell_name
                cell_root.mkdir()
                stdout_path = cell_root / "orchestrator.stdout.log"
                before = {path.resolve() for path in cell_root.iterdir() if path.is_dir()}
                command = build_command(
                    python=args.python_executable,
                    trials_script=trials_script,
                    launcher=launcher,
                    benchmark=benchmark,
                    cell_root=cell_root,
                    experiment_name=f"e2_b{block_index:02d}_o{within_order}_{config_id}",
                    data_root=data_root,
                    model=args.model,
                    startup_timeout_s=args.startup_timeout_s,
                    shutdown_timeout_s=args.shutdown_timeout_s,
                )
                env = base_env.copy()
                env.update(CONFIG_ENV[config_id])
                cell: dict[str, Any] = {
                    "block_index": block_index,
                    "config_id": config_id,
                    "within_block_order": within_order,
                    "start_time": now_iso(),
                    "end_time": None,
                    "status": "running",
                    "returncode": None,
                    "command": command,
                    "controlled_environment": {
                        key: env[key]
                        for key in sorted(set(CONTROLLED_KEYS) | {
                            "MODEL", "GPU_E", "GPU_PD", "ENCODE_PORT",
                            "PREFILL_DECODE_PORT", "PROXY_PORT",
                            "ALLOWED_LOCAL_MEDIA_PATH", "HF_HUB_OFFLINE",
                            "TRANSFORMERS_OFFLINE",
                        })
                    },
                    "git": git_metadata(repo_dir),
                    "stdout_log": str(stdout_path),
                    "experiment_dir": None,
                    "run_dir": None,
                }
                manifest["cells"].append(cell)
                write_json_atomic(manifest_path, manifest)
                print(f"Starting {cell_name}", flush=True)
                with stdout_path.open("w", encoding="utf-8") as output:
                    completed = subprocess.run(
                        command,
                        cwd=str(repo_dir),
                        env=env,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                cell["returncode"] = completed.returncode
                cell["end_time"] = now_iso()
                experiment_dir, run_dir, metadata_path = discover_completed_run(
                    cell_root, before
                )
                cell["experiment_dir"] = str(experiment_dir)
                cell["run_dir"] = str(run_dir)
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                shutdown = metadata.get("shutdown", {})
                clean = bool(
                    shutdown.get("process_group_gone")
                    and shutdown.get("ports_closed")
                )
                success = bool(metadata.get("success")) and clean
                cell["status"] = "complete" if success else "failed"
                cell["failure_reason"] = metadata.get("failure_reason")
                cell["cleanup_verified"] = clean
                cell["run_metadata_git"] = metadata.get("git")
                write_json_atomic(manifest_path, manifest)
                if completed.returncode != 0 or cell["status"] != "complete":
                    raise RuntimeError(
                        f"{cell_name} failed; inspect {stdout_path} and {metadata_path}"
                    )
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["completed_at"] = now_iso()
        manifest["failure_reason"] = f"{type(exc).__name__}: {exc}"
        write_json_atomic(manifest_path, manifest)
        print(manifest["failure_reason"], file=sys.stderr)
        return 1

    manifest["status"] = "complete"
    manifest["completed_at"] = now_iso()
    manifest["git_at_completion"] = git_metadata(repo_dir)
    write_json_atomic(manifest_path, manifest)
    if not args.skip_analysis:
        analyzer_command = [
            args.python_executable,
            str(analyzer),
            "--suite-dir",
            str(suite_dir),
        ]
        if args.pilot:
            analyzer_command.append("--pilot")
        completed = subprocess.run(
            analyzer_command,
            cwd=str(repo_dir),
            text=True,
        )
        if completed.returncode != 0:
            return completed.returncode
    print(f"E2 suite complete: {suite_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

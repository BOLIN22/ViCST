# SPDX-License-Identifier: Apache-2.0
"""Run the EPD multimodal cumulative ablation suite."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from ablation_configs import (
        CONTROLLED_ENV_VARS,
        DEFAULT_OUTPUT_ROOT,
        WorkloadDefaults,
        config_experiment_name,
        mode_env,
        path_text,
        select_configs,
    )
    from analyze_epd_ablation import analyze_suite, discover_runs
except ImportError:  # pragma: no cover
    from examples.online_serving.disaggregated_encoder.ablation_configs import (
        CONTROLLED_ENV_VARS,
        DEFAULT_OUTPUT_ROOT,
        WorkloadDefaults,
        config_experiment_name,
        mode_env,
        path_text,
        select_configs,
    )
    from examples.online_serving.disaggregated_encoder.analyze_epd_ablation import (
        analyze_suite,
        discover_runs,
    )


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def run_git(args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root()), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return completed.stdout.strip()
    except Exception:
        return None


def git_metadata() -> dict[str, Any]:
    status = run_git(["status", "--porcelain"])
    return {
        "commit": run_git(["rev-parse", "HEAD"]),
        "dirty": None if status is None else bool(status),
    }


def build_trial_command(
    *,
    python_executable: str,
    runner_script: Path,
    launch_script: Path,
    benchmark_script: Path,
    output_root: Path,
    experiment_name: str,
    runs: int,
    workload: WorkloadDefaults,
    fail_fast: bool,
) -> list[str]:
    command = [
        python_executable,
        str(runner_script),
        "--runs",
        str(runs),
        "--experiment-name",
        experiment_name,
        "--output-root",
        str(output_root),
        "--launch-script",
        str(launch_script),
        "--benchmark-script",
        str(benchmark_script),
        "--startup-timeout-s",
        str(workload.startup_timeout_s),
        "--shutdown-timeout-s",
        str(workload.shutdown_timeout_s),
    ]
    if fail_fast:
        command.append("--fail-fast")
    command.extend(["--", *workload.benchmark_args()])
    return command


def selected_order(configs: list[Any], order: str, seed: int | None) -> list[Any]:
    result = list(configs)
    if order == "randomized":
        rng = random.Random(seed)
        rng.shuffle(result)
    return result


def valid_runs_by_config(suite_dir: Path) -> dict[str, int]:
    records, _ = discover_runs(suite_dir)
    counts: dict[str, int] = {}
    for record in records:
        if record.valid:
            counts[record.config_id] = counts.get(record.config_id, 0) + 1
    return counts


def run_counts_by_config(suite_dir: Path) -> dict[str, dict[str, int]]:
    records, _ = discover_runs(suite_dir)
    counts: dict[str, dict[str, int]] = {}
    for record in records:
        item = counts.setdefault(record.config_id, {"discovered": 0, "valid": 0})
        item["discovered"] += 1
        if record.valid:
            item["valid"] += 1
    return counts


def build_config_environment(
    *,
    inherited_env: dict[str, str],
    common_env: dict[str, str],
    config_env: dict[str, str],
) -> dict[str, str]:
    env = {
        key: value
        for key, value in inherited_env.items()
        if key not in CONTROLLED_ENV_VARS
    }
    env.update(common_env)
    env.update(config_env)
    return env


def selected_ports_are_distinct(workload: WorkloadDefaults) -> bool:
    ports = [workload.encode_port, workload.prefill_decode_port, workload.proxy_port]
    return len(ports) == len(set(ports))


def required_media_paths(workload: WorkloadDefaults) -> list[Path]:
    image_paths = [
        workload.image_dir / workload.image_pattern.format(idx=idx)
        for idx in range(
            workload.image_start_index,
            workload.image_start_index + workload.num_images,
        )
    ]
    return [
        workload.data_root,
        workload.image_dir,
        *image_paths,
        workload.image_dir / "warmup.jpg",
        workload.video_dir / "test0.mp4",
        workload.video_dir / "resolution_sweep" / "test3_540p.mp4",
    ]


def validate_preflight(
    *,
    args: argparse.Namespace,
    workload: WorkloadDefaults,
    runner_script: Path,
    launch_script: Path,
    benchmark_script: Path,
) -> list[str]:
    errors: list[str] = []
    for label, path in (
        ("runner script", runner_script),
        ("launch script", launch_script),
        ("benchmark script", benchmark_script),
    ):
        if not path.exists():
            errors.append(f"{label} does not exist: {path}")
    if args.runs < 1:
        errors.append("--runs must be >= 1")
    if not selected_ports_are_distinct(workload):
        errors.append(
            "ENCODE_PORT, PREFILL_DECODE_PORT, and PROXY_PORT must be distinct"
        )
    for path in required_media_paths(workload):
        if not path.exists():
            errors.append(f"required path does not exist: {path_text(path)}")
    return errors


def next_attempt_id(suite_dir: Path, config_id: str) -> int:
    existing = sorted((suite_dir / "commands").glob(f"{config_id}_attempt_*.json"))
    return len(existing) + 1


def attempt_stem(config_id: str, attempt_id: int) -> str:
    return f"{config_id}_attempt_{attempt_id:02d}"


def suite_is_complete(
    *,
    analysis_result: dict[str, Any],
    selected_config_ids: list[str],
    requested_runs: int,
) -> tuple[bool, list[str]]:
    rows = {
        row["config_id"]: row
        for row in analysis_result.get("summary", [])
        if isinstance(row, dict)
    }
    failed: list[str] = []
    for config_id in selected_config_ids:
        row = rows.get(config_id)
        if row is None:
            failed.append(f"{config_id}: no summary row")
            continue
        if int(row.get("discovered_runs") or 0) == 0:
            failed.append(f"{config_id}: no discoverable runs")
            continue
        if int(row.get("valid_runs") or 0) < requested_runs:
            failed.append(
                f"{config_id}: valid_runs={row.get('valid_runs')} "
                f"< requested_runs={requested_runs}"
            )
    return not failed, failed


def write_manifest(
    path: Path,
    *,
    args: argparse.Namespace,
    suite_dir: Path,
    workload: WorkloadDefaults,
    configs: list[Any],
    execution_order: list[str],
    config_experiment_names: dict[str, str],
) -> None:
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "git": git_metadata(),
        "selected_config_ids": [config.config_id for config in configs],
        "configurations": {config.config_id: config.as_dict() for config in configs},
        "actual_execution_order": execution_order,
        "config_experiment_names": config_experiment_names,
        "command_line_args": vars(args),
        "experiment_prefix": args.experiment_prefix,
        "runs": args.runs,
        "mode": "correctness" if args.correctness_mode else "performance",
        "correctness_mode_unsuitable_for_latency_comparison": bool(args.correctness_mode),
        "model": workload.model,
        "gpu_mapping": {"encoder": workload.gpu_e, "pd": workload.gpu_pd},
        "ports": {
            "encoder": workload.encode_port,
            "pd": workload.prefill_decode_port,
            "proxy": workload.proxy_port,
        },
        "input_paths": {
            "data_root": path_text(workload.data_root),
            "image_dir": path_text(workload.image_dir),
            "warmup_image_url": workload.warmup_image_url,
            "warmup_video_url": workload.warmup_video_url,
            "video_url": workload.video_url,
        },
        "trigger_event": workload.trigger_event,
        "warmup": {
            "post_warmup_settle_s": workload.post_warmup_settle_s,
            "post_marker_delay_ms": workload.post_marker_delay_ms,
        },
        "repository_root": str(repo_root()),
        "suite_dir": str(suite_dir),
        "python_version": sys.version,
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def print_dry_run(plans: list[dict[str, Any]]) -> None:
    for plan in plans:
        print(f"\n{plan['config_id']}: {plan['config_name']}")
        print("Environment overrides:")
        print(json.dumps(plan["env_overrides"], indent=2, sort_keys=True))
        print("run_epd_trials.py command:")
        print(json.dumps(plan["command"], indent=2))
        print("Benchmark arguments:")
        print(json.dumps(plan["benchmark_args"], indent=2))
        print(f"Experiment output path: {plan['experiment_output_path']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--experiment-prefix", default="epd_ablation")
    parser.add_argument("--only")
    parser.add_argument("--skip")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--suite-dir")
    parser.add_argument("--correctness-mode", action="store_true")
    parser.add_argument("--fail-fast", action="store_true", default=True)
    parser.add_argument("--no-fail-fast", action="store_false", dest="fail_fast")
    parser.add_argument("--config-order", choices=["fixed", "randomized"], default="fixed")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--data-root", default=str(WorkloadDefaults().data_root))
    parser.add_argument("--model", default=WorkloadDefaults().model)
    parser.add_argument("--gpu-e", default=WorkloadDefaults().gpu_e)
    parser.add_argument("--gpu-pd", default=WorkloadDefaults().gpu_pd)
    parser.add_argument("--encode-port", default=WorkloadDefaults().encode_port)
    parser.add_argument("--prefill-decode-port", default=WorkloadDefaults().prefill_decode_port)
    parser.add_argument("--proxy-port", default=WorkloadDefaults().proxy_port)
    parser.add_argument("--runner-script", default=str(script_dir / "run_epd_trials.py"))
    parser.add_argument("--launch-script", default=str(script_dir / "disagg_1e1pd_no_bench.sh"))
    parser.add_argument("--benchmark-script", default=str(script_dir / "bench_1vNi_phase_marker_stream.py"))
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configs = select_configs(only=args.only, skip=args.skip)
    ordered = selected_order(configs, args.config_order, args.seed)
    workload = WorkloadDefaults(
        data_root=Path(args.data_root),
        model=args.model,
        gpu_e=args.gpu_e,
        gpu_pd=args.gpu_pd,
        encode_port=args.encode_port,
        prefill_decode_port=args.prefill_decode_port,
        proxy_port=args.proxy_port,
    )
    suite_dir = Path(args.suite_dir).resolve() if args.suite_dir else (
        Path(args.output_root).resolve()
        / f"{args.experiment_prefix}_{'correctness' if args.correctness_mode else 'performance'}_{timestamp()}"
    )
    config_experiment_names = {
        config.config_id: config_experiment_name(args.experiment_prefix, config)
        for config in configs
    }
    runner_script = Path(args.runner_script).resolve()
    launch_script = Path(args.launch_script).resolve()
    benchmark_script = Path(args.benchmark_script).resolve()

    if args.analyze_only:
        try:
            analysis_result = analyze_suite(
                suite_dir,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.bootstrap_seed,
                no_bootstrap=args.no_bootstrap,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"analysis failed: {exc}", file=sys.stderr)
            return 1
        requested_runs = max(
            [
                int(row.get("requested_runs") or args.runs)
                for row in analysis_result["summary"]
            ]
            or [args.runs]
        )
        complete, failures = suite_is_complete(
            analysis_result=analysis_result,
            selected_config_ids=[row["config_id"] for row in analysis_result["summary"]],
            requested_runs=requested_runs,
        )
        for failure in failures:
            print(f"incomplete: {failure}", file=sys.stderr)
        return 0 if complete else 1

    base_env = os.environ.copy()
    common_env = workload.service_env()
    common_env.update(mode_env(correctness_mode=args.correctness_mode))

    plans = []
    for config in ordered:
        env_overrides = {**common_env, **config.env}
        experiment_name = config_experiment_names[config.config_id]
        command = build_trial_command(
            python_executable=args.python_executable,
            runner_script=runner_script,
            launch_script=launch_script,
            benchmark_script=benchmark_script,
            output_root=suite_dir / "experiments",
            experiment_name=experiment_name,
            runs=args.runs,
            workload=workload,
            fail_fast=args.fail_fast,
        )
        plans.append({
            "config_id": config.config_id,
            "config_name": config.name,
            "env_overrides": env_overrides,
            "command": command,
            "benchmark_args": workload.benchmark_args(),
            "experiment_output_path": str(suite_dir / "experiments" / experiment_name),
        })

    if args.dry_run:
        print(f"Suite directory: {suite_dir}")
        preflight_errors = validate_preflight(
            args=args,
            workload=workload,
            runner_script=runner_script,
            launch_script=launch_script,
            benchmark_script=benchmark_script,
        )
        for error in preflight_errors:
            print(f"PREFLIGHT WARNING: {error}")
        print_dry_run(plans)
        return 0

    preflight_errors = validate_preflight(
        args=args,
        workload=workload,
        runner_script=runner_script,
        launch_script=launch_script,
        benchmark_script=benchmark_script,
    )
    if preflight_errors:
        for error in preflight_errors:
            print(f"PREFLIGHT ERROR: {error}", file=sys.stderr)
        return 2

    suite_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("commands", "logs", "experiments", "analysis"):
        (suite_dir / subdir).mkdir(exist_ok=True)

    write_manifest(
        suite_dir / "manifest.json",
        args=args,
        suite_dir=suite_dir,
        workload=workload,
        configs=configs,
        execution_order=[config.config_id for config in ordered],
        config_experiment_names=config_experiment_names,
    )

    suite_failed = False
    failed_configs: list[str] = []
    existing_counts = run_counts_by_config(suite_dir) if args.resume else {}
    for plan in plans:
        config_id = plan["config_id"]
        if args.resume:
            counts = existing_counts.get(config_id, {"discovered": 0, "valid": 0})
            if counts["valid"] >= args.runs:
                print(
                    f"{config_id}: skipping; {counts['valid']} valid runs "
                    "already present"
                )
                continue
            if counts["discovered"] > 0:
                suite_failed = True
                failed_configs.append(config_id)
                print(
                    f"{config_id}: partial configuration-level resume is not "
                    "supported safely; start a new suite or choose a fresh "
                    "--suite-dir",
                    file=sys.stderr,
                )
                if args.fail_fast:
                    break
                continue
        print(f"{config_id}: starting {plan['config_name']}")
        env = build_config_environment(
            inherited_env=base_env,
            common_env=common_env,
            config_env={
                key: value
                for key, value in plan["env_overrides"].items()
                if key not in common_env
            },
        )
        attempt_id = next_attempt_id(suite_dir, config_id)
        stem = attempt_stem(config_id, attempt_id)
        (suite_dir / "commands" / f"{stem}.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        with (suite_dir / "logs" / f"{stem}.stdout.log").open(
            "w", encoding="utf-8"
        ) as stdout_log, (suite_dir / "logs" / f"{stem}.stderr.log").open(
            "w", encoding="utf-8"
        ) as stderr_log:
            completed = subprocess.run(
                plan["command"],
                cwd=str(repo_root()),
                env=env,
                text=True,
                stdout=stdout_log,
                stderr=stderr_log,
            )
        if completed.returncode != 0:
            print(f"{config_id}: run_epd_trials.py exited with {completed.returncode}")
            suite_failed = True
            failed_configs.append(config_id)
            if args.fail_fast:
                break

    try:
        analysis_result = analyze_suite(
            suite_dir,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            no_bootstrap=args.no_bootstrap,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"analysis failed: {exc}", file=sys.stderr)
        return 1
    complete, completeness_failures = suite_is_complete(
        analysis_result=analysis_result,
        selected_config_ids=[config.config_id for config in configs],
        requested_runs=args.runs,
    )
    if not complete:
        suite_failed = True
        failed_configs.extend(completeness_failures)
    for failure in completeness_failures:
        print(f"incomplete: {failure}", file=sys.stderr)
    print(f"Suite directory: {suite_dir}")
    if suite_failed:
        print(
            "Suite incomplete or failed: " + ", ".join(dict.fromkeys(failed_configs)),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

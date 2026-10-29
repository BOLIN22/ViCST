#!/usr/bin/env python3
"""E3 pilot and formal A1/A5 cells with isolated EPD process lifetimes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ablation_configs import DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_ROOT
from bench_e3_sustained_mixed import make_schedule, validate_schedule
from run_epd_trials import (occupied_ports, poll_readiness,
                            service_ready, stop_process_group,
                            validate_distinct_ports)
from sample_gpu_metrics import gpu_mapping


SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
FORMAL_SEED_STRIDE = 1_000_000
RUNTIME_CRITICAL_SOURCES = (
    "vllm/entrypoints/chat_utils.py",
    "vllm/entrypoints/openai/chat_completion/protocol.py",
    "vllm/envs.py",
    "vllm/model_executor/models/qwen2_5_vl.py",
    "vllm/multimodal/inputs.py",
    "vllm/multimodal/media/connector.py",
    "vllm/multimodal/media/video.py",
    "vllm/renderers/base.py",
    "vllm/v1/core/sched/output.py",
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/deep_trace.py",
    "vllm/v1/engine/__init__.py",
    "vllm/v1/engine/async_llm.py",
    "vllm/v1/engine/input_processor.py",
    "vllm/v1/outputs.py",
    "vllm/v1/prefill_state.py",
    "vllm/v1/request.py",
    "vllm/v1/worker/ec_connector_model_runner_mixin.py",
    "vllm/v1/worker/gpu_model_runner.py",
    "vllm/distributed/ec_transfer/ec_connector/example_connector.py",
)
PINNED_RUNTIME_EXCEPTIONS = {
    "vllm/v1/worker/ec_connector_model_runner_mixin.py": {
        "repo_sha256": "6f2d6b35f3275ad052c9a9a29b5de00a3ae70dc3f45f7e1e9f5214150b18a275",
        "runtime_sha256": "2b018ed886b2b5381a71f87cfc5d2c799bcc0291bcf4493f302da13ddad768cb",
        "reason": "deployed runtime intentionally retains the previously validated "
                  "performance-path version; repo delta is observability-only",
    },
    "vllm/distributed/ec_transfer/ec_connector/example_connector.py": {
        "repo_sha256": "1e1352d2a9fa3bfa09c63b3fe0cfdec48368bbf5c4ace2655fc8fa9a9136514b",
        "runtime_sha256": "b428bf330c5d9c4809bb3276d6c27324e4ea96b7314d82c3c62c62a29cf1d215",
        "reason": "deployed runtime intentionally retains the previously validated "
                  "performance-path version; repo delta is observability-only",
    },
}
PERF = {
    "VLLM_DEEP_TRACE": "0", "VLLM_EPD_TRACE_PHASE_MARKER": "0",
    "VLLM_EPD_TRACE_IMAGE_ADMISSION": "0",
    "VLLM_EPD_TRACE_ENCODER_RUNTIME": "0",
    "VLLM_PREFILL_READY_STATE_COMPARE": "0",
    "VLLM_LOGGING_LEVEL": "WARNING", "VLLM_EPD_PROXY_TRACE": "0",
    # vLLM's backend HTTP keep-alive is 5 s; retire proxy idle sockets first.
    "VLLM_EPD_PROXY_KEEPALIVE_TIMEOUT_S": "2",
}
DISABLED = {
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
CONFIG = {
    "A1": {**PERF, "VLLM_USE_PREFILL_READY_MMSTATE": "1",
           "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
           "VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS": "0", **DISABLED},
    "A5": {**PERF, "VLLM_USE_PREFILL_READY_MMSTATE": "1",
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
           "VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS": "0"},
}
DIAGNOSTIC_ENV = {"VLLM_EPD_PROXY_TRACE": "1", "VLLM_LOGGING_LEVEL": "INFO"}


def effective_config(config: str, diagnostic: bool) -> dict[str, str]:
    return {**CONFIG[config], **(DIAGNOSTIC_ENV if diagnostic else {})}


def captured_vllm_environment(config: str, diagnostic: bool) -> dict[str, str]:
    return {**{key: value for key, value in os.environ.items()
               if key.startswith("VLLM_")}, **effective_config(config, diagnostic)}


def plan_config_order(configs: list[str], plan_index: int) -> list[str]:
    alternating = ["A1", "A5"] if plan_index % 2 == 0 else ["A5", "A1"]
    return [config for config in alternating if config in configs]


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def git(args: list[str]) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args],
                                   text=True).strip()


def provenance() -> dict[str, Any]:
    status = git(["status", "--porcelain"])
    return {"commit": git(["rev-parse", "HEAD"]),
            "branch": git(["rev-parse", "--abbrev-ref", "HEAD"]),
            "dirty": bool(status), "status_porcelain": status}


def source_hashes() -> dict[str, dict[str, str]]:
    paths = [
        "examples/online_serving/disaggregated_encoder/bench_e3_sustained_mixed.py",
        "examples/online_serving/disaggregated_encoder/sample_gpu_metrics.py",
        "examples/online_serving/disaggregated_encoder/run_e3_sustained_load.py",
        "examples/online_serving/disaggregated_encoder/analyze_e3_sustained_load.py",
        "examples/online_serving/disaggregated_encoder/disagg_epd_proxy.py",
        "examples/online_serving/disaggregated_encoder/disagg_1e1pd_no_bench.sh",
        "examples/online_serving/disaggregated_encoder/ablation_configs.py",
        "examples/online_serving/disaggregated_encoder/run_epd_trials.py",
        "examples/online_serving/disaggregated_encoder/bench_1vNi_random_arrival_stream.py",
        "examples/online_serving/disaggregated_encoder/bench_e1_encoder_runtime.py",
        *RUNTIME_CRITICAL_SOURCES,
    ]
    result = {}
    for name in paths:
        path = REPO / name
        if not path.is_file():
            raise FileNotFoundError(path)
        result[name] = {"path": str(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_site_packages() -> Path:
    candidates = list(dict.fromkeys(
        Path(sysconfig.get_path(kind)).resolve() for kind in ("platlib", "purelib")))
    installed = [path for path in candidates if (path / "vllm").is_dir()]
    if len(installed) != 1:
        raise RuntimeError(f"expected one vLLM site-packages directory; found {installed} "
                           f"among {candidates}")
    return installed[0]


def vllm_cli_binding() -> dict:
    """Check that the launcher will use this Python environment's vLLM CLI."""
    executable = shutil.which("vllm")
    scripts = Path(sysconfig.get_path("scripts")).resolve()
    if executable is None or Path(executable).parent.resolve() != scripts:
        raise RuntimeError(f"Formal vllm CLI is not in current Python scripts "
                           f"directory: cli={executable}, scripts={scripts}")
    with Path(executable).open("rb") as handle:
        shebang = handle.readline().decode("utf-8", "replace").strip()
    if shebang.startswith("#!"):
        interpreter = shebang[2:].split()[0]
        if Path(interpreter).is_absolute() and Path(interpreter).name != "env" and \
                Path(interpreter).resolve() != Path(sys.executable).resolve():
            raise RuntimeError(f"Formal vllm CLI Python differs from runner: "
                               f"cli={executable}, shebang={shebang}, "
                               f"runner={sys.executable}")
    return {"path": executable, "shebang": shebang,
            "python_scripts_directory": str(scripts)}


def runtime_source_sync(repo_sources: dict, site_packages: Path | None = None) -> dict:
    """Read-only exact-match or pinned-pair check; never alters site-packages."""
    site_packages = (site_packages or runtime_site_packages()).resolve()
    report = {}
    mismatches = []
    for name in RUNTIME_CRITICAL_SOURCES:
        repo = REPO / name
        runtime = site_packages / name
        repo_hash = repo_sources[name]["sha256"]
        runtime_hash = file_sha256(runtime) if runtime.is_file() else None
        exception = PINNED_RUNTIME_EXCEPTIONS.get(name)
        policy = ("pinned_observability_exception" if exception is not None
                  else "exact_match")
        accepted = (repo_hash == exception["repo_sha256"] and
                    runtime_hash == exception["runtime_sha256"]
                    if exception is not None else repo_hash == runtime_hash and
                    runtime_hash is not None)
        item = {"repo_path": str(repo), "runtime_path": str(runtime),
                "repo_sha256": repo_hash, "runtime_sha256": runtime_hash,
                "match": repo_hash == runtime_hash and runtime_hash is not None,
                "policy": policy}
        report[name] = item
        if not accepted:
            mismatches.append(item)
    if mismatches:
        raise RuntimeError("Formal runtime source mismatch: " +
                           json.dumps(mismatches, indent=2))
    return {"python_executable": sys.executable,
            "site_packages": str(site_packages), "files": report,
            "pinned_runtime_exceptions": [
                {"path": name, **item}
                for name, item in PINNED_RUNTIME_EXCEPTIONS.items()]}


def verify_formal_source_freeze(repo_sources: dict, runtime_sources: dict) -> None:
    current = source_hashes()
    changed = [{"source": name, "expected_sha256": item["sha256"],
                "current_sha256": current[name]["sha256"]}
               for name, item in repo_sources.items()
               if current[name]["sha256"] != item["sha256"]]
    if changed:
        raise RuntimeError("Formal suite source hash drift: " +
                           json.dumps(changed, indent=2))
    current_runtime = runtime_source_sync(current, Path(runtime_sources["site_packages"]))
    changed_runtime = [name for name in RUNTIME_CRITICAL_SOURCES
                       if current_runtime["files"][name] !=
                       runtime_sources["files"][name]]
    if changed_runtime:
        raise RuntimeError(f"Formal runtime source hash drift: {changed_runtime}")
    if (current_runtime["pinned_runtime_exceptions"] !=
            runtime_sources.get("pinned_runtime_exceptions")):
        raise RuntimeError("Formal pinned runtime exception declaration drift")


def formal_media_provenance(args: argparse.Namespace) -> dict:
    def describe(path: Path) -> dict:
        return {"path": str(path), "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path)}

    model = Path(args.model).expanduser().resolve()
    if not model.exists():
        raise FileNotFoundError(f"Formal model must be an existing local path: {model}")
    config = model / "config.json"
    return {"video": describe(args.video),
            "images": [describe(path) for path in args.images],
            "model": {"argument": args.model, "resolved_path": str(model),
                      "config_json_sha256": file_sha256(config) if config.is_file() else None}}


def formal_seed(base_seed: int, repetition_index: int, load_index: int) -> int:
    if not 0 <= load_index < FORMAL_SEED_STRIDE:
        raise ValueError("Formal load index exceeds seed stride")
    return base_seed + repetition_index * FORMAL_SEED_STRIDE + load_index


def formal_config_order(repetition_index: int, load_index: int) -> list[str]:
    return (["A1", "A5"] if (repetition_index + load_index) % 2 == 0
            else ["A5", "A1"])


def schedule_digest(rows: list[dict]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def formal_plans(args: argparse.Namespace) -> list[dict]:
    if len(args.rates) >= FORMAL_SEED_STRIDE:
        raise ValueError("too many Formal load points for seed stride")
    plans = []
    for repetition_index in range(args.repetitions):
        for load_index, rate in enumerate(args.rates):
            seed = formal_seed(args.seed, repetition_index, load_index)
            rows = make_schedule(rate, args.lead_s, args.measure_s,
                                 args.trailing_s, seed,
                                 list(map(str, args.images)), str(args.video),
                                 args.images_per_group, args.videos_per_group)
            validate_schedule(rows, args.images_per_group, args.videos_per_group)
            measurement = [row for row in rows if row["cohort"] == "measurement"]
            if {row["modality"] for row in measurement} != {"image", "video"}:
                raise ValueError(f"Formal load {rate:g}, repetition "
                                 f"{repetition_index + 1} lacks a measurement modality")
            plans.append({
                "block_index": repetition_index + 1,
                "load_index": load_index + 1,
                "rate": rate, "seed": seed,
                "order": formal_config_order(repetition_index, load_index),
                "load_path": (f"block_{repetition_index + 1:02d}/"
                              f"load_{load_index + 1:02d}_{rate:g}rps"),
                "schedule_sha256": schedule_digest(rows),
                "expected_requests": len(rows),
                "expected_measurement_requests": len(measurement),
                "expected_measurement_images": sum(
                    row["modality"] == "image" for row in measurement),
                "expected_measurement_videos": sum(
                    row["modality"] == "video" for row in measurement),
                "scheduled_offsets_s": [row["scheduled_offset_s"] for row in rows],
            })
    return plans

def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def ec_footprint(ec: Path) -> dict[str, Any]:
    count, total, biggest, extensions = 0, 0, 0, {}
    for path in ec.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"EC directory contains symlink: {path}")
        if path.is_file():
            size = path.stat().st_size
            count += 1
            total += size
            biggest = max(biggest, size)
            suffix = path.suffix or "<none>"
            extensions[suffix] = extensions.get(suffix, 0) + 1
    return {"file_count": count, "total_bytes": total,
            "max_single_file_bytes": biggest, "extension_counts": extensions}


def cleanup_owned_ec(ec: Path, cell: Path) -> None:
    cell = cell.resolve(strict=True)
    if ec.name != "ec_payload" or ec.is_symlink() or not ec.is_dir():
        raise ValueError("EC cleanup target is not an owned directory")
    if ec.parent.resolve(strict=True) != cell or ec.resolve(strict=True) != cell / "ec_payload":
        raise ValueError("EC cleanup target escapes cell directory")
    for child in ec.rglob("*"):
        if child.is_symlink():
            raise ValueError("EC cleanup refused: symlink inside payload")
    shutil.rmtree(ec)


def finalize_ec_artifacts(ec: Path, cell: Path, shutdown: dict,
                          keep_artifacts: bool) -> dict[str, Any]:
    result = {"ec_footprint": None, "ec_cleanup": False,
              "ec_cleanup_skipped": False, "ec_cleanup_skip_reason": None}
    if not ec.exists():
        return result
    result["ec_footprint"] = ec_footprint(ec)
    if keep_artifacts:
        result["ec_cleanup_skipped"] = True
        result["ec_cleanup_skip_reason"] = "keep_ec_artifacts requested"
    elif shutdown.get("process_group_gone") and shutdown.get("ports_closed"):
        cleanup_owned_ec(ec, cell)
        result["ec_cleanup"] = True
    return result


def cell_succeeded(metadata: dict, keep_artifacts: bool) -> bool:
    ec_ok = metadata["ec_cleanup"] or (
        keep_artifacts and metadata["ec_cleanup_skipped"]
        and metadata["ec_footprint"] is not None)
    return bool(metadata["failure"] is None and metadata["benchmark_returncode"] == 0
                and metadata["shutdown"].get("process_group_gone")
                and metadata["shutdown"].get("ports_closed") and ec_ok
                and metadata.get("sampler_returncode") in (0, -15))


def self_test_cleanup() -> None:
    with tempfile.TemporaryDirectory(prefix="e3_cleanup_test_") as root:
        cell = Path(root) / "cell"
        cell.mkdir()
        ec = cell / "ec_payload"
        ec.mkdir()
        (ec / "payload.safetensors").write_bytes(b"test")
        outside = cell / "keep.txt"
        outside.write_text("keep", encoding="utf-8")
        assert ec_footprint(ec)["total_bytes"] == 4
        try:
            cleanup_owned_ec(cell, cell)
        except ValueError:
            pass
        else:
            raise AssertionError("broad cleanup target accepted")
        cleanup_owned_ec(ec, cell)
        assert not ec.exists() and outside.exists()
        ec.mkdir()
        (ec / "payload.safetensors").write_bytes(b"test")
        shutdown = {"process_group_gone": True, "ports_closed": True}
        preserved = finalize_ec_artifacts(ec, cell, shutdown, True)
        assert ec.exists() and preserved["ec_footprint"]["total_bytes"] == 4
        assert preserved["ec_cleanup_skipped"] and not preserved["ec_cleanup"]
        metadata = {**preserved, "failure": None, "benchmark_returncode": 0,
                    "shutdown": shutdown, "sampler_returncode": 0}
        assert cell_succeeded(metadata, True)
        assert not cell_succeeded(metadata, False)
        cleaned = finalize_ec_artifacts(ec, cell, shutdown, False)
        assert cleaned["ec_cleanup"] and not ec.exists()


def self_test_diagnostic_options() -> None:
    assert effective_config("A1", False) == CONFIG["A1"]
    assert effective_config("A5", False) == CONFIG["A5"]
    for config in ("A1", "A5"):
        diagnostic = effective_config(config, True)
        assert diagnostic["VLLM_EPD_PROXY_TRACE"] == "1"
        assert diagnostic["VLLM_LOGGING_LEVEL"] == "INFO"
        assert all(diagnostic[key] == "0" for key in (
            "VLLM_DEEP_TRACE", "VLLM_EPD_TRACE_PHASE_MARKER",
            "VLLM_EPD_TRACE_IMAGE_ADMISSION",
            "VLLM_EPD_TRACE_ENCODER_RUNTIME"))
        assert all(diagnostic[key] == value for key, value in CONFIG[config].items()
                   if key not in DIAGNOSTIC_ENV)
    assert plan_config_order(["A1", "A5"], 0) == ["A1", "A5"]
    assert plan_config_order(["A1", "A5"], 1) == ["A5", "A1"]
    assert plan_config_order(["A5"], 0) == ["A5"]
    assert plan_config_order(["A5"], 1) == ["A5"]
    marker = "VLLM_E3_DIAGNOSTIC_SELF_TEST_MARKER"
    previous = os.environ.get(marker)
    try:
        os.environ[marker] = "captured"
        captured = captured_vllm_environment("A5", True)
        assert captured[marker] == "captured"
        assert captured["VLLM_EPD_PROXY_TRACE"] == "1"
    finally:
        if previous is None:
            del os.environ[marker]
        else:
            os.environ[marker] = previous


def self_test_formal_plan() -> None:
    from unittest.mock import patch

    args = argparse.Namespace(rates=[1.0, 2.0, 4.0], repetitions=5,
                              seed=20260923, lead_s=15, measure_s=120,
                              trailing_s=15, images=[Path("/tmp/a.jpg")],
                              video=Path("/tmp/v.mp4"), images_per_group=4,
                              videos_per_group=1)
    plans = formal_plans(args)
    assert len(plans) == 15 and 2 * len(plans) == 30
    assert len({plan["seed"] for plan in plans}) == 15
    assert all(plan["seed"] == formal_seed(args.seed,
               plan["block_index"] - 1, plan["load_index"] - 1)
               for plan in plans)
    for load_index in range(3):
        orders = [plan["order"][0] for plan in plans
                  if plan["load_index"] == load_index + 1]
        assert abs(orders.count("A1") - orders.count("A5")) == 1
    args.repetitions = 4
    even_plans = formal_plans(args)
    for load_index in range(3):
        orders = [plan["order"][0] for plan in even_plans
                  if plan["load_index"] == load_index + 1]
        assert orders.count("A1") == orders.count("A5") == 2
    args.repetitions = 5
    assert plans[0]["order"] == ["A1", "A5"]
    assert plans[1]["order"] == ["A5", "A1"]
    assert plan_config_order(["A1", "A5"], 0) == ["A1", "A5"]
    assert plan_config_order(["A1", "A5"], 1) == ["A5", "A1"]
    with tempfile.TemporaryDirectory() as root:
        site = Path(root)
        sources = source_hashes()
        assert len(RUNTIME_CRITICAL_SOURCES) == 20
        assert set(RUNTIME_CRITICAL_SOURCES) <= set(sources)
        assert len(PINNED_RUNTIME_EXCEPTIONS) == 2
        assert set(PINNED_RUNTIME_EXCEPTIONS) <= set(RUNTIME_CRITICAL_SOURCES)
        fixture_marker = b"validated deployed runtime fixture"
        for name in RUNTIME_CRITICAL_SOURCES:
            fixture = site / name
            fixture.parent.mkdir(parents=True, exist_ok=True)
            original = Path(sources[name]["path"]).read_bytes()
            fixture.write_bytes(fixture_marker if name in PINNED_RUNTIME_EXCEPTIONS
                                else original)

        actual_file_sha256 = file_sha256

        def fixture_sha256(path: Path) -> str:
            for name, exception in PINNED_RUNTIME_EXCEPTIONS.items():
                if (path == site / name and path.is_file() and
                        path.read_bytes() == fixture_marker):
                    return exception["runtime_sha256"]
            return actual_file_sha256(path)

        with patch.object(sys.modules[__name__], "file_sha256",
                          side_effect=fixture_sha256):
            runtime = runtime_source_sync(sources, site)
            assert len(runtime["files"]) == 20
            assert sum(item["policy"] == "exact_match"
                       for item in runtime["files"].values()) == 18
            assert sum(item["policy"] == "pinned_observability_exception"
                       for item in runtime["files"].values()) == 2
            assert all(not runtime["files"][name]["match"]
                       for name in PINNED_RUNTIME_EXCEPTIONS)
            assert len(runtime["pinned_runtime_exceptions"]) == 2
            verify_formal_source_freeze(sources, runtime)
            for name in RUNTIME_CRITICAL_SOURCES:
                fixture = site / name
                original = fixture.read_bytes()
                fixture.write_bytes(b"not the repo source")
                try:
                    runtime_source_sync(sources, site)
                except RuntimeError as exc:
                    mismatch = json.loads(str(exc).split(": ", 1)[1])
                    assert len(mismatch) == 1
                    assert mismatch[0]["runtime_path"] == str(fixture)
                else:
                    raise AssertionError(f"Formal runtime mismatch accepted: {name}")
                finally:
                    fixture.write_bytes(original)
            for name in PINNED_RUNTIME_EXCEPTIONS:
                altered = {key: dict(item) for key, item in sources.items()}
                altered[name]["sha256"] = "changed repo hash"
                try:
                    runtime_source_sync(altered, site)
                except RuntimeError as exc:
                    mismatch = json.loads(str(exc).split(": ", 1)[1])
                    assert len(mismatch) == 1
                    assert mismatch[0]["repo_sha256"] == "changed repo hash"
                else:
                    raise AssertionError(f"Formal exception repo drift accepted: {name}")
        scripts = site / "bin"
        scripts.mkdir()
        cli = scripts / "vllm"
        cli.write_text(f"#!{sys.executable}\n", encoding="utf-8")
        with patch.object(shutil, "which", return_value=str(cli)), \
             patch.object(sysconfig, "get_path", return_value=str(scripts)):
            assert vllm_cli_binding()["path"] == str(cli)
            cli.write_text(f"#!{site / 'other_python'}\n", encoding="utf-8")
            try:
                vllm_cli_binding()
            except RuntimeError as exc:
                assert "CLI Python differs" in str(exc)
            else:
                raise AssertionError("wrong Formal vllm CLI Python accepted")
    source = source_hashes()
    altered = {name: dict(item) for name, item in source.items()}
    first = next(iter(altered))
    altered[first]["sha256"] = "drift"
    try:
        verify_formal_source_freeze(altered, {"site_packages": "unused"})
    except RuntimeError as exc:
        assert "source hash drift" in str(exc)
    else:
        raise AssertionError("Formal source drift accepted")


def commands(args: argparse.Namespace, cell: Path, rate: float, seed: int) -> dict[str, list[str]]:
    benchmark = [args.python, str(SCRIPT_DIR / "bench_e3_sustained_mixed.py"),
                 "--offered-rps", str(rate), "--lead-s", str(args.lead_s),
                 "--measure-s", str(args.measure_s), "--trailing-s", str(args.trailing_s),
                 "--drain-s", str(args.drain_s), "--seed", str(seed),
                 "--images-per-group", str(args.images_per_group),
                 "--videos-per-group", str(args.videos_per_group),
                 "--model", args.model, "--max-tokens", str(args.max_tokens),
                 "--request-timeout-s", str(args.request_timeout_s),
                 "--proxy-url", f"http://127.0.0.1:{args.proxy_port}/v1/chat/completions",
                 "--output-dir", str(cell), "--video", str(args.video),
                 "--images", *map(str, args.images)]
    sampler = [args.python, str(SCRIPT_DIR / "sample_gpu_metrics.py"),
               "--interval-ms", str(args.gpu_interval_ms),
               "--gpu-e", str(args.gpu_e), "--gpu-pd", str(args.gpu_pd),
               "--output-csv", str(cell / "gpu_samples.csv")]
    return {"launcher": ["bash", str(SCRIPT_DIR / "disagg_1e1pd_no_bench.sh")],
            "benchmark": benchmark, "sampler": sampler}


def wait_sampler_ready(path: Path, process: subprocess.Popen,
                       timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"GPU sampler exited before first samples: {process.returncode}")
        if path.exists():
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if {row.get("role") for row in rows} >= {"encoder", "pd"}:
                return
        time.sleep(0.1)
    raise RuntimeError("GPU sampler did not record both roles before lead-in")


def run_cell(args: argparse.Namespace, cell: Path, config: str, rate: float,
             seed: int, mapping: dict, *, formal: bool = False) -> dict[str, Any]:
    cell.mkdir(parents=True, exist_ok=False)
    logs = cell / "logs"
    logs.mkdir()
    ec = cell / "ec_payload"
    env = os.environ.copy()
    env.update(effective_config(config, args.diagnostic))
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "MODEL": args.model, "GPU_E": str(args.gpu_e),
                "GPU_PD": str(args.gpu_pd), "ENCODE_PORT": str(args.encode_port),
                "PREFILL_DECODE_PORT": str(args.pd_port),
                "PROXY_PORT": str(args.proxy_port),
                "ALLOWED_LOCAL_MEDIA_PATH": str(args.data_root),
                "EC_SHARED_STORAGE_PATH": str(ec), "LOG_PATH": str(logs)})
    ports = {"encoder": args.encode_port, "pd": args.pd_port,
             "proxy": args.proxy_port}
    command = commands(args, cell, rate, seed)
    metadata = {"config": config, "offered_rps": rate, "seed": seed,
                "diagnostic": args.diagnostic,
                "keep_ec_artifacts": args.keep_ec_artifacts,
                "selected_configs": args.configs,
                "commands": command, "environment": {
                    key: value for key, value in env.items()
                    if key.startswith("VLLM_") or key in (
                        "MODEL", "GPU_E", "GPU_PD", "ENCODE_PORT",
                        "PREFILL_DECODE_PORT", "PROXY_PORT",
                        "ALLOWED_LOCAL_MEDIA_PATH", "EC_SHARED_STORAGE_PATH",
                        "LOG_PATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")},
                "gpu_mapping": mapping, "git": provenance(), "success": False,
                "shutdown": {}, "ec_cleanup": False, "ec_footprint": None,
                "ec_cleanup_skipped": False, "ec_cleanup_skip_reason": None,
                "benchmark_returncode": None, "failure": None}
    launcher = sampler = None
    pgid = None
    try:
        occupied = occupied_ports(ports)
        metadata["port_precheck"] = occupied
        if occupied:
            raise RuntimeError(f"occupied ports: {occupied}")
        with (logs / "launcher.log").open("w", encoding="utf-8") as out:
            launcher = subprocess.Popen(command["launcher"], cwd=SCRIPT_DIR,
                                        env=env, stdout=out, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            pgid = os.getpgid(launcher.pid)
            ready, detail, reason = poll_readiness(
                process=launcher, ports=ports, timeout_s=args.startup_timeout_s)
            metadata["readiness"] = detail
            if not ready:
                raise RuntimeError(reason or "readiness failed")
            with (logs / "sampler.log").open("w", encoding="utf-8") as gpu_log:
                sampler = subprocess.Popen(command["sampler"], cwd=SCRIPT_DIR,
                                           env=env, stdout=gpu_log,
                                           stderr=subprocess.STDOUT)
                wait_sampler_ready(cell / "gpu_samples.csv", sampler)
                with (logs / "benchmark.log").open("w", encoding="utf-8") as bench_log:
                    result = subprocess.run(command["benchmark"], cwd=SCRIPT_DIR,
                                            env=env, stdout=bench_log,
                                            stderr=subprocess.STDOUT)
                metadata["benchmark_returncode"] = result.returncode
                if result.returncode:
                    raise RuntimeError(f"benchmark exited {result.returncode}")
                if formal:
                    health = {name: service_ready(port)[0]
                              for name, port in ports.items()}
                    metadata["serving_healthy_before_shutdown"] = health
                    if launcher.poll() is not None or not all(health.values()):
                        raise RuntimeError(
                            f"serving process/health failed before shutdown: {health}")
    except Exception as exc:
        metadata["failure"] = f"{type(exc).__name__}: {exc}"
    finally:
        # Stop serving only after the benchmark has finished draining.
        if launcher is not None:
            good, shutdown = stop_process_group(
                process=launcher, pgid=pgid, ports=ports,
                shutdown_timeout_s=args.shutdown_timeout_s)
            metadata["shutdown"] = shutdown
            if not good:
                metadata["failure"] = metadata["failure"] or "shutdown verification failed"
        if sampler is not None:
            if sampler.poll() is None:
                sampler.terminate()
            try:
                sampler.wait(timeout=10)
            except subprocess.TimeoutExpired:
                sampler.kill()
                sampler.wait(timeout=10)
            metadata["sampler_returncode"] = sampler.returncode
        try:
            metadata.update(finalize_ec_artifacts(
                ec, cell, metadata["shutdown"], args.keep_ec_artifacts))
        except Exception as exc:
            metadata["failure"] = metadata["failure"] or f"EC cleanup: {exc}"
        metadata["success"] = cell_succeeded(metadata, args.keep_ec_artifacts)
        write_json(cell / "metadata.json", metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pilot", "formal"], required=True)
    rates = p.add_mutually_exclusive_group(required=True)
    rates.add_argument("--offered-rps", type=float)
    rates.add_argument("--offered-rps-list", type=float, nargs="+")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preflight-only", action="store_true",
                   help="Formal only: verify sources/runtime/media without starting a suite")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--keep-ec-artifacts", action="store_true")
    p.add_argument("--configs", nargs="+", choices=["A1", "A5"],
                   default=["A1", "A5"])
    p.add_argument("--seed", type=int, default=20260923)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--images-per-group", type=int, default=4)
    p.add_argument("--videos-per-group", type=int, default=1)
    p.add_argument("--lead-s", type=float, default=15)
    p.add_argument("--measure-s", type=float, default=90)
    p.add_argument("--trailing-s", type=float, default=15)
    p.add_argument("--drain-s", type=float, default=300)
    p.add_argument("--request-timeout-s", type=float, default=600)
    p.add_argument("--gpu-interval-ms", type=int, default=200)
    p.add_argument("--startup-timeout-s", type=float, default=1800)
    p.add_argument("--shutdown-timeout-s", type=float, default=60)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--data-root", type=Path,
                   default=DEFAULT_DATA_ROOT)
    p.add_argument("--video", type=Path)
    p.add_argument("--images", type=Path, nargs="+")
    p.add_argument("--gpu-e", type=int, default=0)
    p.add_argument("--gpu-pd", type=int, default=1)
    p.add_argument("--encode-port", type=int, default=19534)
    p.add_argument("--pd-port", type=int, default=19535)
    p.add_argument("--proxy-port", type=int, default=10001)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()
    args.data_root = args.data_root.resolve()
    args.video = (args.video or args.data_root / "mixed/videos/resolution_sweep/test3_540p.mp4").resolve()
    args.images = [path.resolve() for path in (args.images or [
        args.data_root / f"mixed/images/test_{i}.jpg" for i in range(4)])]
    args.rates = args.offered_rps_list or [args.offered_rps]
    if any(rate is None or rate <= 0 for rate in args.rates):
        p.error("all offered rates must be positive")
    if len(set(args.rates)) != len(args.rates):
        p.error("offered rates must be unique")
    if len(set(args.configs)) != len(args.configs):
        p.error("configs must be unique")
    if args.images_per_group < 1 or args.videos_per_group < 1:
        p.error("E3 mixed groups require both counts >= 1")
    if min(args.lead_s, args.trailing_s) < 0 or min(args.measure_s, args.drain_s,
            args.request_timeout_s) <= 0:
        p.error("invalid timing")
    validate_distinct_ports({"encoder": args.encode_port, "pd": args.pd_port,
                             "proxy": args.proxy_port})
    if args.gpu_e == args.gpu_pd or args.gpu_interval_ms < 100:
        p.error("distinct GPU indices and >=100 ms sampling interval required")
    if args.mode == "formal":
        if args.repetitions < 1 or set(args.configs) != {"A1", "A5"}:
            p.error("Formal requires positive --repetitions and both A1/A5 configs")
        if args.diagnostic or args.keep_ec_artifacts:
            p.error("Formal requires performance mode and verified EC cleanup")
        if args.gpu_interval_ms != 200 or args.max_tokens != 32:
            p.error("Formal freezes GPU sampling at 200ms and max_tokens at 32")
        if Path(args.python).resolve() != Path(sys.executable).resolve():
            p.error("Formal --python must match the current Python environment")
    elif args.preflight_only:
        p.error("--preflight-only is Formal-only")
    if args.dry_run and args.preflight_only:
        p.error("choose either --dry-run or --preflight-only")
    try:
        backend_keepalive_s = int(os.environ.get("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "5"))
    except ValueError:
        p.error("VLLM_HTTP_TIMEOUT_KEEP_ALIVE must be an integer number of seconds")
    if backend_keepalive_s <= float(PERF["VLLM_EPD_PROXY_KEEPALIVE_TIMEOUT_S"]):
        p.error("E3 proxy keep-alive must be below backend HTTP keep-alive")
    return args


def run_formal(args: argparse.Namespace) -> int:
    from analyze_e3_sustained_load import (validate_cell,
                                           validate_formal_cell_result,
                                           validate_formal_run_timing)

    plans = formal_plans(args)
    ratio = {"image": args.images_per_group, "video": args.videos_per_group}
    mix_label = f"i{args.images_per_group}v{args.videos_per_group}"
    suite = (args.output_root.resolve() /
             f"e3_sustained_formal_{mix_label}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}")
    if args.dry_run:
        print(json.dumps({"mode": "formal", "suite_path": str(suite),
                          "repetitions": args.repetitions,
                          "offered_rps_list": args.rates,
                          "seed_formula": "base_seed + repetition_index*1000000 + load_index; zero-based indices",
                          "order_formula": "A1-first if (repetition_index + load_index) is even",
                          "plans": [{k: v for k, v in plan.items()
                                     if k != "scheduled_offsets_s"} for plan in plans]},
                         indent=2, sort_keys=True))
        return 0

    if os.name != "posix" and not args.preflight_only:
        raise RuntimeError("real Formal suite requires POSIX process-group supervision")
    for media in [*args.images, args.video]:
        if not media.is_file() or not media.resolve().is_relative_to(args.data_root):
            raise FileNotFoundError(f"media missing or outside data root: {media}")
    sources = source_hashes()
    runtime_sources = runtime_source_sync(sources)
    cli_binding = vllm_cli_binding()
    media_provenance = formal_media_provenance(args)
    if args.preflight_only:
        print(json.dumps({"mode": "formal", "preflight": "passed",
                          "git": provenance(), "sources": sources,
                          "runtime_sources": runtime_sources,
                          "vllm_cli_binding": cli_binding,
                          "media_provenance": media_provenance,
                          "plans": [{k: v for k, v in plan.items()
                                     if k != "scheduled_offsets_s"} for plan in plans]},
                         indent=2, sort_keys=True))
        return 0

    mapping = gpu_mapping(args.gpu_e, args.gpu_pd)
    suite.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 2, "mode": "formal", "status": "running",
        "start_time_utc": datetime.now(timezone.utc).isoformat(),
        "end_time_utc": None,
        "repetitions": args.repetitions, "base_seed": args.seed,
        "seed_stride": FORMAL_SEED_STRIDE,
        "seed_formula": "base_seed + repetition_index*seed_stride + load_index; zero-based indices",
        "order_formula": "A1-first if (repetition_index + load_index) is even",
        "selected_configs": ["A1", "A5"],
        "offered_rps_list": args.rates, "plans": plans, "cells": [],
        "target_ratio": ratio, "group_size": sum(ratio.values()),
        "target_video_fraction": args.videos_per_group / sum(ratio.values()),
        "timing": {"lead_s": args.lead_s, "measure_s": args.measure_s,
                   "trailing_s": args.trailing_s, "drain_s": args.drain_s,
                   "request_timeout_s": args.request_timeout_s},
        "model": args.model,
        "media": {"video": str(args.video),
                  "images": list(map(str, args.images))},
        "media_provenance": media_provenance,
        "max_tokens": args.max_tokens,
        "cache_busting": "unique per-media chat content-part uuid",
        "config_env": CONFIG, "diagnostic": False,
        "vllm_environment_by_config": {
            config: captured_vllm_environment(config, False)
            for config in ("A1", "A5")},
        "keep_ec_artifacts": False,
        "gpu_mapping": mapping, "gpu_interval_ms": args.gpu_interval_ms,
        "git": provenance(), "sources": sources,
        "runtime_sources": runtime_sources,
        "vllm_cli_binding": cli_binding,
        "hostname": socket.gethostname(), "platform": platform.platform(),
        "python": sys.version, "percentile_method": "linear rank (n-1)*p",
        "failure": None,
    }
    manifest_path = suite / "suite_manifest.json"
    write_json(manifest_path, manifest)
    print(json.dumps({"formal_suite_path": str(suite),
                      "planned_cells": 2 * len(plans)}), flush=True)
    try:
        for plan in plans:
            for config in plan["order"]:
                verify_formal_source_freeze(sources, runtime_sources)
                if vllm_cli_binding() != cli_binding:
                    raise RuntimeError("Formal vllm CLI binding changed during suite")
                cell = suite / plan["load_path"] / config
                started = datetime.now(timezone.utc).isoformat()
                info = run_cell(args, cell, config, plan["rate"], plan["seed"],
                                mapping, formal=True)
                ended = datetime.now(timezone.utc).isoformat()
                record = {
                    "block_index": plan["block_index"],
                    "load_index": plan["load_index"],
                    "rate": plan["rate"], "seed": plan["seed"],
                    "config": config, "path": str(cell),
                    "started_at_utc": started, "ended_at_utc": ended,
                    "success": info["success"],
                    "valid_formal_sample": False,
                    "benchmark_returncode": info["benchmark_returncode"],
                    "sampler_returncode": info.get("sampler_returncode"),
                    "shutdown": info["shutdown"],
                    "ec_cleanup": info["ec_cleanup"],
                    "serving_healthy_before_shutdown": info.get(
                        "serving_healthy_before_shutdown"),
                }
                manifest["cells"].append(record)
                write_json(manifest_path, manifest)
                try:
                    if not info["success"]:
                        raise RuntimeError(f"cell failed: {info['failure']}")
                    verify_formal_source_freeze(sources, runtime_sources)
                    if vllm_cli_binding() != cli_binding:
                        raise RuntimeError("Formal vllm CLI binding changed during suite")
                    result = validate_cell(cell, manifest, plan, config)
                    validate_formal_run_timing(cell, manifest["timing"])
                    validate_formal_cell_result(result, info, mapping,
                                                manifest["vllm_environment_by_config"][config])
                    record["valid_formal_sample"] = True
                    record["source_freeze_verified"] = True
                    write_json(manifest_path, manifest)
                except Exception as exc:
                    record["validation_error"] = f"{type(exc).__name__}: {exc}"
                    raise
        verify_formal_source_freeze(sources, runtime_sources)
        if vllm_cli_binding() != cli_binding:
            raise RuntimeError("Formal vllm CLI binding changed during suite")
        manifest["status"] = "complete"
        manifest["end_time_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
        analysis = subprocess.run([
            args.python, str(SCRIPT_DIR / "analyze_e3_sustained_load.py"),
            "--suite-dir", str(suite)], cwd=SCRIPT_DIR)
        manifest["analysis_returncode"] = analysis.returncode
        if analysis.returncode:
            raise RuntimeError(f"Formal analyzer exited {analysis.returncode}")
        write_json(manifest_path, manifest)
        return 0
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failure"] = f"{type(exc).__name__}: {exc}"
        manifest["end_time_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
        raise


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test_cleanup()
        self_test_diagnostic_options()
        self_test_formal_plan()
        print("runner cleanup/diagnostic self-test: OK")
        return 0
    if args.mode == "formal":
        return run_formal(args)
    group_size = args.images_per_group + args.videos_per_group
    target_ratio = {"image": args.images_per_group,
                    "video": args.videos_per_group}
    target_video_fraction = args.videos_per_group / group_size
    mix_label = f"i{args.images_per_group}v{args.videos_per_group}"
    suite = args.output_root.resolve() / f"e3_sustained_pilot_{mix_label}_{stamp()}"
    plans = []
    for index, rate in enumerate(args.rates):
        seed = args.seed + index
        rows = make_schedule(rate, args.lead_s, args.measure_s,
                             args.trailing_s, seed,
                             list(map(str, args.images)), str(args.video),
                             args.images_per_group, args.videos_per_group)
        validate_schedule(rows, args.images_per_group, args.videos_per_group)
        measurement_modalities = {row["modality"] for row in rows
                                  if row["cohort"] == "measurement"}
        if measurement_modalities != {"image", "video"}:
            raise ValueError(
                f"load {rate:g} seed {seed} has no measurement images or videos")
        order = plan_config_order(args.configs, index)
        load_path = f"load_{index + 1:02d}_{rate:g}rps"
        plans.append({"rate": rate, "seed": seed, "order": order,
                      "load_path": load_path, "expected_requests": len(rows),
                      "expected_measurement_requests": sum(
                          row["cohort"] == "measurement" for row in rows),
                      "expected_measurement_images": sum(
                          row["cohort"] == "measurement" and
                          row["modality"] == "image" for row in rows),
                      "expected_measurement_videos": sum(
                          row["cohort"] == "measurement" and
                          row["modality"] == "video" for row in rows),
                      "scheduled_offsets_s": [row["scheduled_offset_s"] for row in rows]})
    if args.dry_run:
        print(json.dumps({"mode": "pilot", "suite_path": str(suite),
                          "diagnostic": args.diagnostic,
                          "keep_ec_artifacts": args.keep_ec_artifacts,
                          "selected_configs": args.configs,
                          "mix_label": mix_label, "target_ratio": target_ratio,
                          "group_size": group_size,
                          "target_video_fraction": target_video_fraction,
                          "plans": [{k: v for k, v in plan.items()
                                     if k != "scheduled_offsets_s"} for plan in plans],
                          "config_env": {config: effective_config(config, args.diagnostic)
                                         for config in args.configs},
                          "vllm_environment_by_config": {
                              config: captured_vllm_environment(config, args.diagnostic)
                              for config in args.configs},
                          "timing": {"lead_s": args.lead_s, "measure_s": args.measure_s,
                                     "trailing_s": args.trailing_s, "drain_s": args.drain_s},
                          "gpu_mapping": {"GPU_E": args.gpu_e, "GPU_PD": args.gpu_pd,
                                          "uuid": "resolved at runtime"},
                          "cache_busting": "unique per-media chat content-part uuid",
                          "commands": {plan["load_path"]: {
                              c: commands(args, suite / plan["load_path"] / c,
                                          plan["rate"], plan["seed"])
                              for c in plan["order"]} for plan in plans}},
                         indent=2, sort_keys=True))
        return 0
    if os.name != "posix":
        raise RuntimeError("real pilot requires POSIX process-group supervision")
    for media in [*args.images, args.video]:
        if not media.is_file() or not media.resolve().is_relative_to(args.data_root):
            raise FileNotFoundError(f"media missing or outside data root: {media}")
    mapping = gpu_mapping(args.gpu_e, args.gpu_pd)
    sources = source_hashes()
    suite.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "mode": "pilot", "status": "running",
                "diagnostic": args.diagnostic,
                "keep_ec_artifacts": args.keep_ec_artifacts,
                "selected_configs": args.configs,
                "offered_rps_list": args.rates, "plans": plans,
                "config_env": {config: effective_config(config, args.diagnostic)
                               for config in args.configs},
                "vllm_environment_by_config": {
                    config: captured_vllm_environment(config, args.diagnostic)
                    for config in args.configs},
                "mix_label": mix_label,
                "target_ratio": target_ratio,
                "group_size": group_size,
                "target_video_fraction": target_video_fraction,
                "measurement_mix_warning_policy": (
                    "warn when absolute video-fraction deviation exceeds "
                    "one partial logical boundary group's maximum: "
                    "images_per_group*videos_per_group/group_size/measurement_count"),
                "timing": {"lead_s": args.lead_s, "measure_s": args.measure_s,
                           "trailing_s": args.trailing_s, "drain_s": args.drain_s},
                "model": args.model, "media": {"video": str(args.video),
                                                 "images": list(map(str, args.images))},
                "cache_busting": "unique per-media chat content-part uuid",
                "gpu_mapping": mapping, "gpu_interval_ms": args.gpu_interval_ms,
                "git": provenance(), "sources": sources,
                "hostname": socket.gethostname(), "platform": platform.platform(),
                "python": sys.version, "percentile_method": "linear rank (n-1)*p",
                "commands": {plan["load_path"]: {
                    config: commands(args, suite / plan["load_path"] / config,
                                     plan["rate"], plan["seed"])
                    for config in plan["order"]} for plan in plans},
                "cells": []}
    manifest_path = suite / "suite_manifest.json"
    write_json(manifest_path, manifest)
    for plan in plans:
        for config in plan["order"]:
            cell = suite / plan["load_path"] / config
            info = run_cell(args, cell, config, plan["rate"], plan["seed"], mapping)
            manifest["cells"].append({"config": config, "rate": plan["rate"],
                                      "seed": plan["seed"], "path": str(cell),
                                      "success": info["success"]})
            write_json(manifest_path, manifest)
            if not info["success"]:
                manifest["status"] = "failed"
                write_json(manifest_path, manifest)
                raise RuntimeError(f"cell failed: {cell}: {info['failure']}")
    manifest["status"] = "complete"
    if args.diagnostic or args.keep_ec_artifacts or args.configs != ["A1", "A5"]:
        manifest["analysis_skipped_reason"] = (
            "diagnostic/preserved-EC/subset run is not a comparable A1/A5 pilot pair")
        write_json(manifest_path, manifest)
        return 0
    write_json(manifest_path, manifest)
    analysis = subprocess.run([args.python,
                               str(SCRIPT_DIR / "analyze_e3_sustained_load.py"),
                               "--suite-dir", str(suite)], cwd=SCRIPT_DIR)
    manifest["analysis_returncode"] = analysis.returncode
    if analysis.returncode:
        manifest["status"] = "analysis_failed"
    write_json(manifest_path, manifest)
    return analysis.returncode


if __name__ == "__main__":
    sys.exit(main())

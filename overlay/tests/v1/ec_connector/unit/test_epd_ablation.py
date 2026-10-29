# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import csv
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
SCRIPT_DIR = ROOT / "examples" / "online_serving" / "disaggregated_encoder"
sys.path.insert(0, str(SCRIPT_DIR))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


configs = load_module("ablation_configs", SCRIPT_DIR / "ablation_configs.py")
analyze = load_module("analyze_epd_ablation", SCRIPT_DIR / "analyze_epd_ablation.py")
runner = load_module("run_epd_ablation", SCRIPT_DIR / "run_epd_ablation.py")
bench = load_module("bench_1vNi_phase_marker_stream", SCRIPT_DIR / "bench_1vNi_phase_marker_stream.py")


@pytest.fixture
def fixed_platform_metadata(monkeypatch):
    # On Linux, platform.platform() may lazily invoke `uname -p` through the
    # same subprocess module mocked below. Keep metadata collection separate
    # from assertions about whether a benchmark subprocess is launched.
    monkeypatch.setattr(runner.platform, "platform", lambda: "test-platform")


def request(request_id: str, ttft: float = 10.0, latency: float = 20.0, **overrides):
    data = {
        "request_id": request_id,
        "status": 200,
        "error": None,
        "request_exception": None,
        "stream_completed": True,
        "send_ts": 1.0,
        "first_stream_ts": 1.1,
        "first_content_ts": 1.2,
        "done_ts": 2.0,
        "stream_ttft_ms": 5.0,
        "content_ttft_ms": ttft,
        "total_latency_ms": latency,
        "content_chars": 10,
    }
    data.update(overrides)
    return data


def benchmark_json(image_ttfts=None, **overrides):
    image_ttfts = image_ttfts or [10.0, 20.0, 30.0, 40.0]
    data = {
        "schema_version": 2,
        "success": True,
        "failure_reason": None,
        "marker": {
            "event": "video_pre_encoder_ready",
            "request_id": "suite-run01-video-token",
        },
        "formal": {
            "video": request("video", ttft=100.0, latency=300.0),
            "images": [
                request(f"image{i}", ttft=value, latency=value + 100.0)
                for i, value in enumerate(image_ttfts)
            ],
        },
    }
    data.update(overrides)
    return data


def metadata_json(**overrides):
    data = {
        "success": True,
        "safe_to_continue": True,
        "infrastructure_fatal": False,
        "failure_reason": None,
        "shutdown": {
            "process_group_gone": True,
            "ports_closed": True,
            "sent_sigkill": False,
        },
    }
    data.update(overrides)
    return data


def write_run(
    suite_dir: Path,
    config_id: str,
    run_id: str = "run_01",
    *,
    stamp: str = "20260610_010203",
    metadata=None,
    benchmark=None,
):
    run_dir = suite_dir / "experiments" / f"suite_{config_id}" / stamp / run_id
    (run_dir / "results").mkdir(parents=True)
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata if metadata is not None else metadata_json()),
        encoding="utf-8",
    )
    (run_dir / "results" / "benchmark.json").write_text(
        json.dumps(benchmark if benchmark is not None else benchmark_json()),
        encoding="utf-8",
    )
    return run_dir


def write_manifest(suite_dir: Path, runs: int = 1, selected=None):
    suite_dir.mkdir(parents=True, exist_ok=True)
    selected = selected or ["A0", "A1", "A2", "A3", "A4", "A5"]
    (suite_dir / "manifest.json").write_text(
        json.dumps(
            {
                "runs": runs,
                "selected_config_ids": selected,
                "config_experiment_names": {f"A{i}": f"suite_A{i}" for i in range(6)},
            }
        ),
        encoding="utf-8",
    )


def test_environment_generation_for_a0_to_a5():
    cfgs = configs.ablation_configs()
    assert set(cfgs) == {"A0", "A1", "A2", "A3", "A4", "A5"}
    assert cfgs["A0"].env["VLLM_USE_PREFILL_READY_MMSTATE"] == "0"
    assert cfgs["A0"].env["VLLM_PREFILL_READY_MMSTATE_STRICT"] == "0"
    assert cfgs["A1"].env["VLLM_USE_PREFILL_READY_MMSTATE"] == "1"
    assert cfgs["A1"].env["VLLM_PREFILL_READY_MMSTATE_STRICT"] == "1"
    for config_id in ("A2", "A3", "A4", "A5"):
        assert cfgs[config_id].env["VLLM_USE_PREFILL_READY_MMSTATE"] == "1"
        assert cfgs[config_id].env["VLLM_PREFILL_READY_MMSTATE_STRICT"] == "1"
    assert cfgs["A2"].env["VLLM_EPD_VIDEO_CHUNK_YIELD"] == "1"
    assert cfgs["A2"].env["VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY"] == "none"
    assert cfgs["A2"].env["VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD"] == "0"
    assert cfgs["A3"].env["VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY"] == "image_first"
    assert cfgs["A4"].env["VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET"] == "1000"
    assert cfgs["A5"].env["VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY"] == "target_visual_tokens"


def test_a2_no_admission_scheduler_fence_is_present():
    scheduler_text = (ROOT / "vllm" / "v1" / "core" / "sched" / "scheduler.py").read_text(
        encoding="utf-8"
    )
    assert "def _video_chunk_no_admission_enabled" in scheduler_text
    assert 'VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY == "none"' in scheduler_text
    assert "video_chunk_no_admission_defer" in scheduler_text


def test_no_irrelevant_chunk_variables_affect_a0_a1():
    for config_id in ("A0", "A1"):
        env = configs.ablation_configs()[config_id].env
        assert "VLLM_EPD_VIDEO_CHUNK_SIZE_T" not in env
        assert "VLLM_EPD_VIDEO_CHUNK_MODE" not in env
        assert "VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS" not in env


def test_performance_and_correctness_modes_are_separate():
    assert configs.mode_env(correctness_mode=False)["VLLM_DEEP_TRACE"] == "0"
    assert configs.mode_env(correctness_mode=False)["VLLM_PREFILL_READY_STATE_COMPARE"] == "0"
    assert configs.mode_env(correctness_mode=True)["VLLM_DEEP_TRACE"] == "1"
    assert configs.mode_env(correctness_mode=True)["VLLM_PREFILL_READY_STATE_COMPARE"] == "1"


def test_strict_environment_is_controlled():
    assert "VLLM_PREFILL_READY_MMSTATE_STRICT" in configs.CONTROLLED_ENV_VARS


def test_controlled_environment_sanitizes_stale_parent_values():
    env = runner.build_config_environment(
        inherited_env={
            "PATH": "keep",
            "VLLM_EPD_VIDEO_CHUNK_SIZE_T": "999",
            "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY": "image_first",
        },
        common_env=configs.mode_env(correctness_mode=False),
        config_env=configs.ablation_configs()["A0"].env,
    )
    assert env["PATH"] == "keep"
    assert env["VLLM_EPD_VIDEO_CHUNK_ENABLE"] == "0"
    assert "VLLM_EPD_VIDEO_CHUNK_SIZE_T" not in env
    assert "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY" not in env


def test_video_pre_encoder_ready_selects_measured_video_not_warmup(tmp_path):
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    (marker_dir / "video_pre_encoder_ready.suite-warmup-video-token").write_text(
        json.dumps({"event": "video_pre_encoder_ready", "request_id": "suite-warmup-video-token"}),
        encoding="utf-8",
    )
    (marker_dir / "video_pre_encoder_ready.suite-run01-video-token").write_text(
        json.dumps({"event": "video_pre_encoder_ready", "request_id": "suite-run01-video-token"}),
        encoding="utf-8",
    )
    marker = bench.find_marker_once(marker_dir, "video_pre_encoder_ready", "suite-run01-video-token")
    assert marker is not None
    assert marker.request_id == "suite-run01-video-token"


def test_repeated_markers_trigger_only_first_match(tmp_path):
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    first = marker_dir / "video_pre_encoder_ready.req:0"
    second = marker_dir / "video_pre_encoder_ready.req:1"
    first.write_text(json.dumps({"event": "video_pre_encoder_ready", "request_id": "req:0", "ts": 1}), encoding="utf-8")
    second.write_text(json.dumps({"event": "video_pre_encoder_ready", "request_id": "req:1", "ts": 2}), encoding="utf-8")
    marker = bench.find_marker_once(marker_dir, "video_pre_encoder_ready", "req")
    assert marker is not None
    assert marker.payload["ts"] == 1


@pytest.mark.usefixtures("fixed_platform_metadata")
def test_dry_run_does_not_invoke_subprocess(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    rc = runner.main(["--runs", "1", "--suite-dir", str(tmp_path), "--dry-run", "--only", "A0"])
    assert rc == 0
    assert calls == []


def test_preflight_validation_checks_required_paths(tmp_path):
    script = tmp_path / "script.py"
    script.write_text("# ok\n", encoding="utf-8")
    workload = configs.WorkloadDefaults(data_root=tmp_path / "data")
    errors = runner.validate_preflight(
        args=runner.parse_args(["--runs", "1"]),
        workload=workload,
        runner_script=script,
        launch_script=script,
        benchmark_script=script,
    )
    assert any("required path" in error for error in errors)


def test_preflight_validation_accepts_complete_fixture(tmp_path):
    script = tmp_path / "script.py"
    script.write_text("# ok\n", encoding="utf-8")
    data_root = tmp_path / "data"
    image_dir = data_root / "mixed" / "images"
    video_dir = data_root / "mixed" / "videos"
    resolution_dir = video_dir / "resolution_sweep"
    image_dir.mkdir(parents=True)
    resolution_dir.mkdir(parents=True)
    for idx in range(4):
        (image_dir / f"test_{idx}.jpg").write_text("x", encoding="utf-8")
    (image_dir / "warmup.jpg").write_text("x", encoding="utf-8")
    (video_dir / "test0.mp4").write_text("x", encoding="utf-8")
    (resolution_dir / "test3_540p.mp4").write_text("x", encoding="utf-8")
    workload = configs.WorkloadDefaults(data_root=data_root)
    assert runner.validate_preflight(
        args=runner.parse_args(["--runs", "1"]),
        workload=workload,
        runner_script=script,
        launch_script=script,
        benchmark_script=script,
    ) == []


def test_valid_run_classification(tmp_path):
    suite = tmp_path / "suite"
    write_manifest(suite)
    run_dir = write_run(suite, "A0")
    record = analyze.classify_run(run_dir, "A0", "baseline")
    assert record.valid


def test_invalid_run_classification_preserves_reason(tmp_path):
    suite = tmp_path / "suite"
    run_dir = write_run(
        suite,
        "A0",
        metadata=metadata_json(success=False, failure_reason="service startup failure"),
    )
    record = analyze.classify_run(run_dir, "A0", "baseline")
    assert not record.valid
    assert record.reason == "service startup failure"


def test_missing_field_handling_marks_invalid(tmp_path):
    suite = tmp_path / "suite"
    bad = benchmark_json()
    bad["formal"]["images"][0]["content_ttft_ms"] = None
    run_dir = write_run(suite, "A0", benchmark=bad)
    record = analyze.classify_run(run_dir, "A0", "baseline")
    assert not record.valid
    assert "image 0" in record.reason


def test_percentile_calculation_linear_interpolation():
    assert analyze.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert analyze.percentile([1.0, 2.0, 3.0, 4.0], 0.95) == pytest.approx(3.85)


def test_run_level_bootstrap_resamples_runs_not_images():
    ci = analyze.bootstrap_ci_by_run([[1.0, 1.0], [100.0, 100.0]], samples=200, seed=0)
    assert ci is not None
    assert ci[0] >= 1.0
    assert ci[1] <= 100.0


def test_high_latency_valid_samples_are_not_removed(tmp_path):
    suite = tmp_path / "suite"
    write_manifest(suite)
    write_run(suite, "A0", benchmark=benchmark_json([10.0, 20.0, 30.0, 10000.0]))
    result = analyze.analyze_suite(suite, no_bootstrap=True)
    row = result["summary"][0]
    assert row["image_ttft_max_ms"] == 10000.0
    assert row["image_count"] == 4


def test_missing_selected_configuration_appears_in_analysis(tmp_path):
    suite = tmp_path / "suite"
    write_manifest(suite, runs=1, selected=["A0", "A1"])
    write_run(suite, "A0")
    result = analyze.analyze_suite(suite, no_bootstrap=True)
    rows = {row["config_id"]: row for row in result["summary"]}
    assert set(rows) == {"A0", "A1"}
    assert rows["A1"]["discovered_runs"] == 0
    assert rows["A1"]["valid_runs"] == 0
    assert rows["A1"]["missing_runs"] == 1
    assert result["suite_issues"][0]["config_id"] == "A1"


def test_run_ids_are_unique_across_timestamp_directories(tmp_path):
    suite = tmp_path / "suite"
    write_manifest(suite, runs=2, selected=["A0"])
    write_run(suite, "A0", stamp="20260610_010203")
    write_run(suite, "A0", stamp="20260610_020304")
    result = analyze.analyze_suite(suite, no_bootstrap=True)
    run_ids = {row.run_id for row in result["records"]}
    assert "suite_A0/20260610_010203/run_01" in run_ids
    assert "suite_A0/20260610_020304/run_01" in run_ids


def test_latex_escaping():
    assert analyze.latex_escape("A_1 & 50%") == r"A\_1 \& 50\%"


@pytest.mark.usefixtures("fixed_platform_metadata")
def test_resume_does_not_overwrite_valid_completed_result(monkeypatch, tmp_path):
    suite = tmp_path / "suite"
    write_manifest(suite)
    run_dir = write_run(suite, "A0")
    before = (run_dir / "metadata.json").read_text(encoding="utf-8")

    monkeypatch.setattr(runner, "validate_preflight", lambda **kwargs: [])
    monkeypatch.setattr(runner, "git_metadata", lambda: {})

    def fail_run(*args, **kwargs):
        raise AssertionError("subprocess.run should not be called for completed config")

    monkeypatch.setattr(runner.subprocess, "run", fail_run)
    rc = runner.main(["--runs", "1", "--suite-dir", str(suite), "--resume", "--only", "A0"])
    assert rc == 0
    assert (run_dir / "metadata.json").read_text(encoding="utf-8") == before


@pytest.mark.usefixtures("fixed_platform_metadata")
def test_partial_resume_is_rejected_without_overwrite(monkeypatch, tmp_path):
    suite = tmp_path / "suite"
    write_manifest(suite, runs=2, selected=["A0"])
    write_run(suite, "A0")
    monkeypatch.setattr(runner, "validate_preflight", lambda **kwargs: [])
    monkeypatch.setattr(runner, "git_metadata", lambda: {})
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("partial resume must not run subprocess"),
    )
    rc = runner.main(["--runs", "2", "--suite-dir", str(suite), "--resume", "--only", "A0"])
    assert rc == 1


class Completed:
    returncode = 0


def fake_trial_subprocess_for_suite(suite: Path):
    def fake_run(command, **kwargs):
        output_root = Path(command[command.index("--output-root") + 1])
        experiment_name = command[command.index("--experiment-name") + 1]
        config_id = experiment_name.rsplit("_", 1)[-1]
        run_dir = output_root / experiment_name / "20260610_010203" / "run_01"
        (run_dir / "results").mkdir(parents=True)
        (run_dir / "metadata.json").write_text(json.dumps(metadata_json()), encoding="utf-8")
        (run_dir / "results" / "benchmark.json").write_text(json.dumps(benchmark_json()), encoding="utf-8")
        return Completed()

    return fake_run


@pytest.mark.usefixtures("fixed_platform_metadata")
def test_outer_driver_returns_zero_for_complete_suite(monkeypatch, tmp_path):
    suite = tmp_path / "suite"
    monkeypatch.setattr(runner, "validate_preflight", lambda **kwargs: [])
    monkeypatch.setattr(runner, "git_metadata", lambda: {})
    monkeypatch.setattr(runner.subprocess, "run", fake_trial_subprocess_for_suite(suite))
    rc = runner.main(["--runs", "1", "--suite-dir", str(suite), "--only", "A0"])
    assert rc == 0


@pytest.mark.usefixtures("fixed_platform_metadata")
def test_outer_driver_returns_nonzero_for_failed_subprocess(monkeypatch, tmp_path):
    suite = tmp_path / "suite"
    monkeypatch.setattr(runner, "validate_preflight", lambda **kwargs: [])
    monkeypatch.setattr(runner, "git_metadata", lambda: {})

    class Failed:
        returncode = 3

    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: Failed())
    rc = runner.main(["--runs", "1", "--suite-dir", str(suite), "--only", "A0"])
    assert rc == 1


@pytest.mark.usefixtures("fixed_platform_metadata")
def test_attempt_files_are_unique_and_existing_files_preserved(monkeypatch, tmp_path):
    suite = tmp_path / "suite"
    (suite / "commands").mkdir(parents=True)
    (suite / "logs").mkdir()
    existing_command = suite / "commands" / "A0_attempt_01.json"
    existing_command.write_text("original", encoding="utf-8")
    monkeypatch.setattr(runner, "validate_preflight", lambda **kwargs: [])
    monkeypatch.setattr(runner, "git_metadata", lambda: {})
    monkeypatch.setattr(runner.subprocess, "run", fake_trial_subprocess_for_suite(suite))
    rc = runner.main(["--runs", "1", "--suite-dir", str(suite), "--only", "A0"])
    assert rc == 0
    assert existing_command.read_text(encoding="utf-8") == "original"
    assert (suite / "commands" / "A0_attempt_02.json").exists()


def test_unavailable_metrics_remain_empty_not_zero(tmp_path):
    suite = tmp_path / "suite"
    write_manifest(suite)
    write_run(suite, "A0")
    analyze.analyze_suite(suite, no_bootstrap=True)
    with (suite / "analysis" / "summary.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    row = next(item for item in rows if item["config_id"] == "A0")
    assert row["encoder_completion_mean_ms"] == ""

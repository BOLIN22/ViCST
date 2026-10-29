# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "examples"
    / "online_serving"
    / "disaggregated_encoder"
    / "run_epd_trials.py"
)
BENCH_SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "examples"
    / "online_serving"
    / "disaggregated_encoder"
    / "bench_1vNi_phase_marker_stream.py"
)
SPEC = importlib.util.spec_from_file_location("run_epd_trials", SCRIPT)
assert SPEC is not None
trials = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = trials
SPEC.loader.exec_module(trials)

BENCH_SPEC = importlib.util.spec_from_file_location("bench_1vNi", BENCH_SCRIPT)
assert BENCH_SPEC is not None
bench = importlib.util.module_from_spec(BENCH_SPEC)
assert BENCH_SPEC.loader is not None
sys.modules[BENCH_SPEC.name] = bench
BENCH_SPEC.loader.exec_module(bench)


def successful_request(request_id: str, **overrides):
    data = {
        "request_id": request_id,
        "status": 200,
        "error": None,
        "request_exception": None,
        "stream_completed": True,
        "stream_ttft_ms": 1.0,
        "content_ttft_ms": 2.0,
        "total_latency_ms": 3.0,
        "content_chars": 4,
    }
    data.update(overrides)
    return data


def successful_benchmark():
    return {
        "success": True,
        "formal_media_urls": {
            "video": "file:///video.mp4",
            "images": ["file:///image.jpg"],
        },
        "formal": {
            "video": successful_request("video"),
            "images": [successful_request("image0", content_ttft_ms=6.0)],
        },
    }


def test_experiment_dir_sanitizes_name(tmp_path):
    exp_dir = trials.experiment_dir(tmp_path, "target 2000/540p", "20260606_010203")
    assert exp_dir == tmp_path / "target-2000-540p" / "20260606_010203"


def test_reserved_benchmark_args_are_rejected():
    with pytest.raises(ValueError, match="--output-json"):
        trials.validate_reserved_benchmark_args(["--num-images", "4", "--output-json=x"])


def test_sample_standard_deviation_uses_n_minus_one():
    assert trials.sample_std([1.0]) is None
    assert trials.sample_std([1.0, 3.0]) == 2**0.5


def test_media_urls_are_extracted_from_real_schema():
    rows = trials.formal_requests_from_benchmark("run_01", successful_benchmark())
    assert [row["request_id"] for row in rows] == ["video", "image0"]
    assert [row["request_type"] for row in rows] == ["video", "image"]
    assert [row["media_url"] for row in rows] == [
        "file:///video.mp4",
        "file:///image.jpg",
    ]


def test_media_url_extraction_tolerates_short_image_url_list():
    data = successful_benchmark()
    data["formal_media_urls"]["images"] = []
    rows = trials.formal_requests_from_benchmark("run_01", data)
    assert rows[1]["media_url"] is None


def test_failed_trials_are_excluded_from_summary_metrics():
    rows = [
        {
            "success": True,
            "video_stream_ttft_ms": 1.0,
            "video_content_ttft_ms": 2.0,
            "video_total_latency_ms": 3.0,
            "image_mean_content_ttft_ms": 4.0,
            "image_median_content_ttft_ms": 4.0,
            "image_max_content_ttft_ms": 5.0,
            "image_mean_total_latency_ms": 6.0,
            "image_max_total_latency_ms": 7.0,
        },
        {
            "success": False,
            "video_stream_ttft_ms": 1000.0,
            "video_content_ttft_ms": 1000.0,
            "video_total_latency_ms": 1000.0,
            "image_mean_content_ttft_ms": 1000.0,
            "image_median_content_ttft_ms": 1000.0,
            "image_max_content_ttft_ms": 1000.0,
            "image_mean_total_latency_ms": 1000.0,
            "image_max_total_latency_ms": 1000.0,
        },
    ]
    summary = trials.summarize_run_rows(rows)
    assert summary["video_total_latency_ms"]["successful_count"] == 1
    assert summary["video_total_latency_ms"]["mean"] == 3.0
    assert summary["video_total_latency_ms"]["sample_std"] is None


def test_build_benchmark_command_appends_owned_args(tmp_path):
    paths = trials.make_run_paths(tmp_path / "exp", 1)
    cmd = trials.build_benchmark_command(
        python_executable="python",
        benchmark_script=Path("/bench.py"),
        passthrough_args=["--num-images", "4"],
        paths=paths,
        request_id_prefix="exp-run01",
        proxy_port=10001,
    )
    assert cmd[-8:] == [
        "--marker-dir",
        str(paths.marker_dir),
        "--output-json",
        str(paths.benchmark_json),
        "--request-id-prefix",
        "exp-run01",
        "--proxy-url",
        "http://127.0.0.1:10001",
    ]


def test_validate_benchmark_success_requires_top_level_success():
    data = successful_benchmark()
    data["success"] = False
    assert "top-level" in trials.validate_benchmark_success(data)


@pytest.mark.parametrize(
    "override, expected",
    [
        ({"stream_completed": False}, "success criteria"),
        ({"content_ttft_ms": None}, "success criteria"),
        ({"status": 500}, "success criteria"),
        ({"error": "bad"}, "success criteria"),
        ({"request_exception": "TimeoutError"}, "success criteria"),
    ],
)
def test_validate_benchmark_success_rejects_bad_formal_video(override, expected):
    data = successful_benchmark()
    data["formal"]["video"].update(override)
    assert expected in trials.validate_benchmark_success(data)


def test_validate_benchmark_success_rejects_formal_image_without_content_ttft():
    data = successful_benchmark()
    data["formal"]["images"][0]["content_ttft_ms"] = None
    assert "formal image request 0" in trials.validate_benchmark_success(data)


def test_warmup_success_does_not_require_content_ttft():
    metrics = bench.StreamMetrics(
        "warm",
        None,
        0.0,
        0.0,
        0.1,
        None,
        0.2,
        10.0,
        None,
        20.0,
        200,
        None,
        None,
        True,
        0,
    )
    assert bench.request_succeeded(metrics)
    assert not bench.formal_request_succeeded(metrics)


def args_for_skip_validation(**overrides):
    args = SimpleNamespace(
        post_warmup_settle_s=1.0,
        skip_warmup_image=False,
        skip_warmup_video=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_skip_warmup_video_allows_matching_video_url():
    bench.validate_args_and_media(
        args_for_skip_validation(skip_warmup_video=True),
        ["file:///image.jpg"],
        "file:///same.mp4",
        "file:///warm.jpg",
        "file:///same.mp4",
    )


def test_enabled_warmup_video_rejects_matching_video_url():
    with pytest.raises(ValueError, match="warmup-video-url"):
        bench.validate_args_and_media(
            args_for_skip_validation(),
            ["file:///image.jpg"],
            "file:///same.mp4",
            "file:///warm.jpg",
            "file:///same.mp4",
        )


def test_skip_warmup_image_allows_matching_image_url():
    bench.validate_args_and_media(
        args_for_skip_validation(skip_warmup_image=True),
        ["file:///same.jpg"],
        "file:///formal.mp4",
        "file:///same.jpg",
        "file:///warm.mp4",
    )


def test_enabled_warmup_image_rejects_matching_image_url():
    with pytest.raises(ValueError, match="warmup-image-url"):
        bench.validate_args_and_media(
            args_for_skip_validation(),
            ["file:///same.jpg"],
            "file:///formal.mp4",
            "file:///same.jpg",
            "file:///warm.mp4",
        )


def test_distinct_port_validation():
    trials.validate_distinct_ports({"encoder": 1, "pd": 2, "proxy": 3})
    with pytest.raises(ValueError, match="distinct"):
        trials.validate_distinct_ports({"encoder": 1, "pd": 1, "proxy": 3})


def test_occupied_ports_detects_only_busy_ports(monkeypatch):
    monkeypatch.setattr(trials, "port_accepting", lambda port, timeout_s=1.0: port == 2)
    assert trials.occupied_ports({"encoder": 1, "pd": 2, "proxy": 3}) == {"pd": 2}


def test_prelaunch_occupied_port_is_infrastructure_fatal(tmp_path, monkeypatch):
    paths = trials.make_run_paths(tmp_path / "exp", 1)
    monkeypatch.setattr(trials, "occupied_ports", lambda ports: {"proxy": ports["proxy"]})
    monkeypatch.setattr(trials, "git_metadata", lambda repo_dir: {})
    monkeypatch.setattr(trials, "port_accepting", lambda port: port == 10001)

    metadata, benchmark = trials.run_one_trial(
        run_index=1,
        experiment_name="exp",
        sanitized_experiment_name="exp",
        repo_dir=tmp_path,
        paths=paths,
        launch_script=Path("/launch.sh"),
        benchmark_script=Path("/bench.py"),
        python_executable="python",
        passthrough_args=[],
        startup_timeout_s=1.0,
        shutdown_timeout_s=1.0,
        base_env={"ENCODE_PORT": "19534", "PREFILL_DECODE_PORT": "19535", "PROXY_PORT": "10001"},
    )

    assert benchmark is None
    assert not metadata["success"]
    assert metadata["infrastructure_fatal"]
    assert not metadata["safe_to_continue"]
    assert metadata["prelaunch_port_check"]["occupied"] == {"proxy": 10001}


class FakeProcess:
    def __init__(self, returncode=None):
        self.returncode = returncode
        self.pid = 123
        self.wait_calls = 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.wait_calls += 1
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


def test_shutdown_group_exits_after_sigterm(monkeypatch):
    exists = [True, False]
    signals = []
    monkeypatch.setattr(trials.os, "name", "posix")
    monkeypatch.setattr(trials, "process_group_exists", lambda pgid: exists.pop(0) if exists else False)
    monkeypatch.setattr(trials, "safe_killpg", lambda pgid, sig: (signals.append(sig) or (True, None)))
    monkeypatch.setattr(
        trials, "wait_process_group_gone", lambda pgid, process, timeout_s: True
    )
    monkeypatch.setattr(trials, "wait_ports_closed", lambda ports, timeout_s: (True, {"encoder": False, "pd": False, "proxy": False}))

    complete, info = trials.stop_process_group(
        process=FakeProcess(),
        pgid=123,
        ports={"encoder": 1, "pd": 2, "proxy": 3},
        shutdown_timeout_s=1.0,
    )
    assert complete
    assert info["sent_sigterm"]
    assert not info["sent_sigkill"]
    assert info["process_group_gone"]


def test_shutdown_group_requires_sigkill(monkeypatch):
    monkeypatch.setattr(trials.os, "name", "posix")
    exists = [True, False]
    monkeypatch.setattr(
        trials, "process_group_exists", lambda pgid: exists.pop(0) if exists else False
    )
    calls = []
    monkeypatch.setattr(trials, "safe_killpg", lambda pgid, sig: (calls.append(sig) or (True, None)))
    waits = [False, True]
    monkeypatch.setattr(
        trials,
        "wait_process_group_gone",
        lambda pgid, process, timeout_s: waits.pop(0),
    )
    monkeypatch.setattr(trials, "wait_ports_closed", lambda ports, timeout_s: (True, {"encoder": False, "pd": False, "proxy": False}))

    complete, info = trials.stop_process_group(
        process=FakeProcess(returncode=0),
        pgid=123,
        ports={"encoder": 1, "pd": 2, "proxy": 3},
        shutdown_timeout_s=1.0,
    )
    assert complete
    assert info["sent_sigterm"]
    assert info["sent_sigkill"]


def test_shutdown_handles_launcher_exited_but_group_exists(monkeypatch):
    monkeypatch.setattr(trials.os, "name", "posix")
    exists = [True, False]
    monkeypatch.setattr(
        trials, "process_group_exists", lambda pgid: exists.pop(0) if exists else False
    )
    monkeypatch.setattr(trials, "safe_killpg", lambda pgid, sig: (True, None))
    monkeypatch.setattr(
        trials, "wait_process_group_gone", lambda pgid, process, timeout_s: True
    )
    monkeypatch.setattr(trials, "wait_ports_closed", lambda ports, timeout_s: (True, {"encoder": False, "pd": False, "proxy": False}))

    complete, info = trials.stop_process_group(
        process=FakeProcess(returncode=0),
        pgid=123,
        ports={"encoder": 1, "pd": 2, "proxy": 3},
        shutdown_timeout_s=1.0,
    )
    assert complete
    assert info["process_group_existed_before_shutdown"]
    assert info["sent_sigterm"]


def test_killpg_process_lookup_is_safe(monkeypatch):
    def raise_lookup(pgid, sig):
        raise ProcessLookupError()

    monkeypatch.setattr(trials.os, "killpg", raise_lookup, raising=False)
    assert trials.safe_killpg(123, trials.signal.SIGTERM) == (False, None)


def test_shutdown_incomplete_when_ports_remain_open(monkeypatch):
    monkeypatch.setattr(trials.os, "name", "posix")
    monkeypatch.setattr(trials, "process_group_exists", lambda pgid: False)
    monkeypatch.setattr(trials, "wait_ports_closed", lambda ports, timeout_s: (False, {"encoder": True, "pd": False, "proxy": False}))
    complete, info = trials.stop_process_group(
        process=FakeProcess(returncode=0),
        pgid=123,
        ports={"encoder": 1, "pd": 2, "proxy": 3},
        shutdown_timeout_s=1.0,
    )
    assert not complete
    assert info["process_group_gone"]
    assert not info["ports_closed"]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_real_posix_shutdown_reaps_launcher_without_sigkill(monkeypatch):
    script = textwrap.dedent(
        """
        import signal
        import sys
        import time

        def handle_sigterm(signum, frame):
            sys.exit(0)

        signal.signal(signal.SIGTERM, handle_sigterm)
        while True:
            time.sleep(1)
        """
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pgid = os.getpgid(process.pid)
    monkeypatch.setattr(
        trials,
        "wait_ports_closed",
        lambda ports, timeout_s: (
            True,
            {"encoder": False, "pd": False, "proxy": False},
        ),
    )

    complete, info = trials.stop_process_group(
        process=process,
        pgid=pgid,
        ports={"encoder": 1, "pd": 2, "proxy": 3},
        shutdown_timeout_s=5.0,
    )

    assert complete
    assert info["process_group_gone"]
    assert info["sent_sigterm"]
    assert not info["sent_sigkill"]
    assert process.returncode is not None
    assert info["launcher_returncode"] is not None


def test_incomplete_shutdown_marks_trial_not_safe(tmp_path, monkeypatch):
    paths = trials.make_run_paths(tmp_path / "exp", 1)
    monkeypatch.setattr(trials, "occupied_ports", lambda ports: {})
    monkeypatch.setattr(trials, "git_metadata", lambda repo_dir: {})
    monkeypatch.setattr(trials.os, "getpgid", lambda pid: 456, raising=False)
    monkeypatch.setattr(trials, "poll_readiness", lambda process, ports, timeout_s: (False, {}, "no ready"))
    monkeypatch.setattr(trials, "stop_process_group", lambda process, pgid, ports, shutdown_timeout_s: (False, {"process_group_gone": False, "ports_closed": True}))

    class PopenProcess(FakeProcess):
        pass

    monkeypatch.setattr(
        trials.subprocess,
        "Popen",
        lambda *args, **kwargs: PopenProcess(),
    )

    metadata, _ = trials.run_one_trial(
        run_index=1,
        experiment_name="exp",
        sanitized_experiment_name="exp",
        repo_dir=tmp_path,
        paths=paths,
        launch_script=Path("/launch.sh"),
        benchmark_script=Path("/bench.py"),
        python_executable="python",
        passthrough_args=[],
        startup_timeout_s=1.0,
        shutdown_timeout_s=1.0,
        base_env={"ENCODE_PORT": "19534", "PREFILL_DECODE_PORT": "19535", "PROXY_PORT": "10001"},
    )
    assert not metadata["safe_to_continue"]
    assert metadata["infrastructure_fatal"]


def test_outer_loop_stops_after_not_safe(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(trials, "validate_startup_inputs", lambda args, env: None)
    monkeypatch.setattr(trials, "timestamp", lambda: "20260606_010203")
    monkeypatch.setattr(trials, "git_metadata", lambda repo_dir: {})

    def fake_run_one_trial(**kwargs):
        calls.append(kwargs["run_index"])
        return (
            {
                "success": False,
                "safe_to_continue": False,
                "failure_reason": "occupied",
            },
            None,
        )

    monkeypatch.setattr(trials, "run_one_trial", fake_run_one_trial)
    rc = trials.main(
        [
            "--runs",
            "3",
            "--experiment-name",
            "exp",
            "--output-root",
            str(tmp_path),
            "--launch-script",
            str(SCRIPT),
            "--benchmark-script",
            str(BENCH_SCRIPT),
        ]
    )
    assert rc == 1
    assert calls == [1]

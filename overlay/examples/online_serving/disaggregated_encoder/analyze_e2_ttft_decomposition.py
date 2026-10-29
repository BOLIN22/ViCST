#!/usr/bin/env python3
"""Strict analyzer for the E2 TTFT-decomposition experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from run_e2_ttft_decomposition import (
    CONFIG_ENV,
    CONFIG_ORDER,
    CONTROLLED_KEYS,
    EXPECTED_DATA_ROOT_TEXT,
    EXPECTED_MODEL,
    PILOT_ORDER,
)


class AnalysisError(RuntimeError):
    pass


PAIRINGS = (("A0", "A1"), ("A1", "A5"), ("A0", "A5"))
PAIRWISE_METRICS = (
    "mean_image_content_ttft_ms",
    "median_image_content_ttft_ms",
    "max_image_content_ttft_ms",
    "mean_encoder_scheduler_wait_ms",
    "median_encoder_scheduler_wait_ms",
    "max_encoder_scheduler_wait_ms",
    "mean_pd_scheduler_wait_ms",
    "median_pd_scheduler_wait_ms",
    "max_pd_scheduler_wait_ms",
    "mean_encoder_pre_scheduler_wait_ms",
    "mean_encoder_visual_batch_wall_ms",
    "mean_state_publish_ms",
    "mean_encoder_ec_ready_to_response_ms",
    "mean_encoder_response_to_pd_submit_ms",
    "mean_encoder_to_pd_handoff_ms",
    "mean_pd_scheduled_to_first_content_residual_ms",
    "mean_client_to_proxy_ms",
    "mean_encoder_frontend_ms",
    "mean_pd_frontend_ms",
)

def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AnalysisError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AnalysisError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def prefixed_json(path: Path, prefix: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        pos = line.find(prefix)
        if pos < 0:
            continue
        raw = line[pos + len(prefix) :].strip()
        try:
            event = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AnalysisError(f"invalid {prefix.strip()} JSON {path}:{line_no}: {exc}")
        if not isinstance(event, dict):
            raise AnalysisError(f"non-object event {path}:{line_no}")
        event["_source"] = str(path)
        event["_line"] = line_no
        events.append(event)
    return events


def only_log(run_dir: Path, role: str) -> Path:
    matches = sorted((run_dir / "logs").glob(f"{role}_*.log"))
    if len(matches) != 1:
        raise AnalysisError(
            f"{run_dir}: expected exactly one {role} log, found {len(matches)}"
        )
    return matches[0]


def phase_marker_events(run_dir: Path) -> list[dict[str, Any]]:
    marker_dir = run_dir / "phase_markers"
    if not marker_dir.is_dir():
        raise AnalysisError(f"{run_dir}: phase marker directory missing")
    events: list[dict[str, Any]] = []
    for path in sorted(marker_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        event = read_json(path)
        event["_source"] = str(path)
        events.append(event)
    if not events:
        raise AnalysisError(f"{run_dir}: no phase marker events")
    return events


def exactly_one(items: Iterable[dict[str, Any]], description: str) -> dict[str, Any]:
    values = list(items)
    if len(values) != 1:
        raise AnalysisError(f"{description}: expected exactly one event, found {len(values)}")
    return values[0]


def event_is(event: dict[str, Any], name: str) -> bool:
    return event.get("event") == name


def as_float(value: Any, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisError(f"{description}: expected numeric value, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise AnalysisError(f"{description}: non-finite value {result}")
    return result


def duration_ms(start: float, end: float, description: str) -> float:
    result = (end - start) * 1000.0
    if result < 0.0:
        raise AnalysisError(f"{description}: negative duration {result:.6f} ms")
    return result


def external_to_internal(
    events: list[dict[str, Any]], external_id: str, role: str
) -> str:
    mapping = exactly_one(
        [
            event
            for event in events
            if event_is(event, "async_llm_add_request_end")
            and event.get("external_request_id") == external_id
        ],
        description=f"{role} mapping for external request {external_id}",
    )
    internal = mapping.get("request_id")
    if not isinstance(internal, str) or not internal:
        raise AnalysisError(f"{role} mapping for {external_id} has invalid internal ID")
    return internal


def validate_manifest(
    manifest: dict[str, Any], *, expected_mode: str
) -> list[dict[str, Any]]:
    if expected_mode not in {"formal", "pilot"}:
        raise ValueError(f"unsupported analysis mode {expected_mode!r}")
    expected_order = CONFIG_ORDER if expected_mode == "formal" else PILOT_ORDER
    expected_blocks = len(expected_order)
    expected_runs_per_config = 10 if expected_mode == "formal" else 1
    expected_cell_count = expected_blocks * 3
    if manifest.get("mode") != expected_mode:
        raise AnalysisError(
            f"suite mode {manifest.get('mode')!r} does not match {expected_mode!r}"
        )
    if manifest.get("status") != "complete":
        raise AnalysisError(f"suite status is not complete: {manifest.get('status')!r}")
    if manifest.get("required_blocks") != expected_blocks:
        raise AnalysisError(
            f"{expected_mode} suite must declare exactly {expected_blocks} required blocks"
        )
    if manifest.get("required_configs") != ["A0", "A1", "A5"]:
        raise AnalysisError("suite required_configs must be A0/A1/A5")
    if manifest.get("balanced_order") != [list(order) for order in expected_order]:
        raise AnalysisError(f"suite does not use the prescribed {expected_mode} order")
    sources = manifest.get("sources")
    required_sources = {
        "runner",
        "analyzer",
        "trial_orchestrator",
        "launcher",
        "benchmark",
        "ablation_configs",
    }
    if not isinstance(sources, dict) or set(sources) != required_sources:
        raise AnalysisError("suite source provenance is incomplete")
    for name, source in sources.items():
        if (
            not isinstance(source, dict)
            or not isinstance(source.get("path"), str)
            or len(str(source.get("sha256", ""))) != 64
        ):
            raise AnalysisError(f"suite source provenance is invalid for {name}")
    cells = manifest.get("cells")
    if not isinstance(cells, list):
        raise AnalysisError("manifest cells must be a list")
    keys = []
    for cell in cells:
        if not isinstance(cell, dict):
            raise AnalysisError("manifest contains a non-object cell")
        key = (
            cell.get("block_index"),
            cell.get("config_id"),
            cell.get("within_block_order"),
        )
        keys.append(key)
        if cell.get("status") != "complete" or cell.get("returncode") != 0:
            raise AnalysisError(f"incomplete cell {key}")
        if cell.get("cleanup_verified") is not True:
            raise AnalysisError(f"cleanup not verified for cell {key}")
        for timestamp_key in ("start_time", "end_time"):
            if not isinstance(cell.get(timestamp_key), str) or not cell[timestamp_key]:
                raise AnalysisError(f"cell {key} is missing {timestamp_key}")
        git = cell.get("git")
        if not isinstance(git, dict) or not git.get("commit"):
            raise AnalysisError(f"cell {key} is missing Git commit provenance")
        if "status_porcelain" not in git:
            raise AnalysisError(f"cell {key} is missing Git status provenance")
        config_id = cell.get("config_id")
        if config_id not in CONFIG_ENV:
            raise AnalysisError(f"unknown configuration in cell {key}")
        env = cell.get("controlled_environment", {})
        for env_key in CONTROLLED_KEYS:
            expected = CONFIG_ENV[config_id][env_key]
            if str(env.get(env_key)) != expected:
                raise AnalysisError(
                    f"cell {key} has {env_key}={env.get(env_key)!r}; expected {expected!r}"
                )
    if len(keys) != expected_cell_count or len(set(keys)) != expected_cell_count:
        raise AnalysisError(
            f"suite must contain exactly {expected_cell_count} unique cells"
        )
    for block_index, block_order in enumerate(expected_order, 1):
        block_cells = sorted(
            (cell for cell in cells if cell["block_index"] == block_index),
            key=lambda cell: cell["within_block_order"],
        )
        actual = tuple(cell["config_id"] for cell in block_cells)
        if actual != block_order:
            raise AnalysisError(
                f"block {block_index} order {actual} does not match {block_order}"
            )
    counts = Counter(cell["config_id"] for cell in cells)
    expected_counts = Counter(
        {config_id: expected_runs_per_config for config_id in ("A0", "A1", "A5")}
    )
    if counts != expected_counts:
        raise AnalysisError(
            f"expected {expected_runs_per_config} runs/config, got {dict(counts)}"
        )
    return cells


def validate_run_metadata(
    run_dir: Path,
    metadata: dict[str, Any],
    config_id: str,
    expected_hostname: str,
) -> None:
    if metadata.get("success") is not True or metadata.get("benchmark_exit_status") != 0:
        raise AnalysisError(f"{run_dir}: run metadata is incomplete or failed")
    prelaunch = metadata.get("prelaunch_port_check", {})
    if prelaunch.get("all_free") is not True or prelaunch.get("occupied"):
        raise AnalysisError(f"{run_dir}: pre-launch ports were not verified free")
    shutdown = metadata.get("shutdown", {})
    if not shutdown.get("process_group_gone") or not shutdown.get("ports_closed"):
        raise AnalysisError(f"{run_dir}: owned process group or ports were not cleaned")
    if metadata.get("hostname") != expected_hostname:
        raise AnalysisError(
            f"{run_dir}: hostname {metadata.get('hostname')!r} differs from "
            f"suite host {expected_hostname!r}; cross-process timestamps are unsafe"
        )
    env = metadata.get("environment", {})
    for key in CONTROLLED_KEYS:
        expected = CONFIG_ENV[config_id][key]
        if str(env.get(key)) != expected:
            raise AnalysisError(
                f"{run_dir}: wrong {config_id} environment {key}={env.get(key)!r}, "
                f"expected {expected!r}"
            )


def formal_images(
    benchmark: dict[str, Any], run_dir: Path,
    data_root_text: str = EXPECTED_DATA_ROOT_TEXT,
) -> list[dict[str, Any]]:
    if benchmark.get("success") is not True:
        raise AnalysisError(f"{run_dir}: benchmark success is not true")
    args = benchmark.get("args", {})
    expected_args = {
        "num_images": 4,
        "image_start_index": 0,
        "image_indices": None,
        "image_url": None,
        "image_pattern": "test_{idx}.jpg",
        "trigger_event": "video_pre_encoder_ready",
        "post_marker_delay_ms": 0.0,
        "image_send_interval_ms": 0.0,
        "post_warmup_settle_s": 1.0,
        "skip_warmup_image": False,
        "skip_warmup_video": False,
        "image_payload_file": None,
        "video_payload_file": None,
        "max_tokens": 32,
        "model": EXPECTED_MODEL,
    }
    for key, expected in expected_args.items():
        if args.get(key) != expected:
            raise AnalysisError(
                f"{run_dir}: benchmark arg {key}={args.get(key)!r}, expected {expected!r}"
            )
    if benchmark.get("experiment_semantics") != "runtime-warm, workload-media-cold":
        raise AnalysisError(f"{run_dir}: unexpected benchmark warmup semantics")
    expected_image_dir = f"{data_root_text}/mixed/images"
    if str(args.get("image_dir")).replace("\\", "/") != expected_image_dir:
        raise AnalysisError(f"{run_dir}: unexpected image directory")
    images = benchmark.get("formal", {}).get("images")
    if not isinstance(images, list) or len(images) != 4:
        raise AnalysisError(f"{run_dir}: expected exactly four formal images")
    ids = [image.get("request_id") for image in images if isinstance(image, dict)]
    if len(ids) != 4 or any(not isinstance(value, str) or not value for value in ids):
        raise AnalysisError(f"{run_dir}: formal image request IDs are invalid")
    if len(set(ids)) != 4:
        raise AnalysisError(f"{run_dir}: duplicate formal image request ID")
    urls = benchmark.get("formal_media_urls", {}).get("images")
    expected_urls = [
        f"file://{data_root_text}/mixed/images/test_{idx}.jpg"
        for idx in range(4)
    ]
    if not isinstance(urls, list) or len(urls) != 4:
        raise AnalysisError(f"{run_dir}: formal image URLs missing")
    for url, expected_url in zip(urls, expected_urls):
        if str(url).replace("\\", "/") != expected_url:
            raise AnalysisError(f"{run_dir}: unexpected image URL {url!r}")
    video_url = benchmark.get("formal_media_urls", {}).get("video")
    expected_video_url = (
        f"file://{data_root_text}/mixed/videos/resolution_sweep/test3_540p.mp4"
    )
    if str(video_url).replace("\\", "/") != expected_video_url:
        raise AnalysisError(f"{run_dir}: unexpected formal video URL {video_url!r}")
    warmup_urls = benchmark.get("warmup_urls", {})
    if warmup_urls != {
        "image": f"file://{data_root_text}/mixed/images/warmup.jpg",
        "video": f"file://{data_root_text}/mixed/videos/test0.mp4",
    }:
        raise AnalysisError(f"{run_dir}: unexpected warmup media URLs")
    return images


def parse_image_row(
    *,
    block_index: int,
    config_id: str,
    within_block_order: int,
    ordinal: int,
    image: dict[str, Any],
    proxy_events: list[dict[str, Any]],
    encoder_events: list[dict[str, Any]],
    pd_events: list[dict[str, Any]],
    marker_events: list[dict[str, Any]],
    run_dir: Path,
) -> dict[str, Any]:
    parent_id = image["request_id"]
    content_ttft_ms = as_float(
        image.get("content_ttft_ms"), f"{parent_id} content_ttft_ms"
    )
    send_perf = as_float(image.get("send_perf"), f"{parent_id} send_perf")

    proxy_receive = exactly_one(
        [
            event
            for event in proxy_events
            if event_is(event, "proxy_receive_time")
            and event.get("request_id") == parent_id
        ],
        description=f"{parent_id} proxy_receive_time",
    )
    encoder_submit = exactly_one(
        [
            event
            for event in proxy_events
            if event_is(event, "encoder_submit_time")
            and event.get("request_id") == parent_id
            and event.get("item_modality") == "image"
        ],
        description=f"{parent_id} encoder_submit_time",
    )
    child_id = encoder_submit.get("child_request_id")
    if not isinstance(child_id, str) or not child_id.startswith(f"{parent_id}:"):
        raise AnalysisError(f"{parent_id}: invalid encoder child ID {child_id!r}")
    encoder_response = exactly_one(
        [
            event
            for event in proxy_events
            if event_is(event, "encoder_response_time")
            and event.get("request_id") == parent_id
            and event.get("child_request_id") == child_id
        ],
        description=f"{parent_id} encoder_response_time",
    )
    pd_submit = exactly_one(
        [
            event
            for event in proxy_events
            if event_is(event, "pd_submit_time")
            and event.get("request_id") == parent_id
        ],
        description=f"{parent_id} pd_submit_time",
    )
    first_content = exactly_one(
        [
            event
            for event in proxy_events
            if event_is(event, "first_content_time")
            and event.get("request_id") == parent_id
        ],
        description=f"{parent_id} first_content_time",
    )

    encoder_external_id = f"chatcmpl-{child_id}"
    encoder_internal_id = external_to_internal(
        encoder_events, encoder_external_id, "encoder"
    )
    pd_external_id = f"chatcmpl-{parent_id}"
    pd_internal_id = external_to_internal(pd_events, pd_external_id, "pd")

    encoder_enter = exactly_one(
        [
            event
            for event in encoder_events
            if event_is(event, "e_request_enter_scheduler_after_ready")
            and event.get("request_id") == encoder_internal_id
        ],
        description=f"{parent_id} encoder scheduler enter",
    )
    encoder_scheduled = exactly_one(
        [
            event
            for event in encoder_events
            if event_is(event, "e_request_scheduled_after_scheduler_queue_wait")
            and event.get("request_id") == encoder_internal_id
        ],
        description=f"{parent_id} encoder scheduler wait",
    )
    encoder_wait_ms = as_float(
        encoder_scheduled.get("scheduler_queue_wait_ms"),
        f"{parent_id} encoder_scheduler_wait_ms",
    )
    encoder_pre_wait_ms = as_float(
        encoder_enter.get("pre_scheduler_wait_ms"),
        f"{parent_id} encoder_pre_scheduler_wait_ms",
    )

    visual_starts = [
        event
        for event in encoder_events
        if event_is(event, "e_mm_encoder_batch_start")
        and encoder_internal_id in (event.get("request_ids") or [])
    ]
    visual_ends = [
        event
        for event in encoder_events
        if event_is(event, "e_mm_encoder_batch_end")
        and encoder_internal_id in (event.get("request_ids") or [])
    ]
    visual_start = exactly_one(visual_starts, f"{parent_id} visual batch start")
    visual_end = exactly_one(visual_ends, f"{parent_id} visual batch end")
    start_ids = visual_start.get("request_ids")
    end_ids = visual_end.get("request_ids")
    if not isinstance(start_ids, list) or start_ids != end_ids:
        raise AnalysisError(f"{parent_id}: visual batch IDs differ between start/end")
    visual_wall_ms = as_float(
        visual_end.get("elapsed_ms"), f"{parent_id} visual batch elapsed_ms"
    )

    ec_save_end = exactly_one(
        [
            event
            for event in encoder_events
            if event_is(event, "e_ec_save_end")
            and event.get("request_id") == encoder_internal_id
        ],
        description=f"{parent_id} EC save end",
    )
    ec_save_end_marker = exactly_one(
        [
            event
            for event in marker_events
            if event_is(event, "image_ec_save_end")
            and event.get("request_id") == encoder_internal_id
        ],
        description=f"{parent_id} image_ec_save_end phase marker",
    )
    pd_enter = exactly_one(
        [
            event
            for event in pd_events
            if event_is(event, "pd_request_enter_scheduler_after_ready")
            and event.get("request_id") == pd_internal_id
        ],
        description=f"{parent_id} PD scheduler enter",
    )
    pd_scheduled = exactly_one(
        [
            event
            for event in pd_events
            if event_is(event, "pd_request_scheduled_after_scheduler_queue_wait")
            and event.get("request_id") == pd_internal_id
        ],
        description=f"{parent_id} PD scheduler wait",
    )
    pd_wait_ms = as_float(
        pd_scheduled.get("scheduler_queue_wait_ms"),
        f"{parent_id} pd_scheduler_wait_ms",
    )

    proxy_receive_ts = as_float(proxy_receive.get("ts"), "proxy receive ts")
    encoder_submit_ts = as_float(encoder_submit.get("ts"), "encoder submit ts")
    encoder_scheduler_add_ts = as_float(
        encoder_enter.get("scheduler_add_ts"), "encoder scheduler add ts"
    )
    visual_end_ts = as_float(visual_end.get("ts"), "visual end ts")
    ec_ready_ts = as_float(ec_save_end_marker.get("ts"), "EC ready marker ts")
    encoder_response_ts = as_float(encoder_response.get("ts"), "encoder response ts")
    pd_submit_ts = as_float(pd_submit.get("ts"), "PD submit ts")
    pd_scheduler_add_ts = as_float(
        pd_enter.get("scheduler_add_ts"), "PD scheduler add ts"
    )
    pd_scheduled_ts = as_float(pd_scheduled.get("scheduled_ts"), "PD scheduled ts")
    first_content_ts = as_float(first_content.get("ts"), "proxy first content ts")

    return {
        "block_index": block_index,
        "config_id": config_id,
        "within_block_order": within_block_order,
        "image_ordinal": ordinal,
        "run_dir": str(run_dir),
        "parent_request_id": parent_id,
        "encoder_child_request_id": child_id,
        "encoder_external_request_id": encoder_external_id,
        "encoder_internal_request_id": encoder_internal_id,
        "pd_external_request_id": pd_external_id,
        "pd_internal_request_id": pd_internal_id,
        "encoder_cache_key": ec_save_end.get("cache_key"),
        "content_ttft_ms": content_ttft_ms,
        "encoder_scheduler_wait_ms": encoder_wait_ms,
        "encoder_pre_scheduler_wait_ms": encoder_pre_wait_ms,
        "encoder_visual_batch_wall_ms": visual_wall_ms,
        "visual_batch_shared": len(start_ids) > 1,
        "visual_batch_size": len(start_ids),
        "visual_batch_request_ids": json.dumps(start_ids, separators=(",", ":")),
        "state_publish_ms": duration_ms(
            visual_end_ts, ec_ready_ts, f"{parent_id} state_publish"
        ),
        "encoder_ec_ready_to_response_ms": duration_ms(
            ec_ready_ts, encoder_response_ts, f"{parent_id} EC ready to response"
        ),
        "encoder_response_to_pd_submit_ms": duration_ms(
            encoder_response_ts, pd_submit_ts, f"{parent_id} response to PD submit"
        ),
        "encoder_to_pd_handoff_ms": duration_ms(
            ec_ready_ts, pd_submit_ts, f"{parent_id} encoder to PD handoff"
        ),
        "pd_scheduler_wait_ms": pd_wait_ms,
        "pd_scheduled_to_first_content_residual_ms": duration_ms(
            pd_scheduled_ts,
            first_content_ts,
            f"{parent_id} PD scheduled to first content",
        ),
        "client_to_proxy_ms": duration_ms(
            send_perf, proxy_receive_ts, f"{parent_id} client to proxy"
        ),
        "encoder_frontend_ms": duration_ms(
            encoder_submit_ts,
            encoder_scheduler_add_ts,
            f"{parent_id} encoder frontend",
        ),
        "pd_frontend_ms": duration_ms(
            pd_submit_ts, pd_scheduler_add_ts, f"{parent_id} PD frontend"
        ),
    }


def summarize_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != 4:
        raise AnalysisError("run summary requires exactly four image rows")
    first = rows[0]
    result: dict[str, Any] = {
        "block_index": first["block_index"],
        "config_id": first["config_id"],
        "within_block_order": first["within_block_order"],
        "run_dir": first["run_dir"],
        "image_count": 4,
    }
    sources = {
        "image_content_ttft_ms": "content_ttft_ms",
        "encoder_scheduler_wait_ms": "encoder_scheduler_wait_ms",
        "pd_scheduler_wait_ms": "pd_scheduler_wait_ms",
    }
    for output_name, source_name in sources.items():
        values = [float(row[source_name]) for row in rows]
        result[f"mean_{output_name}"] = statistics.mean(values)
        result[f"median_{output_name}"] = statistics.median(values)
        result[f"max_{output_name}"] = max(values)
    for source_name in (
        "encoder_pre_scheduler_wait_ms",
        "encoder_visual_batch_wall_ms",
        "state_publish_ms",
        "encoder_ec_ready_to_response_ms",
        "encoder_response_to_pd_submit_ms",
        "encoder_to_pd_handoff_ms",
        "pd_scheduled_to_first_content_residual_ms",
        "client_to_proxy_ms",
        "encoder_frontend_ms",
        "pd_frontend_ms",
    ):
        result[f"mean_{source_name}"] = statistics.mean(
            float(row[source_name]) for row in rows
        )
    result["shared_visual_batch_count"] = sum(
        bool(row["visual_batch_shared"]) for row in rows
    )
    return result


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_ci(
    values: list[float], *, samples: int, rng: random.Random
) -> list[float]:
    estimates = []
    for _ in range(samples):
        picked = [values[rng.randrange(len(values))] for _ in values]
        estimates.append(statistics.mean(picked))
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def pairwise_summary(
    run_rows: list[dict[str, Any]], *, bootstrap_samples: int, bootstrap_seed: int
) -> dict[str, Any]:
    by_key = {(row["block_index"], row["config_id"]): row for row in run_rows}
    result: dict[str, Any] = {}
    for pair_index, (baseline, treatment) in enumerate(PAIRINGS):
        comparison = f"{baseline}_vs_{treatment}"
        metrics: dict[str, Any] = {}
        for metric_index, metric in enumerate(PAIRWISE_METRICS):
            baseline_values = [by_key[(block, baseline)][metric] for block in range(1, 11)]
            treatment_values = [by_key[(block, treatment)][metric] for block in range(1, 11)]
            differences = [
                float(left) - float(right)
                for left, right in zip(baseline_values, treatment_values)
            ]
            rng = random.Random(bootstrap_seed + pair_index * 1000 + metric_index)
            baseline_mean = statistics.mean(baseline_values)
            treatment_mean = statistics.mean(treatment_values)
            metrics[metric] = {
                "baseline_mean": baseline_mean,
                "treatment_mean": treatment_mean,
                "paired_reduction_by_block": differences,
                "mean_paired_reduction": statistics.mean(differences),
                "median_paired_reduction": statistics.median(differences),
                "mean_reduction_percent": (
                    statistics.mean(differences) / baseline_mean * 100.0
                    if baseline_mean != 0
                    else None
                ),
                "paired_reduction_ci95": bootstrap_ci(
                    differences, samples=bootstrap_samples, rng=rng
                ),
            }
        result[comparison] = {
            "baseline": baseline,
            "treatment": treatment,
            "primary": comparison == "A1_vs_A5",
            "paired_blocks": 10,
            "metrics": metrics,
        }

    ttft_diffs = [
        by_key[(block, "A1")]["mean_image_content_ttft_ms"]
        - by_key[(block, "A5")]["mean_image_content_ttft_ms"]
        for block in range(1, 11)
    ]
    wait_diffs = [
        by_key[(block, "A1")]["mean_encoder_scheduler_wait_ms"]
        - by_key[(block, "A5")]["mean_encoder_scheduler_wait_ms"]
        for block in range(1, 11)
    ]
    denominator = statistics.mean(ttft_diffs)
    share = statistics.mean(wait_diffs) / denominator if abs(denominator) > 1e-12 else None
    rng = random.Random(bootstrap_seed + 9000)
    shares: list[float] = []
    for _ in range(bootstrap_samples):
        indices = [rng.randrange(10) for _ in range(10)]
        sampled_denominator = statistics.mean(ttft_diffs[index] for index in indices)
        if abs(sampled_denominator) > 1e-12:
            shares.append(
                statistics.mean(wait_diffs[index] for index in indices)
                / sampled_denominator
            )
    result["A1_vs_A5"]["descriptive_wait_reduction_share"] = {
        "value": share,
        "ci95": (
            [percentile(shares, 0.025), percentile(shares, 0.975)]
            if shares
            else None
        ),
        "definition": "mean(A1 encoder wait - A5 encoder wait) / mean(A1 TTFT - A5 TTFT)",
        "interpretation": "descriptive accounting only; not formal causal mediation",
    }
    return result


def configuration_summary(run_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for config_id in ("A0", "A1", "A5"):
        config_rows = [row for row in run_rows if row["config_id"] == config_id]
        if len(config_rows) != 10:
            raise AnalysisError(
                f"{config_id}: expected 10 run summaries, found {len(config_rows)}"
            )
        metrics: dict[str, Any] = {}
        numeric_fields = [
            key
            for key, value in config_rows[0].items()
            if key.startswith(("mean_", "median_", "max_"))
            and isinstance(value, (int, float))
        ]
        for field in numeric_fields:
            values = [float(row[field]) for row in config_rows]
            metrics[field] = {
                "run_values": values,
                "mean_across_runs": statistics.mean(values),
                "median_across_runs": statistics.median(values),
                "min_across_runs": min(values),
                "max_across_runs": max(values),
            }
        summary[config_id] = {"run_count": 10, "metrics": metrics}
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_suite_images(
    suite_dir: Path, *, expected_mode: str
) -> tuple[dict[str, Any], list[dict[str, Any]], list[list[dict[str, Any]]]]:
    manifest_path = suite_dir / "e2_suite_manifest.json"
    manifest = read_json(manifest_path)
    cells = validate_manifest(manifest, expected_mode=expected_mode)
    # Resolve media expectations from captured provenance, not this machine.
    workload = manifest.get("workload", {})
    data_root_text = workload.get("data_root")
    if data_root_text is None and workload.get("images"):
        data_root_text = str(PurePosixPath(
            str(workload["images"][0]).replace("\\", "/")
        ).parents[2])
    if data_root_text is None:
        # Compatibility with synthetic fixtures and older minimal manifests.
        data_root_text = EXPECTED_DATA_ROOT_TEXT
    if not isinstance(data_root_text, str) or not data_root_text:
        raise AnalysisError("suite data root is invalid")
    data_root_text = data_root_text.replace("\\", "/").rstrip("/")
    expected_hostname = manifest.get("hostname")
    if not isinstance(expected_hostname, str) or not expected_hostname:
        raise AnalysisError("suite hostname is missing")
    per_image: list[dict[str, Any]] = []
    run_image_rows: list[list[dict[str, Any]]] = []
    for cell in sorted(
        cells, key=lambda item: (item["block_index"], item["within_block_order"])
    ):
        run_dir = Path(cell["run_dir"])
        metadata = read_json(run_dir / "metadata.json")
        config_id = cell["config_id"]
        validate_run_metadata(run_dir, metadata, config_id, expected_hostname)
        benchmark = read_json(run_dir / "results" / "benchmark.json")
        images = formal_images(benchmark, run_dir, data_root_text)
        proxy_events = prefixed_json(only_log(run_dir, "proxy"), "EPD_TRACE ")
        encoder_events = prefixed_json(
            only_log(run_dir, "encoder"), "VLLM_DEEP_TRACE "
        )
        pd_events = prefixed_json(only_log(run_dir, "pd"), "VLLM_DEEP_TRACE ")
        marker_events = phase_marker_events(run_dir)
        rows = [
            parse_image_row(
                block_index=cell["block_index"],
                config_id=config_id,
                within_block_order=cell["within_block_order"],
                ordinal=ordinal,
                image=image,
                proxy_events=proxy_events,
                encoder_events=encoder_events,
                pd_events=pd_events,
                marker_events=marker_events,
                run_dir=run_dir,
            )
            for ordinal, image in enumerate(images)
        ]
        per_image.extend(rows)
        run_image_rows.append(rows)
    return manifest, per_image, run_image_rows


def analyze_pilot_suite(suite_dir: Path) -> dict[str, Any]:
    _, per_image, run_image_rows = parse_suite_images(
        suite_dir, expected_mode="pilot"
    )
    counts = Counter(row["config_id"] for row in per_image)
    if len(per_image) != 12 or len(run_image_rows) != 3:
        raise AnalysisError(
            f"pilot requires 12 image rows and 3 cells, got "
            f"{len(per_image)} and {len(run_image_rows)}"
        )
    if counts != Counter({"A0": 4, "A1": 4, "A5": 4}):
        raise AnalysisError(f"pilot requires four images/config, got {dict(counts)}")

    analysis_dir = suite_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    report = {
        "schema_version": 1,
        "mode": "pilot",
        "suite_dir": str(suite_dir),
        "validation": {
            "status": "passed",
            "cells": len(run_image_rows),
            "images": len(per_image),
            "images_per_config": dict(counts),
            "fail_closed": True,
        },
        "validated": [
            "benchmark/proxy/encoder/PD request-ID joins",
            "encoder and PD scheduler events",
            "visual batch membership and shared-batch metadata",
            "image EC-ready phase marker",
            "proxy receive/submit/response/first-content boundaries",
            "all derived durations are nonnegative",
        ],
        "formal_statistics_produced": False,
    }
    write_json(analysis_dir / "e2_pilot_validation_report.json", report)
    return report


def analyze_suite(
    suite_dir: Path, *, bootstrap_samples: int = 10000, bootstrap_seed: int = 0
) -> dict[str, Any]:
    _, per_image, run_image_rows = parse_suite_images(
        suite_dir, expected_mode="formal"
    )
    run_summaries = [summarize_run(rows) for rows in run_image_rows]

    if len(per_image) != 120 or len(run_summaries) != 30:
        raise AnalysisError(
            f"expected 120 image rows and 30 run rows, got "
            f"{len(per_image)} and {len(run_summaries)}"
        )
    pairwise = pairwise_summary(
        run_summaries,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    config_summary = configuration_summary(run_summaries)
    analysis_dir = suite_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    write_csv(analysis_dir / "e2_per_image.csv", per_image)
    write_csv(analysis_dir / "e2_run_summary.csv", run_summaries)
    write_json(
        analysis_dir / "e2_pairwise_summary.json",
        {"configuration_summary": config_summary, "comparisons": pairwise},
    )
    report = {
        "schema_version": 1,
        "suite_dir": str(suite_dir),
        "validation": {
            "status": "passed",
            "runs": len(run_summaries),
            "images": len(per_image),
            "runs_per_config": dict(Counter(row["config_id"] for row in run_summaries)),
            "fail_closed": True,
        },
        "bootstrap": {
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
            "unit": "paired block/run",
        },
        "metric_definitions": {
            "encoder_scheduler_wait_ms": "scheduler-local computed queue duration",
            "encoder_visual_batch_wall_ms": "shared host wall interval; not per-image GPU execution",
            "state_publish_ms": "encoder EC-save end minus visual-batch end",
            "encoder_to_pd_handoff_ms": "proxy PD submit minus encoder EC-save end",
            "pd_scheduled_to_first_content_residual_ms": (
                "PD scheduler selection to proxy first content; includes EC loading, "
                "model/prefill work, token production, serialization, and transport"
            ),
        },
        "limitations": [
            "No true per-request PD model-prefill start/end timestamps exist.",
            "Visual batch intervals are shared when multiple images are batched.",
            "Cross-process perf_counter subtraction is valid only for this single-host run.",
            "The wait-reduction share is descriptive accounting, not causal mediation.",
        ],
        "configuration_summary": config_summary,
        "pairwise": pairwise,
    }
    write_json(analysis_dir / "e2_analysis_report.json", report)
    return report


def synthetic_event(event: str, ts: float, **fields: Any) -> dict[str, Any]:
    return {"event": event, "ts": ts, **fields}


def write_prefixed(path: Path, prefix: str, events: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(prefix + json.dumps(event, separators=(",", ":")) for event in events)
        + "\n",
        encoding="utf-8",
    )


def build_synthetic_suite(root: Path, *, mode: str = "formal") -> Path:
    if mode not in {"formal", "pilot"}:
        raise ValueError(f"unsupported synthetic suite mode {mode!r}")
    execution_order = CONFIG_ORDER if mode == "formal" else PILOT_ORDER
    suite = root / "suite"
    suite.mkdir()
    cells = []
    ttft_by_config = {"A0": 1500.0, "A1": 1200.0, "A5": 800.0}
    wait_by_config = {"A0": 500.0, "A1": 450.0, "A5": 100.0}
    for block_index, order in enumerate(execution_order, 1):
        for within_order, config_id in enumerate(order, 1):
            run_dir = suite / f"b{block_index:02d}_{config_id}" / "run_01"
            logs = run_dir / "logs"
            results = run_dir / "results"
            markers = run_dir / "phase_markers"
            logs.mkdir(parents=True)
            results.mkdir()
            markers.mkdir()
            base = 1000.0 + block_index * 10 + within_order
            image_metrics = []
            proxy_events: list[dict[str, Any]] = []
            encoder_events: list[dict[str, Any]] = []
            pd_events: list[dict[str, Any]] = []
            encoder_ids: list[str] = []
            parent_ids: list[str] = []
            for ordinal in range(4):
                parent = f"e2-b{block_index:02d}-{config_id}-image{ordinal}"
                child = f"{parent}:0:abc{ordinal:03d}"
                encoder_external = f"chatcmpl-{child}"
                encoder_internal = f"{encoder_external}-dead{ordinal:04d}"
                pd_external = f"chatcmpl-{parent}"
                pd_internal = f"{pd_external}-cafe{ordinal:04d}"
                encoder_ids.append(encoder_internal)
                parent_ids.append(parent)
                image_metrics.append(
                    {
                        "request_id": parent,
                        "send_ts": base,
                        "send_perf": base,
                        "first_stream_ts": base + 0.01,
                        "first_content_ts": base + ttft_by_config[config_id] / 1000,
                        "done_ts": base + 2,
                        "stream_ttft_ms": ttft_by_config[config_id],
                        "content_ttft_ms": ttft_by_config[config_id] + ordinal,
                        "total_latency_ms": 2000,
                        "status": 200,
                        "error": None,
                        "request_exception": None,
                        "stream_completed": True,
                        "content_chars": 10,
                    }
                )
                proxy_events.extend(
                    [
                        synthetic_event("proxy_receive_time", base + 0.001, request_id=parent),
                        synthetic_event(
                            "encoder_submit_time",
                            base + 0.002,
                            request_id=parent,
                            child_request_id=child,
                            item_modality="image",
                        ),
                        synthetic_event(
                            "encoder_response_time",
                            base + 0.700,
                            request_id=parent,
                            child_request_id=child,
                            item_modality="image",
                        ),
                        synthetic_event("pd_submit_time", base + 0.710, request_id=parent),
                        synthetic_event(
                            "first_content_time",
                            base + (ttft_by_config[config_id] + ordinal) / 1000,
                            request_id=parent,
                        ),
                    ]
                )
                enc_add = base + 0.010
                enc_sched = enc_add + wait_by_config[config_id] / 1000
                encoder_events.extend(
                    [
                        synthetic_event(
                            "async_llm_add_request_end",
                            base + 0.009,
                            request_id=encoder_internal,
                            external_request_id=encoder_external,
                        ),
                        synthetic_event(
                            "e_request_enter_scheduler_after_ready",
                            enc_add,
                            request_id=encoder_internal,
                            scheduler_add_ts=enc_add,
                            pre_scheduler_wait_ms=5.0,
                        ),
                        synthetic_event(
                            "e_request_scheduled_after_scheduler_queue_wait",
                            enc_sched,
                            request_id=encoder_internal,
                            scheduler_queue_wait_ms=wait_by_config[config_id],
                            scheduled_ts=enc_sched,
                        ),
                        synthetic_event(
                            "e_ec_save_end",
                            base + 0.580 + ordinal * 0.001,
                            request_id=encoder_internal,
                            cache_key=f"cache-{block_index}-{config_id}-{ordinal}",
                        ),
                    ]
                )
                pd_add = base + 0.720
                pd_sched = base + 0.740
                pd_events.extend(
                    [
                        synthetic_event(
                            "async_llm_add_request_end",
                            base + 0.719,
                            request_id=pd_internal,
                            external_request_id=pd_external,
                        ),
                        synthetic_event(
                            "pd_request_enter_scheduler_after_ready",
                            pd_add,
                            request_id=pd_internal,
                            scheduler_add_ts=pd_add,
                            pre_scheduler_wait_ms=3.0,
                        ),
                        synthetic_event(
                            "pd_request_scheduled_after_scheduler_queue_wait",
                            pd_sched,
                            request_id=pd_internal,
                            scheduler_queue_wait_ms=20.0,
                            scheduled_ts=pd_sched,
                        ),
                    ]
                )
                write_json(
                    markers / f"image_ec_save_end_{ordinal}.json",
                    synthetic_event(
                        "image_ec_save_end",
                        base + 0.581 + ordinal * 0.001,
                        request_id=encoder_internal,
                        modality="image",
                        phase="ec_save",
                    ),
                )
            encoder_events.extend(
                [
                    synthetic_event(
                        "e_mm_encoder_batch_start",
                        base + 0.520,
                        request_ids=encoder_ids,
                    ),
                    synthetic_event(
                        "e_mm_encoder_batch_end",
                        base + 0.570,
                        request_ids=encoder_ids,
                        elapsed_ms=50.0,
                    ),
                ]
            )
            benchmark = {
                "success": True,
                "args": {
                    "num_images": 4,
                    "image_start_index": 0,
                    "image_indices": None,
                    "image_url": None,
                    "image_dir": f"{EXPECTED_DATA_ROOT_TEXT}/mixed/images",
                    "image_pattern": "test_{idx}.jpg",
                    "trigger_event": "video_pre_encoder_ready",
                    "post_marker_delay_ms": 0.0,
                    "image_send_interval_ms": 0.0,
                    "post_warmup_settle_s": 1.0,
                    "skip_warmup_image": False,
                    "skip_warmup_video": False,
                    "image_payload_file": None,
                    "video_payload_file": None,
                    "max_tokens": 32,
                    "model": EXPECTED_MODEL,
                },
                "experiment_semantics": "runtime-warm, workload-media-cold",
                "formal": {"images": image_metrics},
                "formal_media_urls": {
                    "video": (
                        f"file://{EXPECTED_DATA_ROOT_TEXT}/mixed/videos/"
                        "resolution_sweep/test3_540p.mp4"
                    ),
                    "images": [
                        f"file://{EXPECTED_DATA_ROOT_TEXT}/mixed/images/test_{index}.jpg"
                        for index in range(4)
                    ],
                },
                "warmup_urls": {
                    "image": f"file://{EXPECTED_DATA_ROOT_TEXT}/mixed/images/warmup.jpg",
                    "video": f"file://{EXPECTED_DATA_ROOT_TEXT}/mixed/videos/test0.mp4",
                },
            }
            write_json(results / "benchmark.json", benchmark)
            write_json(
                run_dir / "metadata.json",
                {
                    "success": True,
                    "benchmark_exit_status": 0,
                    "hostname": "synthetic-host",
                    "environment": CONFIG_ENV[config_id],
                    "prelaunch_port_check": {"all_free": True, "occupied": {}},
                    "shutdown": {"process_group_gone": True, "ports_closed": True},
                },
            )
            write_prefixed(logs / "proxy_1.log", "EPD_TRACE ", proxy_events)
            write_prefixed(
                logs / "encoder_1.log", "VLLM_DEEP_TRACE ", encoder_events
            )
            write_prefixed(logs / "pd_1.log", "VLLM_DEEP_TRACE ", pd_events)
            cells.append(
                {
                    "block_index": block_index,
                    "config_id": config_id,
                    "within_block_order": within_order,
                    "status": "complete",
                    "returncode": 0,
                    "cleanup_verified": True,
                    "start_time": "2026-01-01T00:00:00+00:00",
                    "end_time": "2026-01-01T00:01:00+00:00",
                    "git": {"commit": "deadbeef", "status_porcelain": ""},
                    "run_dir": str(run_dir),
                    "controlled_environment": CONFIG_ENV[config_id],
                }
            )
    write_json(
        suite / "e2_suite_manifest.json",
        {
            "mode": mode,
            "status": "complete",
            "hostname": "synthetic-host",
            "required_blocks": len(execution_order),
            "required_configs": ["A0", "A1", "A5"],
            "balanced_order": [list(order) for order in execution_order],
            "sources": {
                name: {"path": f"/synthetic/{name}", "sha256": "0" * 64}
                for name in (
                    "runner",
                    "analyzer",
                    "trial_orchestrator",
                    "launcher",
                    "benchmark",
                    "ablation_configs",
                )
            },
            "cells": cells,
        },
    )
    return suite


def expect_failure(
    root: Path,
    mutate: Callable[[Path], None],
    needle: str,
    *,
    mode: str = "formal",
) -> None:
    suite = build_synthetic_suite(root, mode=mode)
    mutate(suite)
    try:
        if mode == "pilot":
            analyze_pilot_suite(suite)
        else:
            analyze_suite(suite, bootstrap_samples=100, bootstrap_seed=0)
    except AnalysisError as exc:
        if needle.lower() not in str(exc).lower():
            raise AssertionError(f"expected failure containing {needle!r}, got {exc}")
    else:
        raise AssertionError(f"expected AnalysisError containing {needle!r}")


def run_self_tests() -> None:
    with tempfile.TemporaryDirectory(prefix="e2_analyzer_test_") as temp:
        temp_root = Path(temp)
        valid_root = temp_root / "valid"
        valid_root.mkdir()
        suite = build_synthetic_suite(valid_root)
        report = analyze_suite(suite, bootstrap_samples=200, bootstrap_seed=7)
        if report["validation"]["runs_per_config"] != {"A0": 10, "A1": 10, "A5": 10}:
            raise AssertionError("A0/A1/A5 or 10-run validation failed")
        rows = list(csv.DictReader((suite / "analysis" / "e2_per_image.csv").open()))
        if len(rows) != 120:
            raise AssertionError("four-image/run validation failed")
        if not all(row["visual_batch_shared"] == "True" for row in rows):
            raise AssertionError("shared visual-batch flag was not propagated")
        if not all(row["visual_batch_size"] == "4" for row in rows):
            raise AssertionError("shared visual-batch size was not propagated")
        primary = report["pairwise"]["A1_vs_A5"]
        if primary["paired_blocks"] != 10 or not primary["primary"]:
            raise AssertionError("paired/block aggregation failed")

        pilot_root = temp_root / "pilot"
        pilot_root.mkdir()
        pilot_suite = build_synthetic_suite(pilot_root, mode="pilot")
        pilot_report = analyze_pilot_suite(pilot_suite)
        pilot_validation = pilot_report["validation"]
        if pilot_validation["cells"] != 3 or pilot_validation["images"] != 12:
            raise AssertionError("pilot cell/image validation failed")
        if pilot_validation["images_per_config"] != {"A0": 4, "A1": 4, "A5": 4}:
            raise AssertionError("pilot four-images/config validation failed")
        pilot_analysis = pilot_suite / "analysis"
        if (pilot_analysis / "e2_pairwise_summary.json").exists():
            raise AssertionError("pilot emitted formal pairwise statistics")

        missing_root = temp_root / "missing"
        missing_root.mkdir()

        def remove_wait_event(synthetic_suite: Path) -> None:
            log = synthetic_suite / "b01_A0" / "run_01" / "logs" / "encoder_1.log"
            lines = [
                line
                for line in log.read_text(encoding="utf-8").splitlines()
                if not (
                    "e_request_scheduled_after_scheduler_queue_wait" in line
                    and "image0" in line
                )
            ]
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")

        expect_failure(missing_root, remove_wait_event, "encoder scheduler wait")

        pilot_missing_root = temp_root / "pilot_missing"
        pilot_missing_root.mkdir()
        expect_failure(
            pilot_missing_root,
            remove_wait_event,
            "encoder scheduler wait",
            mode="pilot",
        )

        ambiguous_root = temp_root / "ambiguous"
        ambiguous_root.mkdir()

        def duplicate_mapping(synthetic_suite: Path) -> None:
            log = synthetic_suite / "b01_A0" / "run_01" / "logs" / "encoder_1.log"
            line = next(
                line
                for line in log.read_text(encoding="utf-8").splitlines()
                if "async_llm_add_request_end" in line and "image0" in line
            )
            with log.open("a", encoding="utf-8") as output:
                output.write(line + "\n")

        expect_failure(ambiguous_root, duplicate_mapping, "expected exactly one")

        count_root = temp_root / "count"
        count_root.mkdir()

        def wrong_image_count(synthetic_suite: Path) -> None:
            path = synthetic_suite / "b01_A0" / "run_01" / "results" / "benchmark.json"
            value = read_json(path)
            value["formal"]["images"].pop()
            write_json(path, value)

        expect_failure(count_root, wrong_image_count, "exactly four")

        runs_root = temp_root / "runs"
        runs_root.mkdir()

        def remove_run(synthetic_suite: Path) -> None:
            path = synthetic_suite / "e2_suite_manifest.json"
            value = read_json(path)
            value["cells"] = value["cells"][:-1]
            write_json(path, value)

        expect_failure(runs_root, remove_run, "30 unique cells")

        negative_root = temp_root / "negative"
        negative_root.mkdir()

        def make_negative_duration(synthetic_suite: Path) -> None:
            path = synthetic_suite / "b01_A0" / "run_01" / "results" / "benchmark.json"
            value = read_json(path)
            value["formal"]["images"][0]["send_perf"] += 1.0
            write_json(path, value)

        expect_failure(negative_root, make_negative_duration, "negative duration")
    print("E2 analyzer synthetic pilot/formal self-tests passed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="validate a one-block pilot suite without formal statistics",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if not args.self_test and not args.suite_dir:
        parser.error("--suite-dir is required unless --self-test is used")
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_tests()
        return 0
    suite_dir = Path(args.suite_dir).resolve()
    if args.pilot:
        report = analyze_pilot_suite(suite_dir)
        print(
            f"E2 pilot validation passed: {report['validation']['cells']} cells, "
            f"{report['validation']['images']} images"
        )
        print(f"Report: {suite_dir / 'analysis' / 'e2_pilot_validation_report.json'}")
        return 0
    report = analyze_suite(
        suite_dir,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(
        f"E2 analysis passed: {report['validation']['runs']} runs, "
        f"{report['validation']['images']} images"
    )
    print(f"Artifacts: {suite_dir / 'analysis'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

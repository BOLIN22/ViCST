#!/usr/bin/env python3
"""Validate E3 pilot and formal results. Percentiles use linear rank (n-1)*p."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from bench_e3_sustained_mixed import make_schedule, validate_schedule
from run_e3_sustained_load import (CONFIG, PERF, FORMAL_SEED_STRIDE,
                                   RUNTIME_CRITICAL_SOURCES, file_sha256,
                                   formal_config_order, formal_plans, formal_seed,
                                   runtime_source_sync, schedule_digest,
                                   source_hashes)

FORMAL_BOOTSTRAP_SEED = 20260923
FORMAL_BOOTSTRAP_RESAMPLES = 10_000
PAIRED_METRICS = (
    "achieved_total_rps", "window_output_to_scheduled_arrival_ratio",
    "measurement_backlog_delta", "drain_duration_s",
    "image_ttft_mean_ms", "image_ttft_p95_ms", "image_ttft_p99_ms",
    "image_e2e_p95_ms", "video_ttft_mean_ms", "video_ttft_p95_ms",
    "video_e2e_p95_ms", "encoder_gpu_util_mean_pct",
    "encoder_gpu_util_p95_pct", "pd_gpu_util_mean_pct",
    "pd_gpu_util_p95_pct", "encoder_memory_mean_mib",
    "encoder_memory_max_mib", "pd_memory_mean_mib", "pd_memory_max_mib",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def stats(values: list[float], percents=(50, 95, 99)) -> dict[str, Any]:
    return {"count": len(values), "mean": mean(values) if values else None,
            **{f"p{p}": percentile(values, p) for p in percents}}


def success(row: dict) -> bool:
    return (row["http_status"] == 200 and row["stream_completed"] is True
            and not row["timeout"] and not row["error"]
            and row["content_ttft_ms"] is not None
            and row["completion_perf"] is not None)


def completion_counts(rows: list[dict], start: float, end: float) -> dict[str, int]:
    completed = [r for r in rows if success(r) and
                 start <= r["completion_perf"] < end]
    return {"total": len(completed),
            "image": sum(r["modality"] == "image" for r in completed),
            "video": sum(r["modality"] == "video" for r in completed)}


def outstanding_at(rows: list[dict], boundary: float) -> int:
    """Match the benchmark's schedule-based outstanding boundary semantics."""
    return sum(r["scheduled_send_perf"] < boundary and
               (r["completion_perf"] is None or r["completion_perf"] >= boundary)
               for r in rows)


def measurement_flow_balance(rows: list[dict], start: float,
                             end: float) -> dict[str, int]:
    """Count [start, end) events; report residuals rather than assume balance."""
    backlog_start = outstanding_at(rows, start)
    backlog_end = outstanding_at(rows, end)
    scheduled_arrivals = sum(start <= r["scheduled_send_perf"] < end for r in rows)
    actual_dispatches = sum(r["actual_send_perf"] is not None and
                            start <= r["actual_send_perf"] < end for r in rows)
    terminal_completions = sum(r["completion_perf"] is not None and
                               start <= r["completion_perf"] < end for r in rows)
    successful_completions = completion_counts(rows, start, end)["total"]
    backlog_delta = backlog_end - backlog_start
    return {
        "measurement_window_arrivals": scheduled_arrivals,
        "measurement_window_actual_dispatches": actual_dispatches,
        "measurement_window_completions": successful_completions,
        "measurement_window_failed_completions": terminal_completions - successful_completions,
        "measurement_window_all_terminal_completions": terminal_completions,
        "outstanding_at_measurement_start": backlog_start,
        "outstanding_at_measurement_end": backlog_end,
        "measurement_backlog_delta": backlog_delta,
        "flow_balance_residual": backlog_delta - (scheduled_arrivals - terminal_completions),
        "actual_dispatch_flow_residual": backlog_delta - (actual_dispatches - terminal_completions),
    }


def window_output_to_scheduled_arrival_ratio(output_rps: float,
                                              scheduled_rps: float) -> float | None:
    return output_rps / scheduled_rps if scheduled_rps else None


def request_accounting(rows: list[dict]) -> dict[str, int]:
    return {"failure_count": sum(not success(r) for r in rows),
            "timeout_count": sum(bool(r["timeout"]) for r in rows),
            "incomplete_count": sum(not r["stream_completed"] for r in rows)}


def measurement_mix(rows: list[dict], images_per_group: int,
                    videos_per_group: int) -> dict[str, Any]:
    measurement = [r for r in rows if r["cohort"] == "measurement"]
    images = sum(r["modality"] == "image" for r in measurement)
    videos = sum(r["modality"] == "video" for r in measurement)
    require(images > 0 and videos > 0,
            "both modalities must occur in the measurement cohort")
    count = images + videos
    group_size = images_per_group + videos_per_group
    target_fraction = videos_per_group / group_size
    actual_fraction = videos / count
    # Maximum video-count deviation contributed by one partial boundary group.
    # The measurement interval can cut two groups, so exceeding this bound is
    # a useful warning; it does not invalidate or alter any scheduled request.
    tolerance = (images_per_group * videos_per_group / group_size) / count
    deviation = actual_fraction - target_fraction
    return {
        "measurement_scheduled_image_count": images,
        "measurement_scheduled_video_count": videos,
        "measurement_actual_image_video_ratio": images / videos,
        "measurement_actual_video_fraction": actual_fraction,
        "measurement_video_fraction_deviation": deviation,
        "measurement_mix_one_boundary_tolerance": tolerance,
        "measurement_mix_warning": (
            "Measurement video fraction exceeds the deviation possible from "
            "one partial logical boundary group; inspect both window boundaries."
            if abs(deviation) > tolerance + 1e-12 else None),
    }


def send_rate_counts(rows: list[dict], start: float, end: float) -> dict[str, int]:
    measurement = [r for r in rows if r["cohort"] == "measurement"]
    sent_inside = [r for r in rows if r["actual_send_perf"] is not None
                   and start <= r["actual_send_perf"] < end]
    return {
        "measurement_cohort_dispatched": sum(
            r["actual_send_perf"] is not None for r in measurement),
        "actual_send_window_total": len(sent_inside),
        "actual_send_window_image": sum(
            r["modality"] == "image" for r in sent_inside),
        "actual_send_window_video": sum(
            r["modality"] == "video" for r in sent_inside),
    }


def gpu_interval(samples: list[dict], role: str, start: float,
                 end: float, mapping: dict | None = None,
                 interval_ms: int = 200) -> dict[str, Any]:
    require(interval_ms > 0 and end > start,
            f"invalid GPU sampling interval or measurement window for {role}")
    role_samples = sorted((s for s in samples if s["role"] == role),
                          key=lambda s: float(s["monotonic_timestamp"]))
    require(role_samples, f"no GPU samples for {role}")
    if mapping is not None:
        require(all(int(s["physical_gpu_index"]) == mapping["physical_index"]
                    and s["gpu_uuid"] == mapping["uuid"] for s in role_samples),
                f"GPU physical index/UUID mismatch for {role}")
    require(float(role_samples[0]["monotonic_timestamp"]) <= start,
            f"GPU sampler starts after measurement for {role}")
    require(float(role_samples[-1]["monotonic_timestamp"]) >= end,
            f"GPU sampler stops before measurement end for {role}")
    central = [s for s in role_samples if start <= float(s["monotonic_timestamp"]) < end]
    require(central, f"no central GPU samples for {role}")
    stamps = [float(s["monotonic_timestamp"]) for s in role_samples]
    before = max(t for t in stamps if t <= start)
    after = min(t for t in stamps if t >= end)
    covering = [t for t in stamps if before <= t <= after]
    gaps_ms = [(b - a) * 1000 for a, b in zip(covering, covering[1:])]
    require(gaps_ms and all(math.isfinite(gap) and gap > 0 for gap in gaps_ms),
            f"invalid GPU sample cadence for {role}")
    expected_count = (end - start) / (interval_ms / 1000)
    median_gap = percentile(gaps_ms, 50)
    warning_count = sum(gap > 4 * interval_ms for gap in gaps_ms)
    failure_count = sum(gap > 10 * interval_ms for gap in gaps_ms)
    quality = {
        "nominal_interval_ms": interval_ms,
        "median_gap_hard_limit_ms": 2 * interval_ms,
        "warning_gap_threshold_ms": 4 * interval_ms,
        "failure_gap_threshold_ms": 10 * interval_ms,
        "minimum_sample_density_ratio": 0.80,
        "sample_count": len(central),
        "expected_nominal_sample_count": expected_count,
        "sample_density_ratio": len(central) / expected_count,
        "median_gap_ms": median_gap,
        "p95_gap_ms": percentile(gaps_ms, 95),
        "p99_gap_ms": percentile(gaps_ms, 99),
        "max_gap_ms": max(gaps_ms),
        "gaps_over_warning_threshold": warning_count,
        "gaps_over_failure_threshold": failure_count,
        "telemetry_warning": (
            f"{warning_count} gap(s) exceeded {4 * interval_ms} ms; "
            f"maximum {max(gaps_ms):.1f} ms"
            if warning_count else None),
    }
    require(median_gap <= 2 * interval_ms,
            f"GPU median cadence too slow for {role}: {median_gap:.1f} ms "
            f"> {2 * interval_ms} ms")
    require(quality["sample_density_ratio"] >= 0.80,
            f"GPU sample density too low for {role}: "
            f"{quality['sample_density_ratio']:.3f} < 0.80")
    require(failure_count == 0,
            f"GPU telemetry has {failure_count} gap(s) above "
            f"{10 * interval_ms} ms for {role}; max {max(gaps_ms):.1f} ms")
    util = [float(s["utilization_gpu_pct"]) for s in central
            if s["utilization_gpu_pct"] not in (None, "", "N/A")]
    mem = [float(s["memory_used_mib"]) for s in central
           if s["memory_used_mib"] not in (None, "", "N/A")]
    require(util and mem, f"missing utilization or memory samples for {role}")
    return {"utilization_gpu": stats(util, (50, 95)),
            "memory_used_mib": {"mean": mean(mem), "max": max(mem)},
            "sample_count": len(central),
            "telemetry_quality": quality}


def validate_cell(cell: Path, manifest: dict, plan: dict, config: str) -> dict:
    metadata = json.loads((cell / "metadata.json").read_text(encoding="utf-8"))
    run = json.loads((cell / "run_summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (cell / "requests.jsonl").read_text(
        encoding="utf-8").splitlines()]
    with (cell / "requests.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    require(len(csv_rows) == len(rows) == run["request_count"],
            f"missing request records: {cell}")
    require([r["request_id"] for r in csv_rows] == [r["request_id"] for r in rows],
            f"CSV and JSONL disagree: {cell}")
    require(metadata["success"] and metadata["ec_cleanup"] and
            metadata["shutdown"].get("process_group_gone") and
            metadata["shutdown"].get("ports_closed"), f"shutdown/cleanup failed: {cell}")
    require(metadata["config"] == config and metadata["seed"] == plan["seed"]
            and metadata["offered_rps"] == plan["rate"], f"cell identity mismatch: {cell}")
    env = metadata["environment"]
    require(all(env.get(k) == v for k, v in CONFIG[config].items()),
            f"A1/A5 or tracing environment mismatch: {cell}")
    require(all(env.get(k) == v for k, v in PERF.items()),
            f"performance tracing enabled: {cell}")
    require(run["client_concurrency_gate"] is False,
            f"client concurrency gate detected: {cell}")
    require(run["cache_busting"] == "unique per-media chat content-part uuid",
            f"unknown cache busting: {cell}")
    require(math.isclose(run["measure_s"], manifest["timing"]["measure_s"])
            and math.isclose(run["measurement_end_perf"] -
                             run["measurement_start_perf"], run["measure_s"]),
            f"measurement duration mismatch: {cell}")
    ratio = manifest["target_ratio"]
    images_per_group, videos_per_group = ratio["image"], ratio["video"]
    require(run["target_ratio"] == ratio and
            run["group_size"] == images_per_group + videos_per_group and
            math.isclose(run["target_video_fraction"],
                         manifest["target_video_fraction"]),
            f"run target mix mismatch: {cell}")
    expected = make_schedule(plan["rate"], manifest["timing"]["lead_s"],
                             manifest["timing"]["measure_s"],
                             manifest["timing"]["trailing_s"], plan["seed"],
                             manifest["media"]["images"], manifest["media"]["video"],
                             images_per_group, videos_per_group)
    validate_schedule(rows, images_per_group, videos_per_group)
    require(len(expected) == len(rows) == plan["expected_requests"],
            f"schedule length mismatch: {cell}")
    signatures = []
    for index, (row, spec) in enumerate(zip(rows, expected)):
        for key in ("request_id", "modality", "media_path", "media_uuid",
                    "group_index", "seed", "cohort", "configured_offered_rps"):
            require(row.get(key) == spec[key], f"schedule field {key} mismatch: {cell} row {index}")
        offset = row["scheduled_offset_s"]
        require(math.isclose(offset, spec["scheduled_offset_s"], abs_tol=1e-9),
                f"Poisson offset mismatch: {cell} row {index}")
        require(math.isfinite(row["scheduled_send_perf"]) and
                math.isclose(row["scheduled_send_perf"] - run["start_perf"],
                             offset, abs_tol=1e-6), f"scheduled timestamp mismatch: {cell}")
        require(math.isfinite(row["scheduled_send_wall"]) and
                math.isclose(row["scheduled_send_wall"] - run["start_wall"],
                             offset, abs_tol=1e-4), f"scheduled wall mismatch: {cell}")
        require(row["actual_send_perf"] is not None and
                row["actual_send_wall"] is not None and
                row["dispatch_lag_ms"] is not None and
                row["dispatch_lag_ms"] >= 0, f"missing/invalid dispatch: {cell} row {index}")
        require(math.isclose(row["dispatch_lag_ms"],
                             (row["actual_send_perf"] - row["scheduled_send_perf"]) * 1000,
                             abs_tol=1e-5), f"dispatch lag mismatch: {cell} row {index}")
        require("http_status" in row and "error" in row and
                "stream_completed" in row and "timeout" in row,
                f"missing status record: {cell} row {index}")
        for key in ("content_ttft_ms", "total_latency_ms"):
            require(row[key] is None or row[key] >= 0,
                    f"negative {key}: {cell} row {index}")
        if row["first_sse_perf"] is not None:
            require(row["first_sse_perf"] >= row["actual_send_perf"],
                    f"first SSE precedes dispatch: {cell} row {index}")
        if row["first_content_perf"] is not None:
            require(row["first_content_perf"] >= row["actual_send_perf"] and
                    math.isclose(row["content_ttft_ms"],
                                 (row["first_content_perf"] - row["actual_send_perf"]) * 1000,
                                 abs_tol=1e-4), f"content TTFT mismatch: {cell} row {index}")
        if row["completion_perf"] is not None:
            require(row["completion_perf"] >= row["actual_send_perf"] and
                    math.isclose(row["total_latency_ms"],
                                 (row["completion_perf"] - row["actual_send_perf"]) * 1000,
                                 abs_tol=1e-4), f"E2E mismatch: {cell} row {index}")
        signatures.append(tuple(row[key] for key in (
            "request_id", "modality", "media_path", "media_uuid",
            "group_index", "cohort", "scheduled_offset_s")))
    require(sum(r["cohort"] == "measurement" for r in rows) ==
            plan["expected_measurement_requests"],
            f"measurement cohort count mismatch: {cell}")
    mstart, mend = run["measurement_start_perf"], run["measurement_end_perf"]
    with (cell / "gpu_samples.csv").open(newline="", encoding="utf-8") as handle:
        samples = list(csv.DictReader(handle))
    gpu = {role: gpu_interval(samples, role, mstart, mend,
                              metadata["gpu_mapping"][role],
                              manifest["gpu_interval_ms"])
           for role in ("encoder", "pd")}
    measurement = [r for r in rows if r["cohort"] == "measurement"]
    mix = measurement_mix(rows, images_per_group, videos_per_group)
    require(mix["measurement_scheduled_image_count"] ==
            plan["expected_measurement_images"] and
            mix["measurement_scheduled_video_count"] ==
            plan["expected_measurement_videos"],
            f"measurement modality counts mismatch: {cell}")
    successful = [r for r in measurement if success(r)]
    completions = completion_counts(rows, mstart, mend)
    flow = measurement_flow_balance(rows, mstart, mend)
    accounting = request_accounting(rows)
    duration = run["measure_s"]
    modality = {}
    for name in ("image", "video"):
        scheduled = [r for r in measurement if r["modality"] == name]
        ok = [r for r in successful if r["modality"] == name]
        modality[name] = {
            "scheduled_count": len(scheduled), "successful_count": len(ok),
            "completion_rate": len(ok) / len(scheduled) if scheduled else None,
            "content_ttft_ms": stats([r["content_ttft_ms"] for r in ok]),
            "e2e_ms": stats([r["total_latency_ms"] for r in ok]),
        }
    cohort_completion = max((r["completion_perf"] for r in measurement
                             if r["completion_perf"] is not None), default=None)
    drain_cutoff = run["drain_end_perf"]
    denominator = ((drain_cutoff if run["outstanding_at_drain_cutoff"] else
                    cohort_completion if cohort_completion is not None else drain_cutoff) - mstart)
    dispatch = [r["dispatch_lag_ms"] for r in measurement]
    sent = send_rate_counts(rows, mstart, mend)
    result = {
        "config": config, "offered_rps": plan["rate"], "seed": plan["seed"],
        "target_ratio": ratio,
        "target_images_per_group": images_per_group,
        "target_videos_per_group": videos_per_group,
        "target_video_fraction": manifest["target_video_fraction"],
        **mix,
        "configured_offered_rps": plan["rate"],
        "scheduled_offered_rps": len(measurement) / duration,
        "measurement_cohort_dispatched_rps":
            sent["measurement_cohort_dispatched"] / duration,
        "actual_send_window_rps": sent["actual_send_window_total"] / duration,
        "actual_send_window_image_rps": sent["actual_send_window_image"] / duration,
        "actual_send_window_video_rps": sent["actual_send_window_video"] / duration,
        "dispatch_lag_ms": {**stats(dispatch), "max": max(dispatch) if dispatch else None},
        # Output throughput counts all successful central-window completions,
        # including lead-in requests; it is not measurement-cohort completion.
        "achieved_total_rps": completions["total"] / duration,
        "achieved_image_rps": completions["image"] / duration,
        "achieved_video_rps": completions["video"] / duration,
        "measurement_cohort_completion_rate": len(successful) / len(measurement) if measurement else None,
        "cohort_drain_rps_secondary": len(successful) / denominator if denominator > 0 else None,
        **flow,
        "outstanding_at_arrival_stop": run["outstanding_at_arrival_stop"],
        "outstanding_at_drain_cutoff": run["outstanding_at_drain_cutoff"],
        "drain_duration_s": run["drain_duration_s"],
        **accounting,
        "modality": modality, "gpu": gpu,
        "scheduled_signature": signatures,
        "measurement_modality_sequence": [r["modality"] for r in measurement],
    }
    require(result["timeout_count"] == run["timeout_count"] and
            result["incomplete_count"] == run["incomplete_count"],
            f"failure accounting mismatch: {cell}")
    require(flow["outstanding_at_measurement_end"] ==
            run["outstanding_at_measurement_end"],
            f"measurement-end backlog mismatch: {cell}")
    return result


def bottleneck_note(result: dict) -> str:
    encoder = result["gpu"]["encoder"]["utilization_gpu"]["mean"]
    pd = result["gpu"]["pd"]["utilization_gpu"]["mean"]
    if encoder >= 85 and pd < 70:
        return "Encoder utilization rises toward saturation while PD remains lower; descriptive only."
    if pd >= 85 and encoder < 70:
        return "PD utilization is high while Encoder remains lower; descriptive only."
    if encoder >= 85 and pd >= 85:
        return "Both GPU utilizations are high; descriptive only."
    return "Bottleneck location is ambiguous from these utilization samples."


def knee(results: list[dict]) -> dict | None:
    ordered = sorted(results, key=lambda r: r["scheduled_offered_rps"])
    if len(ordered) < 3:
        return None
    for i in range(1, len(ordered) - 1):
        previous = ordered[i - 1]
        baseline = previous

        def condition(current: dict, prior: dict) -> bool:
            offered = current["scheduled_offered_rps"]
            if offered <= 0 or current["achieved_total_rps"] / offered >= .90:
                return False
            delta_offered = offered - prior["scheduled_offered_rps"]
            slope = ((current["achieved_total_rps"] - prior["achieved_total_rps"])
                     / delta_offered) if delta_offered > 0 else math.inf
            tails = [
                ("image", "content_ttft_ms", "p95"),
                ("image", "content_ttft_ms", "p99"),
                ("video", "content_ttft_ms", "p95"),
                ("video", "e2e_ms", "p95"),
            ]
            doubled = any(
                baseline["modality"][mod][metric][pct] not in (None, 0)
                and current["modality"][mod][metric][pct] is not None
                and current["modality"][mod][metric][pct] >= 2 * baseline["modality"][mod][metric][pct]
                for mod, metric, pct in tails)
            return slope < .5 or doubled

        if (previous["scheduled_offered_rps"] > 0 and
                previous["achieved_total_rps"] / previous["scheduled_offered_rps"] >= .90
                and condition(ordered[i], previous) and
                condition(ordered[i + 1], ordered[i])):
            candidate = ordered[i]
            return {"offered_rps": candidate["offered_rps"],
                    "last_stable_offered_rps": previous["offered_rps"],
                    "candidate_diagnostics": {
                        key: candidate.get(key) for key in (
                            "scheduled_offered_rps", "achieved_total_rps",
                            "window_output_to_scheduled_arrival_ratio",
                            "outstanding_at_measurement_start",
                            "outstanding_at_measurement_end",
                            "measurement_backlog_delta", "drain_duration_s")
                    } | {
                        "image_p95_ttft_ms": candidate["modality"]["image"]["content_ttft_ms"]["p95"],
                        "video_p95_ttft_ms": candidate["modality"]["video"]["content_ttft_ms"]["p95"],
                        "video_p95_e2e_ms": candidate["modality"]["video"]["e2e_ms"]["p95"],
                        "encoder_gpu_mean_pct": candidate.get("gpu", {}).get(
                            "encoder", {}).get("utilization_gpu", {}).get("mean"),
                        "pd_gpu_mean_pct": candidate.get("gpu", {}).get(
                            "pd", {}).get("utilization_gpu", {}).get("mean"),
                    },
                    "last_stable_measurement_backlog_delta": previous.get(
                        "measurement_backlog_delta"),
                    "label": "pilot recommendation only"}
    return None


def validate_formal_cell_result(result: dict, metadata: dict,
                                expected_mapping: dict,
                                expected_vllm_environment: dict) -> None:
    require(metadata["success"] is True and metadata["failure"] is None and
            metadata["benchmark_returncode"] == 0 and
            metadata.get("sampler_returncode") in (0, -15),
            "Formal cell execution/benchmark/sampler failed")
    require(metadata["ec_cleanup"] is True and
            metadata["shutdown"].get("process_group_gone") is True and
            metadata["shutdown"].get("ports_closed") is True,
            "Formal EC/process/port cleanup failed")
    require(metadata.get("serving_healthy_before_shutdown") ==
            {"encoder": True, "pd": True, "proxy": True},
            "Formal serving health failed before shutdown")
    require(metadata["gpu_mapping"] == expected_mapping,
            "Formal GPU physical mapping differs from suite manifest")
    require(metadata.get("diagnostic") is False and
            metadata.get("keep_ec_artifacts") is False and
            set(metadata.get("selected_configs", [])) == {"A1", "A5"},
            "Formal performance/cleanup configuration mismatch")
    actual_vllm = {key: value for key, value in metadata["environment"].items()
                   if key.startswith("VLLM_")}
    require(actual_vllm == expected_vllm_environment,
            "Formal controlled VLLM environment differs from manifest")
    require(result["failure_count"] == 0 and result["timeout_count"] == 0 and
            result["incomplete_count"] == 0 and
            result["measurement_cohort_completion_rate"] == 1.0,
            "Formal request failure, timeout, or incomplete stream")
    require(result["flow_balance_residual"] == 0,
            "Formal measurement-window flow balance failed")
    for role in ("encoder", "pd"):
        quality = result["gpu"][role]["telemetry_quality"]
        require(quality["sample_density_ratio"] >= 0.80 and
                quality["median_gap_ms"] <= 2 * quality["nominal_interval_ms"] and
                quality["gaps_over_failure_threshold"] == 0,
                f"Formal GPU telemetry quality failed for {role}")


def validate_formal_run_timing(cell: Path, timing: dict) -> None:
    run = json.loads((cell / "run_summary.json").read_text(encoding="utf-8"))
    start = run["start_perf"]
    lead, measure, trailing = (timing[key] for key in
                               ("lead_s", "measure_s", "trailing_s"))
    require(math.isclose(run["measurement_start_perf"] - start, lead,
                         abs_tol=1e-6) and
            math.isclose(run["measurement_end_perf"] - start, lead + measure,
                         abs_tol=1e-6) and
            math.isclose(run["arrival_stop_perf"] - start,
                         lead + measure + trailing, abs_tol=1e-6),
            f"Formal relative measurement/arrival boundaries differ: {cell}")


def formal_gpu_extras(cell: Path, result: dict) -> None:
    """Add Formal-only fields without changing pilot GPU summaries."""
    run = json.loads((cell / "run_summary.json").read_text(encoding="utf-8"))
    start, end = run["measurement_start_perf"], run["measurement_end_perf"]
    with (cell / "gpu_samples.csv").open(newline="", encoding="utf-8") as handle:
        samples = list(csv.DictReader(handle))
    for role in ("encoder", "pd"):
        central = [sample for sample in samples if sample["role"] == role and
                   start <= float(sample["monotonic_timestamp"]) < end]

        def available(field: str) -> list[float]:
            return [float(sample[field]) for sample in central
                    if sample.get(field) not in (None, "", "N/A")]

        gpu = result["gpu"][role]
        gpu["utilization_gpu"]["p99"] = percentile(
            available("utilization_gpu_pct"), 99)
        memory = available("memory_used_mib")
        gpu["memory_used_mib"]["p50"] = percentile(memory, 50)
        gpu["memory_used_mib"]["p95"] = percentile(memory, 95)
        gpu["utilization_memory_pct"] = stats(
            available("utilization_memory_pct"))
        gpu["power_draw_w"] = stats(available("power_draw_w"))


def formal_metric_values(row: dict) -> dict[str, float | int | None]:
    values = {key: row[key] for key in (
        "configured_offered_rps", "scheduled_offered_rps",
        "measurement_cohort_dispatched_rps", "actual_send_window_rps",
        "actual_send_window_image_rps", "actual_send_window_video_rps",
        "achieved_total_rps", "achieved_image_rps", "achieved_video_rps",
        "window_output_to_scheduled_arrival_ratio",
        "measurement_cohort_completion_rate",
        "measurement_window_arrivals", "measurement_window_actual_dispatches",
        "measurement_window_completions", "measurement_window_failed_completions",
        "measurement_window_all_terminal_completions",
        "outstanding_at_measurement_start", "outstanding_at_measurement_end",
        "measurement_backlog_delta", "outstanding_at_arrival_stop",
        "outstanding_at_drain_cutoff", "drain_duration_s",
        "flow_balance_residual", "actual_dispatch_flow_residual",
        "failure_count", "timeout_count", "incomplete_count")}
    for stat in ("mean", "p50", "p95", "p99", "max"):
        values[f"dispatch_lag_{stat}_ms"] = row["dispatch_lag_ms"][stat]
    for modality in ("image", "video"):
        item = row["modality"][modality]
        values[f"{modality}_scheduled_count"] = item["scheduled_count"]
        values[f"{modality}_count"] = item["successful_count"]
        for label, source in (("ttft", "content_ttft_ms"), ("e2e", "e2e_ms")):
            for stat in ("mean", "p50", "p95", "p99"):
                values[f"{modality}_{label}_{stat}_ms"] = item[source][stat]
    for role in ("encoder", "pd"):
        gpu = row["gpu"][role]
        for stat in ("mean", "p50", "p95", "p99"):
            values[f"{role}_gpu_util_{stat}_pct"] = gpu["utilization_gpu"][stat]
            values[f"{role}_memory_util_{stat}_pct"] = gpu[
                "utilization_memory_pct"][stat]
            values[f"{role}_power_{stat}_w"] = gpu["power_draw_w"][stat]
        for stat in ("mean", "p50", "p95", "max"):
            values[f"{role}_memory_{stat}_mib"] = gpu["memory_used_mib"][stat]
        quality = gpu["telemetry_quality"]
        for output, source in (
            ("sample_density", "sample_density_ratio"),
            ("median_gap_ms", "median_gap_ms"),
            ("p95_gap_ms", "p95_gap_ms"),
            ("p99_gap_ms", "p99_gap_ms"),
            ("max_gap_ms", "max_gap_ms"),
            ("gap_warnings", "gaps_over_warning_threshold"),
            ("gap_failures", "gaps_over_failure_threshold"),
        ):
            values[f"{role}_gpu_{output}"] = quality[source]
    return values


def block_stats(values: list[float | int | None]) -> dict:
    observed = [float(value) for value in values if value is not None]
    return {"n": len(observed),
            "mean": mean(observed) if observed else None,
            "sample_sd": stdev(observed) if len(observed) > 1 else None,
            "median": percentile(observed, 50),
            "min": min(observed) if observed else None,
            "max": max(observed) if observed else None}


def paired_effect(a1: list[float], a5: list[float], *,
                  seed: int = FORMAL_BOOTSTRAP_SEED,
                  resamples: int = FORMAL_BOOTSTRAP_RESAMPLES) -> dict:
    require(len(a1) == len(a5) and bool(a1) and resamples > 0,
            "invalid paired block input")
    absolute = [five - one for one, five in zip(a1, a5)]
    relative = [(five - one) / one * 100 if one != 0 else None
                for one, five in zip(a1, a5)]
    rng = random.Random(seed)
    absolute_boot = []
    relative_boot = []
    relative_defined = all(value is not None for value in relative)
    for _ in range(resamples):
        indices = [rng.randrange(len(a1)) for _ in a1]
        absolute_boot.append(mean(absolute[index] for index in indices))
        if relative_defined:
            relative_boot.append(mean(relative[index] for index in indices))
    return {
        "n": len(a1), "a1_block_values": a1, "a5_block_values": a5,
        "absolute_change": absolute, "relative_change_pct": relative,
        "absolute_change_mean": mean(absolute),
        "absolute_change_sample_sd": stdev(absolute) if len(absolute) > 1 else None,
        "absolute_change_ci95_low": percentile(absolute_boot, 2.5),
        "absolute_change_ci95_high": percentile(absolute_boot, 97.5),
        "relative_change_pct_mean": mean(relative) if relative_defined else None,
        "relative_change_pct_ci95_low": (percentile(relative_boot, 2.5)
                                          if relative_defined else None),
        "relative_change_pct_ci95_high": (percentile(relative_boot, 97.5)
                                           if relative_defined else None),
    }


def analyze(suite: Path) -> dict:
    manifest = json.loads((suite / "suite_manifest.json").read_text(encoding="utf-8"))
    require(manifest["mode"] == "pilot" and
            manifest["status"] in ("complete", "analysis_failed"),
            "pilot suite not complete")
    ratio = manifest.get("target_ratio")
    require(isinstance(ratio, dict) and
            all(type(ratio.get(name)) is int and ratio[name] >= 1
                for name in ("image", "video")),
            "pilot target ratio must contain positive image/video counts")
    target_fraction = manifest.get("target_video_fraction")
    require(isinstance(target_fraction, (int, float)) and
            math.isclose(target_fraction,
                         ratio["video"] / (ratio["image"] + ratio["video"])),
            "pilot target video fraction mismatch")
    require(manifest.get("group_size") == ratio["image"] + ratio["video"],
            "pilot group size mismatch")
    require(manifest.get("config_env") == CONFIG,
            "suite A1/A5 environment declaration mismatch")
    results = []
    require(len(manifest["cells"]) == 2 * len(manifest["plans"]),
            "A1/A5 cell count incorrect")
    for plan in manifest["plans"]:
        pair = {}
        for config in ("A1", "A5"):
            matches = [c for c in manifest["cells"] if c["config"] == config
                       and c["rate"] == plan["rate"] and c["seed"] == plan["seed"]]
            require(len(matches) == 1 and matches[0]["success"],
                    f"missing/failed {config} cell at {plan['rate']}")
            cell = Path(matches[0]["path"])
            require(cell.parent == suite / plan["load_path"] and cell.name == config,
                    "cell path outside expected suite layout")
            pair[config] = validate_cell(cell, manifest, plan, config)
        require(pair["A1"]["scheduled_signature"] == pair["A5"]["scheduled_signature"],
                f"paired schedules differ at {plan['rate']}")
        require(pair["A1"]["measurement_modality_sequence"] ==
                pair["A5"]["measurement_modality_sequence"] and
                pair["A1"]["measurement_scheduled_image_count"] ==
                pair["A5"]["measurement_scheduled_image_count"] and
                pair["A1"]["measurement_scheduled_video_count"] ==
                pair["A5"]["measurement_scheduled_video_count"],
                f"paired measurement mix differs at {plan['rate']}")
        for config in ("A1", "A5"):
            pair[config].pop("scheduled_signature")
            pair[config].pop("measurement_modality_sequence")
            pair[config]["window_output_to_scheduled_arrival_ratio"] = (
                window_output_to_scheduled_arrival_ratio(
                    pair[config]["achieved_total_rps"],
                    pair[config]["scheduled_offered_rps"]))
            pair[config]["bottleneck_note"] = bottleneck_note(pair[config])
            results.append(pair[config])
    recommendations = {config: knee([r for r in results if r["config"] == config])
                       for config in ("A1", "A5")}
    analyzer_path = Path(__file__).resolve()
    return {"mode": "pilot", "target_ratio": ratio,
            "target_video_fraction": manifest["target_video_fraction"],
            "metric_definitions": {
                "achieved_total_rps":
                    "central-window successful completion/output throughput; "
                    "includes lead-in requests completed in [start, end)",
                "measurement_cohort_completion_rate":
                    "successful measurement-cohort requests / scheduled "
                    "measurement-cohort requests; completion may occur after the central window",
                "window_output_to_scheduled_arrival_ratio":
                    "central-window successful completions / measurement-window "
                    "scheduled arrivals; may exceed 1 when lead-in backlog drains",
                "measurement_window_arrivals":
                    "requests scheduled in [start, end), regardless of dispatch lag",
                "measurement_window_completions":
                    "successful requests completed in [start, end), regardless of cohort",
                "measurement_window_all_terminal_completions":
                    "all requests with completion timestamps in [start, end), "
                    "including failed requests",
                "outstanding_at_measurement_start":
                    "requests scheduled before start with no completion before start",
                "measurement_backlog_delta":
                    "outstanding at end minus outstanding at start",
                "flow_balance_residual":
                    "backlog_end - backlog_start - (scheduled arrivals - all "
                    "terminal completions), using [start, end) events; diagnostic only",
                "actual_dispatch_flow_residual":
                    "backlog_end - backlog_start - (actual dispatches - all "
                    "terminal completions); may differ because backlog uses schedule time",
            },
            "analyzer_source": {"path": str(analyzer_path),
                                "sha256": hashlib.sha256(analyzer_path.read_bytes()).hexdigest()},
            "measurement_mix_warning_policy": manifest.get("measurement_mix_warning_policy"),
            "percentile_method": "linear rank (n-1)*p",
            "run_summaries": results, "candidate_knees": recommendations,
            "recommendation_label": "pilot recommendation only"}


def analyze_formal(suite: Path) -> dict:
    manifest = json.loads((suite / "suite_manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("mode") == "formal" and
            manifest.get("status") in ("complete", "analysis_failed"),
            "Formal suite is not complete")
    repetitions = manifest.get("repetitions")
    loads = manifest.get("offered_rps_list")
    require(type(repetitions) is int and repetitions > 0 and
            isinstance(loads, list) and bool(loads) and
            len(loads) == len(set(loads)) and all(rate > 0 for rate in loads),
            "Formal repetition/load declaration invalid")
    require(manifest.get("seed_stride") == FORMAL_SEED_STRIDE and
            type(manifest.get("base_seed")) is int and
            manifest.get("selected_configs") == ["A1", "A5"],
            "Formal seed/config declaration invalid")
    ratio = manifest.get("target_ratio")
    require(isinstance(ratio, dict) and
            all(type(ratio.get(key)) is int and ratio[key] > 0
                for key in ("image", "video")) and
            manifest.get("group_size") == ratio["image"] + ratio["video"] and
            math.isclose(manifest.get("target_video_fraction"),
                         ratio["video"] / (ratio["image"] + ratio["video"])),
            "Formal request mix declaration invalid")
    require(manifest.get("config_env") == CONFIG and
            manifest.get("diagnostic") is False and
            manifest.get("keep_ec_artifacts") is False and
            manifest.get("gpu_interval_ms") == 200 and
            manifest.get("max_tokens") == 32,
            "Formal controlled configuration invalid")
    require(set(manifest.get("vllm_environment_by_config", {})) == {"A1", "A5"},
            "Formal VLLM environment declaration missing")
    current_sources = source_hashes()
    declared_sources = manifest.get("sources", {})
    require(set(current_sources) == set(declared_sources) and
            all(current_sources[name]["sha256"] == declared_sources[name]["sha256"]
                for name in current_sources),
            "Formal suite source hash drift")
    runtime_declared = manifest.get("runtime_sources", {})
    require(set(runtime_declared.get("files", {})) == set(RUNTIME_CRITICAL_SOURCES),
            "Formal runtime source declaration incomplete")
    runtime_current = runtime_source_sync(
        current_sources, Path(runtime_declared["site_packages"]))
    require(runtime_current["pinned_runtime_exceptions"] ==
            runtime_declared.get("pinned_runtime_exceptions"),
            "Formal pinned runtime exception declaration mismatch")
    require(all(runtime_current["files"][name] ==
                runtime_declared["files"][name]
                for name in RUNTIME_CRITICAL_SOURCES),
            "Formal runtime source provenance drift")
    media = manifest.get("media", {})
    media_provenance = manifest.get("media_provenance", {})
    require(media.get("video") == media_provenance.get("video", {}).get("path") and
            media.get("images") == [item["path"] for item in
                                    media_provenance.get("images", [])] and
            media_provenance.get("model", {}).get("argument") == manifest.get("model"),
            "Formal media/model provenance declaration mismatch")

    plans = manifest.get("plans", [])
    require(len(plans) == repetitions * len(loads),
            "Formal block/load plan count incorrect")
    expected_sequence = []
    for repetition_index in range(repetitions):
        for load_index, rate in enumerate(loads):
            plan = plans[repetition_index * len(loads) + load_index]
            order = formal_config_order(repetition_index, load_index)
            expected_path = (f"block_{repetition_index + 1:02d}/"
                             f"load_{load_index + 1:02d}_{rate:g}rps")
            require(plan["block_index"] == repetition_index + 1 and
                    plan["load_index"] == load_index + 1 and
                    plan["rate"] == rate and
                    plan["seed"] == formal_seed(manifest["base_seed"],
                                                repetition_index, load_index) and
                    plan["order"] == order and
                    plan["load_path"] == expected_path,
                    "Formal plan identity/seed/order mismatch")
            specs = make_schedule(rate, manifest["timing"]["lead_s"],
                                  manifest["timing"]["measure_s"],
                                  manifest["timing"]["trailing_s"],
                                  plan["seed"], media["images"], media["video"],
                                  ratio["image"], ratio["video"])
            measurement = [item for item in specs if item["cohort"] == "measurement"]
            require(plan["schedule_sha256"] == schedule_digest(specs) and
                    plan["scheduled_offsets_s"] == [item["scheduled_offset_s"]
                                                    for item in specs] and
                    plan["expected_requests"] == len(specs) and
                    plan["expected_measurement_requests"] == len(measurement) and
                    plan["expected_measurement_images"] == sum(
                        item["modality"] == "image" for item in measurement) and
                    plan["expected_measurement_videos"] == sum(
                        item["modality"] == "video" for item in measurement),
                    "Formal manifest schedule cannot be reproduced")
            expected_sequence.extend((plan, config) for config in order)
    cells = manifest.get("cells", [])
    require(len(cells) == len(expected_sequence),
            "Formal missing or extra cell")
    run_summaries = []
    paired_blocks = []
    for plan_index, plan in enumerate(plans):
        pair = {}
        for order_index, config in enumerate(plan["order"]):
            record = cells[2 * plan_index + order_index]
            require((record["block_index"], record["load_index"], record["rate"],
                     record["seed"], record["config"]) ==
                    (plan["block_index"], plan["load_index"], plan["rate"],
                     plan["seed"], config),
                    "Formal cell execution order/identity mismatch")
            cell = (suite / plan["load_path"] / config).resolve()
            require(Path(record["path"]).resolve() == cell and cell.is_dir() and
                    record.get("success") is True and
                    record.get("valid_formal_sample") is True and
                    record.get("source_freeze_verified") is True and
                    record.get("started_at_utc") and record.get("ended_at_utc"),
                    "Formal cell missing, invalid, or path mismatch")
            metadata = json.loads((cell / "metadata.json").read_text(encoding="utf-8"))
            require(record["benchmark_returncode"] == metadata["benchmark_returncode"]
                    and record["sampler_returncode"] == metadata["sampler_returncode"]
                    and record["shutdown"] == metadata["shutdown"]
                    and record["ec_cleanup"] == metadata["ec_cleanup"],
                    "Formal cell manifest/metadata execution mismatch")
            result = validate_cell(cell, manifest, plan, config)
            validate_formal_run_timing(cell, manifest["timing"])
            validate_formal_cell_result(
                result, metadata, manifest["gpu_mapping"],
                manifest["vllm_environment_by_config"][config])
            formal_gpu_extras(cell, result)
            result["window_output_to_scheduled_arrival_ratio"] = (
                window_output_to_scheduled_arrival_ratio(
                    result["achieved_total_rps"], result["scheduled_offered_rps"]))
            result["block_index"] = plan["block_index"]
            result["load_index"] = plan["load_index"]
            result["cell_path"] = str(cell)
            result["started_at_utc"] = record["started_at_utc"]
            result["ended_at_utc"] = record["ended_at_utc"]
            pair[config] = result
        require(pair["A1"]["seed"] == pair["A5"]["seed"] == plan["seed"] and
                pair["A1"]["scheduled_signature"] == pair["A5"]["scheduled_signature"] and
                pair["A1"]["measurement_modality_sequence"] ==
                pair["A5"]["measurement_modality_sequence"],
                "Formal paired schedule/modality/seed mismatch")
        for config in ("A1", "A5"):
            pair[config].pop("scheduled_signature")
            pair[config].pop("measurement_modality_sequence")
            pair[config]["metrics"] = formal_metric_values(pair[config])
            run_summaries.append(pair[config])
        paired_blocks.append({"block_index": plan["block_index"],
                              "load_index": plan["load_index"],
                              "offered_rps": plan["rate"], "seed": plan["seed"],
                              "order": plan["order"],
                              "A1": pair["A1"]["metrics"],
                              "A5": pair["A5"]["metrics"]})
    require(len(run_summaries) == 2 * repetitions * len(loads),
            "Formal run summary count incorrect")
    metric_names = list(run_summaries[0]["metrics"])
    aggregate = []
    effects = []
    for load_index, rate in enumerate(loads, start=1):
        selected = [item for item in run_summaries
                    if item["load_index"] == load_index]
        by_config = {config: sorted(
            (item for item in selected if item["config"] == config),
            key=lambda item: item["block_index"])
                     for config in ("A1", "A5")}
        require(all(len(items) == repetitions for items in by_config.values()),
                "Formal aggregate missing a paired block")
        for config, items in by_config.items():
            aggregate.append({"load_index": load_index, "offered_rps": rate,
                              "config": config, "n": repetitions,
                              "metrics": {name: block_stats([
                                  item["metrics"][name] for item in items])
                                  for name in metric_names}})
        for metric in PAIRED_METRICS:
            a1 = [item["metrics"][metric] for item in by_config["A1"]]
            a5 = [item["metrics"][metric] for item in by_config["A5"]]
            require(all(value is not None for value in a1 + a5),
                    f"Formal paired metric missing: {metric}")
            effects.append({"load_index": load_index, "offered_rps": rate,
                            "metric": metric,
                            **paired_effect(a1, a5)})
    return {
        "mode": "formal", "status": "validated",
        "target_ratio": ratio, "offered_rps_list": loads,
        "repetitions": repetitions,
        "statistical_unit": "paired block/run, not individual request",
        "tail_aggregation": "run-level percentiles are block observations; no request pooling",
        "bootstrap": {"seed": FORMAL_BOOTSTRAP_SEED,
                      "resamples": FORMAL_BOOTSTRAP_RESAMPLES,
                      "resampling_unit": "paired block",
                      "ci_method": "percentile 2.5/97.5 of bootstrap mean paired changes"},
        "metric_definitions": {
            "achieved_total_rps": "successful completions in central window / measurement duration; includes lead-in",
            "measurement_cohort_completion_rate": "successful measurement-cohort requests / scheduled measurement-cohort requests",
            "window_output_to_scheduled_arrival_ratio": "central-window output / scheduled measurement-window arrivals; may exceed 1",
            "measurement_backlog_delta": "outstanding at measurement end minus outstanding at start",
            "tail_latency": "per-run request percentile, then paired block-level aggregation",
            "relative_change_pct": "(A5 - A1) / A1 * 100; null if any paired A1 denominator is zero",
        },
        "provenance_validation": {
            "runtime_source_policy_validated": True,
            "exact_match_file_count": sum(
                item["policy"] == "exact_match"
                for item in runtime_current["files"].values()),
            "pinned_runtime_exception_count": len(
                runtime_current["pinned_runtime_exceptions"]),
            "pinned_runtime_exceptions": runtime_current[
                "pinned_runtime_exceptions"],
            "repo_sources": declared_sources,
            "runtime_sources": runtime_declared,
            "media_provenance": media_provenance,
            "git_at_suite_start": manifest["git"],
        },
        "run_summaries": run_summaries,
        "paired_blocks": paired_blocks,
        "aggregate": aggregate,
        "paired_effects": effects,
    }


def self_test() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 95) == 3.85
    assert percentile([], 95) is None
    assert success({"http_status": 200, "stream_completed": True,
                    "timeout": False, "error": None, "content_ttft_ms": 1,
                    "completion_perf": 2})
    assert not success({"http_status": None, "stream_completed": False,
                        "timeout": True, "error": "deadline",
                        "content_ttft_ms": None, "completion_perf": None})
    ok = {"http_status": 200, "stream_completed": True,
          "timeout": False, "error": None, "content_ttft_ms": 1,
          "completion_perf": 10, "modality": "image"}
    failed = {**ok, "http_status": 500, "completion_perf": 15,
              "stream_completed": False, "modality": "video"}
    timed_out = {**ok, "timeout": True, "completion_perf": 19,
                 "stream_completed": False, "modality": "video"}
    boundary = {**ok, "completion_perf": 20}
    assert completion_counts([ok, failed, timed_out, boundary], 10, 20) == {
        "total": 1, "image": 1, "video": 0}
    assert request_accounting([ok, failed, timed_out, boundary]) == {
        "failure_count": 2, "timeout_count": 1, "incomplete_count": 2}
    sends = [
        {"cohort": "measurement", "modality": "video", "actual_send_perf": 21},
        {"cohort": "measurement", "modality": "image", "actual_send_perf": 11},
        {"cohort": "lead_in", "modality": "image", "actual_send_perf": 12},
        {"cohort": "lead_in", "modality": "video", "actual_send_perf": 13},
    ]
    assert send_rate_counts(sends, 10, 20) == {
        "measurement_cohort_dispatched": 2,
        "actual_send_window_total": 3,
        "actual_send_window_image": 2,
        "actual_send_window_video": 1,
    }
    self_test_measurement_flow_balance()
    for images, videos in ((4, 1), (1, 1), (1, 2)):
        cohort = ([{"cohort": "measurement", "modality": "image"}] * images +
                  [{"cohort": "measurement", "modality": "video"}] * videos)
        mix = measurement_mix(cohort, images, videos)
        assert mix["measurement_scheduled_image_count"] == images
        assert mix["measurement_scheduled_video_count"] == videos
        assert math.isclose(mix["measurement_actual_video_fraction"],
                            videos / (images + videos))
        assert mix["measurement_mix_warning"] is None
    boundary_skew = ([{"cohort": "measurement", "modality": "image"}] * 12 +
                     [{"cohort": "measurement", "modality": "video"}])
    assert measurement_mix(boundary_skew, 4, 1)["measurement_mix_warning"]
    self_test_gpu_telemetry_quality()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            analyze(Path(tmp))
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("malformed suite accepted")
    base = {"scheduled_offered_rps": 1, "achieved_total_rps": 1,
            "offered_rps": 1, "measurement_backlog_delta": 0,
            "modality": {m: {k: {"p95": 1, "p99": 1}
            for k in ("content_ttft_ms", "e2e_ms")} for m in ("image", "video")}}
    series = [base]
    for offered, achieved in ((2, 1.2), (3, 1.3)):
        series.append({**base, "scheduled_offered_rps": offered,
                       "offered_rps": offered, "achieved_total_rps": achieved,
                       "measurement_backlog_delta": offered})
    assert knee(series)["offered_rps"] == 2
    assert knee(series)["candidate_diagnostics"]["measurement_backlog_delta"] == 2
    assert knee(series[:2]) is None
    for images, videos in ((4, 1), (1, 1), (1, 2)):
        synthetic_suite_test(images, videos)
    synthetic_formal_suite_test()


def self_test_measurement_flow_balance() -> None:
    def row(scheduled: float, completed: float | None,
            successful: bool = True) -> dict:
        return {"scheduled_send_perf": scheduled, "actual_send_perf": scheduled,
                "completion_perf": completed, "modality": "image",
                "cohort": "lead_in" if scheduled < 10 else "measurement",
                "http_status": 200 if successful else 500,
                "stream_completed": successful, "timeout": False,
                "error": None if successful else "failure", "content_ttft_ms": 1}

    # A lead-in completion increases central-window output without a matching
    # measurement-window arrival. The cohort completion rate is still 1.0.
    draining = [row(9, 11), row(12, 18)]
    flow = measurement_flow_balance(draining, 10, 20)
    assert flow["outstanding_at_measurement_start"] == 1
    assert flow["outstanding_at_measurement_end"] == 0
    assert flow["measurement_backlog_delta"] == -1
    assert flow["measurement_window_arrivals"] == 1
    assert flow["measurement_window_completions"] == 2
    assert flow["flow_balance_residual"] == 0
    output_rps = completion_counts(draining, 10, 20)["total"] / 10
    cohort_rate = sum(success(r) for r in draining if r["cohort"] == "measurement") / 1
    assert output_rps == .2 and cohort_rate == 1.0
    assert window_output_to_scheduled_arrival_ratio(output_rps, .1) == 2.0

    growing = measurement_flow_balance([row(12, 21), row(13, None)], 10, 20)
    assert growing["measurement_backlog_delta"] == 2
    assert growing["outstanding_at_measurement_end"] == 2
    assert growing["flow_balance_residual"] == 0

    steady = measurement_flow_balance([row(12, 18)], 10, 20)
    assert steady["measurement_backlog_delta"] == 0
    assert steady["flow_balance_residual"] == 0

    failed = measurement_flow_balance([row(12, 18, successful=False)], 10, 20)
    assert failed["measurement_window_completions"] == 0
    assert failed["measurement_window_failed_completions"] == 1
    assert failed["measurement_window_all_terminal_completions"] == 1
    assert failed["flow_balance_residual"] == 0

    # Exact boundaries: a completion at start drains start backlog; a
    # completion at end remains in end backlog and is outside this window.
    boundaries = measurement_flow_balance([row(9, 10), row(12, 20)], 10, 20)
    assert boundaries["outstanding_at_measurement_start"] == 1
    assert boundaries["outstanding_at_measurement_end"] == 1
    assert boundaries["measurement_window_completions"] == 1
    assert boundaries["flow_balance_residual"] == 0

    delayed = [row(9, 11)]
    delayed[0]["actual_send_perf"] = 10.5
    shifted = measurement_flow_balance(delayed, 10, 20)
    assert shifted["flow_balance_residual"] == 0
    assert shifted["actual_dispatch_flow_residual"] == -1


def self_test_gpu_telemetry_quality() -> None:
    start, end = 10.0, 30.0

    def samples_for(interval_ms: int) -> list[dict]:
        step = interval_ms / 1000
        count = round((end - start) / step)
        return [{"role": "encoder",
                 "monotonic_timestamp": round(start - step + i * step, 9),
                 "utilization_gpu_pct": 50, "memory_used_mib": 100}
                for i in range(count + 3)]

    def expect_failure(samples: list[dict], interval_ms: int,
                       message: str) -> None:
        try:
            gpu_interval(samples, "encoder", start, end,
                         interval_ms=interval_ms)
        except ValueError as exc:
            assert message in str(exc), str(exc)
        else:
            raise AssertionError(f"GPU telemetry accepted: expected {message}")

    for interval_ms in (200, 250):
        normal = samples_for(interval_ms)
        quality = gpu_interval(normal, "encoder", start, end,
                               interval_ms=interval_ms)["telemetry_quality"]
        assert quality["telemetry_warning"] is None
        assert quality["gaps_over_warning_threshold"] == 0
        assert quality["gaps_over_failure_threshold"] == 0
        assert quality["sample_density_ratio"] >= .99
        assert math.isclose(quality["median_gap_ms"], interval_ms, abs_tol=1e-5)

        step = interval_ms / 1000
        warning_samples = [s for s in normal if not (
            14 + step - 1e-9 <= s["monotonic_timestamp"] <=
            14 + 4 * step + 1e-9)]
        quality = gpu_interval(warning_samples, "encoder", start, end,
                               interval_ms=interval_ms)["telemetry_quality"]
        assert quality["gaps_over_warning_threshold"] == 1
        assert quality["gaps_over_failure_threshold"] == 0
        assert quality["telemetry_warning"]
        assert math.isclose(quality["max_gap_ms"], 5 * interval_ms,
                            abs_tol=1e-5)

        failure_samples = [s for s in normal if not (
            14 + step - 1e-9 <= s["monotonic_timestamp"] <=
            14 + 10 * step + 1e-9)]
        expect_failure(failure_samples, interval_ms, "gap(s) above")

        slow = [{"role": "encoder", "monotonic_timestamp": round(9.8 + i *
                 (2.25 * step), 9), "utilization_gpu_pct": 50,
                 "memory_used_mib": 100}
                for i in range(math.ceil((end - 9.8) / (2.25 * step)) + 1)]
        expect_failure(slow, interval_ms, "median cadence")

        sparse = [s for s in normal if not (
            start <= s["monotonic_timestamp"] < end and
            round((s["monotonic_timestamp"] - start) / step) % 4 == 0)]
        expect_failure(sparse, interval_ms, "sample density")

        expect_failure([s for s in normal if s["monotonic_timestamp"] > start],
                       interval_ms, "starts after measurement")
        expect_failure([s for s in normal if s["monotonic_timestamp"] < end],
                       interval_ms, "stops before measurement end")


def synthetic_suite_test(images_per_group: int, videos_per_group: int) -> None:
    with tempfile.TemporaryDirectory(prefix="e3_analysis_test_") as temporary:
        suite = Path(temporary)
        media = {"images": ["/tmp/image.jpg"], "video": "/tmp/video.mp4"}
        plan = {"rate": 10.0, "seed": 42, "load_path": "load_01_10rps"}
        timing = {"lead_s": 1.0, "measure_s": 2.0, "trailing_s": 1.0,
                  "drain_s": 10.0}
        specs = make_schedule(plan["rate"], 1, 2, 1, 42,
                              media["images"], media["video"],
                              images_per_group, videos_per_group)
        plan["expected_requests"] = len(specs)
        plan["expected_measurement_requests"] = sum(
            r["cohort"] == "measurement" for r in specs)
        plan["expected_measurement_images"] = sum(
            r["cohort"] == "measurement" and r["modality"] == "image"
            for r in specs)
        plan["expected_measurement_videos"] = sum(
            r["cohort"] == "measurement" and r["modality"] == "video"
            for r in specs)
        mapping = {role: {"physical_index": index, "uuid": f"GPU-{index}"}
                   for role, index in (("encoder", 0), ("pd", 1))}
        manifest = {"mode": "pilot", "status": "complete", "plans": [plan],
                    "timing": timing, "media": media, "gpu_interval_ms": 200,
                    "target_ratio": {"image": images_per_group,
                                     "video": videos_per_group},
                    "group_size": images_per_group + videos_per_group,
                    "target_video_fraction": videos_per_group /
                    (images_per_group + videos_per_group),
                    "config_env": CONFIG,
                    "cells": []}
        for config in ("A1", "A5"):
            cell = suite / plan["load_path"] / config
            cell.mkdir(parents=True)
            rows = []
            for spec in specs:
                row = dict(spec)
                scheduled = 100 + row["scheduled_offset_s"]
                row.update({
                    "scheduled_send_perf": scheduled,
                    "scheduled_send_wall": 1000 + row["scheduled_offset_s"],
                    "actual_send_perf": scheduled, "actual_send_wall": 1000 + row["scheduled_offset_s"],
                    "dispatch_lag_ms": 0, "http_status": 200, "error": None,
                    "stream_completed": True, "timeout": False,
                    "first_sse_perf": scheduled + .01,
                    "first_content_perf": scheduled + .05,
                    "content_ttft_ms": 50, "total_latency_ms": 100,
                    "completion_perf": scheduled + .1,
                })
                rows.append(row)
            (cell / "requests.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            with (cell / "requests.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["request_id"])
                writer.writeheader()
                writer.writerows({"request_id": r["request_id"]} for r in rows)
            (cell / "metadata.json").write_text(json.dumps({
                "success": True, "ec_cleanup": True,
                "shutdown": {"process_group_gone": True, "ports_closed": True},
                "config": config, "seed": 42, "offered_rps": 10.0,
                "environment": CONFIG[config], "gpu_mapping": mapping,
            }), encoding="utf-8")
            (cell / "run_summary.json").write_text(json.dumps({
                "request_count": len(rows), "client_concurrency_gate": False,
                "cache_busting": "unique per-media chat content-part uuid",
                "target_ratio": manifest["target_ratio"],
                "group_size": manifest["group_size"],
                "target_video_fraction": manifest["target_video_fraction"],
                "measure_s": 2.0, "start_perf": 100, "start_wall": 1000,
                "measurement_start_perf": 101, "measurement_end_perf": 103,
                "arrival_stop_perf": 104, "drain_end_perf": 104.1,
                "drain_duration_s": .1,
                "outstanding_at_measurement_end": outstanding_at(rows, 103),
                "outstanding_at_arrival_stop": 0,
                "outstanding_at_drain_cutoff": 0, "timeout_count": 0,
                "incomplete_count": 0,
            }), encoding="utf-8")
            with (cell / "gpu_samples.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "role", "monotonic_timestamp", "physical_gpu_index",
                    "gpu_uuid", "utilization_gpu_pct", "memory_used_mib"])
                writer.writeheader()
                for i in range(23):
                    for role in ("encoder", "pd"):
                        writer.writerow({"role": role,
                                         "monotonic_timestamp": 99.8 + .2 * i,
                                         "physical_gpu_index": mapping[role]["physical_index"],
                                         "gpu_uuid": mapping[role]["uuid"],
                                         "utilization_gpu_pct": 50,
                                         "memory_used_mib": 100})
            manifest["cells"].append({"config": config, "rate": 10.0,
                                      "seed": 42, "path": str(cell), "success": True})
        (suite / "suite_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        result = analyze(suite)
        expected = completion_counts(rows, 101, 103)["total"] / 2
        assert len(result["run_summaries"]) == 2
        assert all(r["achieved_total_rps"] == expected for r in result["run_summaries"])
        assert all(r["outstanding_at_measurement_start"] == outstanding_at(rows, 101)
                   and r["outstanding_at_measurement_end"] == outstanding_at(rows, 103)
                   and r["measurement_backlog_delta"] ==
                   outstanding_at(rows, 103) - outstanding_at(rows, 101)
                   and r["flow_balance_residual"] == 0
                   for r in result["run_summaries"])
        assert all(r["measurement_scheduled_image_count"] ==
                   plan["expected_measurement_images"] and
                   r["measurement_scheduled_video_count"] ==
                   plan["expected_measurement_videos"] for r in result["run_summaries"])
        malformed_manifest = dict(manifest)
        malformed_manifest["target_ratio"] = {"image": 0, "video": videos_per_group}
        (suite / "suite_manifest.json").write_text(
            json.dumps(malformed_manifest), encoding="utf-8")
        try:
            analyze(suite)
        except ValueError:
            pass
        else:
            raise AssertionError("zero-image target ratio accepted")
        (suite / "suite_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8")
        bad = suite / plan["load_path"] / "A5" / "requests.jsonl"
        damaged = [json.loads(line) for line in bad.read_text(encoding="utf-8").splitlines()]
        damaged[1]["media_uuid"] = damaged[0]["media_uuid"]
        bad.write_text("".join(json.dumps(r) + "\n" for r in damaged), encoding="utf-8")
        try:
            analyze(suite)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed paired cell accepted")


def synthetic_formal_suite_test() -> None:
    from unittest.mock import patch
    import run_e3_sustained_load as runner

    with tempfile.TemporaryDirectory(prefix="e3_formal_test_") as temporary:
        suite = Path(temporary) / "suite"
        suite.mkdir()
        image = Path(temporary) / "image.jpg"
        video = Path(temporary) / "video.mp4"
        image.write_bytes(b"image")
        video.write_bytes(b"video")
        model = Path(temporary) / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        args = argparse.Namespace(rates=[10.0, 12.0, 14.0], repetitions=5,
                                  seed=20260923, lead_s=1.0, measure_s=2.0,
                                  trailing_s=1.0, images=[image], video=video,
                                  images_per_group=1, videos_per_group=1)
        plans = formal_plans(args)
        sources = source_hashes()
        site = Path(temporary) / "site-packages"
        fixture_marker = b"validated deployed runtime fixture"
        for name in RUNTIME_CRITICAL_SOURCES:
            target = site / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(
                fixture_marker if name in runner.PINNED_RUNTIME_EXCEPTIONS else
                Path(sources[name]["path"]).read_bytes())

        actual_file_sha256 = runner.file_sha256

        def fixture_sha256(path: Path) -> str:
            for name, exception in runner.PINNED_RUNTIME_EXCEPTIONS.items():
                if (path == site / name and path.is_file() and
                        path.read_bytes() == fixture_marker):
                    return exception["runtime_sha256"]
            return actual_file_sha256(path)

        def with_runtime_fixture(operation):
            with patch.object(runner, "file_sha256",
                              side_effect=fixture_sha256):
                return operation()

        runtime = with_runtime_fixture(lambda: runtime_source_sync(sources, site))
        assert len(runtime["files"]) == len(RUNTIME_CRITICAL_SOURCES) == 20
        assert set(runtime["files"]) == set(RUNTIME_CRITICAL_SOURCES)
        mapping = {role: {"physical_index": index, "uuid": f"GPU-{index}"}
                   for role, index in (("encoder", 2), ("pd", 3))}
        media = {"images": [str(image)], "video": str(video)}
        manifest = {
            "mode": "formal", "status": "complete", "repetitions": 5,
            "offered_rps_list": args.rates, "base_seed": args.seed,
            "seed_stride": FORMAL_SEED_STRIDE, "selected_configs": ["A1", "A5"],
            "target_ratio": {"image": 1, "video": 1}, "group_size": 2,
            "target_video_fraction": .5, "config_env": CONFIG,
            "vllm_environment_by_config": CONFIG,
            "diagnostic": False, "keep_ec_artifacts": False,
            "gpu_interval_ms": 200, "max_tokens": 32,
            "timing": {"lead_s": 1.0, "measure_s": 2.0,
                       "trailing_s": 1.0, "drain_s": 10.0},
            "model": str(model), "media": media,
            "media_provenance": {
                "video": {"path": str(video), "size_bytes": video.stat().st_size,
                          "sha256": file_sha256(video)},
                "images": [{"path": str(image), "size_bytes": image.stat().st_size,
                            "sha256": file_sha256(image)}],
                "model": {"argument": str(model), "resolved_path": str(model),
                          "config_json_sha256": file_sha256(model / "config.json")}},
            "sources": sources, "runtime_sources": runtime, "git": {"commit": "fixture"},
            "gpu_mapping": mapping, "plans": plans, "cells": [],
        }
        for plan in plans:
            specs = make_schedule(plan["rate"], 1, 2, 1, plan["seed"],
                                  media["images"], media["video"], 1, 1)
            for config in plan["order"]:
                cell = suite / plan["load_path"] / config
                cell.mkdir(parents=True)
                ttft_ms = 50 + 10 * plan["block_index"] + (5 if config == "A5" else 0)
                e2e_ms = ttft_ms + 50
                rows = []
                for spec in specs:
                    row = dict(spec)
                    scheduled = 100 + row["scheduled_offset_s"]
                    row.update({
                        "scheduled_send_perf": scheduled,
                        "scheduled_send_wall": 1000 + row["scheduled_offset_s"],
                        "actual_send_perf": scheduled,
                        "actual_send_wall": 1000 + row["scheduled_offset_s"],
                        "dispatch_lag_ms": 0, "http_status": 200, "error": None,
                        "stream_completed": True, "timeout": False,
                        "first_sse_perf": scheduled + .01,
                        "first_content_perf": scheduled + ttft_ms / 1000,
                        "content_ttft_ms": ttft_ms,
                        "total_latency_ms": e2e_ms,
                        "completion_perf": scheduled + e2e_ms / 1000,
                    })
                    rows.append(row)
                (cell / "requests.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                with (cell / "requests.csv").open(
                        "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["request_id"])
                    writer.writeheader()
                    writer.writerows({"request_id": row["request_id"]} for row in rows)
                metadata = {
                    "success": True, "failure": None,
                    "benchmark_returncode": 0, "sampler_returncode": 0,
                    "ec_cleanup": True, "diagnostic": False,
                    "keep_ec_artifacts": False, "selected_configs": ["A1", "A5"],
                    "shutdown": {"process_group_gone": True, "ports_closed": True},
                    "serving_healthy_before_shutdown": {
                        "encoder": True, "pd": True, "proxy": True},
                    "config": config, "seed": plan["seed"],
                    "offered_rps": plan["rate"], "environment": CONFIG[config],
                    "gpu_mapping": mapping,
                }
                (cell / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                (cell / "run_summary.json").write_text(json.dumps({
                    "request_count": len(rows), "client_concurrency_gate": False,
                    "cache_busting": "unique per-media chat content-part uuid",
                    "target_ratio": manifest["target_ratio"], "group_size": 2,
                    "target_video_fraction": .5, "measure_s": 2.0,
                    "start_perf": 100, "start_wall": 1000,
                    "measurement_start_perf": 101, "measurement_end_perf": 103,
                    "arrival_stop_perf": 104, "drain_end_perf": 105,
                    "drain_duration_s": 1.0,
                    "outstanding_at_measurement_end": outstanding_at(rows, 103),
                    "outstanding_at_arrival_stop": outstanding_at(rows, 104),
                    "outstanding_at_drain_cutoff": outstanding_at(rows, 105),
                    "timeout_count": 0, "incomplete_count": 0,
                }), encoding="utf-8")
                with (cell / "gpu_samples.csv").open(
                        "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=[
                        "role", "monotonic_timestamp", "physical_gpu_index",
                        "gpu_uuid", "utilization_gpu_pct", "utilization_memory_pct",
                        "memory_used_mib", "power_draw_w"])
                    writer.writeheader()
                    for i in range(28):
                        for role in ("encoder", "pd"):
                            writer.writerow({
                                "role": role,
                                "monotonic_timestamp": round(99.8 + .2 * i, 9),
                                "physical_gpu_index": mapping[role]["physical_index"],
                                "gpu_uuid": mapping[role]["uuid"],
                                "utilization_gpu_pct": 50,
                                "utilization_memory_pct": 25,
                                "memory_used_mib": 100, "power_draw_w": 150})
                manifest["cells"].append({
                    "block_index": plan["block_index"],
                    "load_index": plan["load_index"], "rate": plan["rate"],
                    "seed": plan["seed"], "config": config, "path": str(cell),
                    "started_at_utc": "2026-09-23T00:00:00Z",
                    "ended_at_utc": "2026-09-23T00:00:01Z",
                    "success": True, "valid_formal_sample": True,
                    "source_freeze_verified": True,
                    "benchmark_returncode": 0, "sampler_returncode": 0,
                    "shutdown": metadata["shutdown"], "ec_cleanup": True,
                })
        manifest_path = suite / "suite_manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = with_runtime_fixture(lambda: analyze_formal(suite))
        provenance = result["provenance_validation"]
        assert provenance["runtime_source_policy_validated"] is True
        assert provenance["exact_match_file_count"] == 18
        assert provenance["pinned_runtime_exception_count"] == 2
        assert len(provenance["pinned_runtime_exceptions"]) == 2
        counts = write_formal_outputs(suite, result)
        assert counts == {"run_rows": 30, "aggregate_rows": 6,
                          "paired_effect_rows": 3 * len(PAIRED_METRICS)}
        output = suite / "analysis"
        assert len(json.loads((output / "e3_formal_analysis.json").read_text())[
            "run_summaries"]) == 30
        for name, expected in (("e3_formal_run_summary.csv", 30),
                               ("e3_formal_aggregate.csv", 6),
                               ("e3_formal_paired_effects.csv", 3 * len(PAIRED_METRICS))):
            with (output / name).open(newline="", encoding="utf-8") as handle:
                assert len(list(csv.DictReader(handle))) == expected
        p95 = [item["metrics"]["image_ttft_p95_ms"] for item in
               result["run_summaries"] if item["load_index"] == 1 and
               item["config"] == "A1"]
        summary = next(item for item in result["aggregate"] if
                       item["load_index"] == 1 and item["config"] == "A1")
        assert summary["metrics"]["image_ttft_p95_ms"]["mean"] == mean(p95)
        effect = paired_effect([1, 1, 1, 1, 1], [1, 1, 1, 1, 1001],
                               resamples=100)
        assert effect == paired_effect([1, 1, 1, 1, 1], [1, 1, 1, 1, 1001],
                                       resamples=100)
        assert effect["n"] == 5 and effect["absolute_change_mean"] == 200
        assert effect["absolute_change"][-1] == 1000
        zero = paired_effect([0, 1], [1, 2], resamples=100)
        assert zero["relative_change_pct"][0] is None
        assert zero["relative_change_pct_mean"] is None
        assert zero["relative_change_pct_ci95_low"] is None

        def reject_manifest(change, message: str) -> None:
            original = manifest_path.read_text(encoding="utf-8")
            damaged = json.loads(original)
            change(damaged)
            manifest_path.write_text(json.dumps(damaged), encoding="utf-8")
            try:
                try:
                    with_runtime_fixture(lambda: analyze_formal(suite))
                except (ValueError, RuntimeError) as exc:
                    assert message in str(exc), str(exc)
                else:
                    raise AssertionError(f"malformed Formal manifest accepted: {message}")
            finally:
                manifest_path.write_text(original, encoding="utf-8")

        def reject_file(path: Path, change, message: str) -> None:
            original = path.read_bytes()
            try:
                change(path)
                try:
                    with_runtime_fixture(lambda: analyze_formal(suite))
                except (ValueError, RuntimeError) as exc:
                    assert message in str(exc), str(exc)
                else:
                    raise AssertionError(f"malformed Formal cell accepted: {message}")
            finally:
                path.write_bytes(original)

        reject_manifest(lambda item: item["cells"].pop(), "missing or extra cell")
        reject_manifest(lambda item: item["cells"][0].__setitem__("seed", 0),
                        "cell execution order/identity")
        reject_manifest(lambda item: item["cells"][0].__setitem__("config", "A5"),
                        "cell execution order/identity")
        reject_manifest(lambda item: item["sources"][next(iter(item["sources"]))]
                        .__setitem__("sha256", "drift"), "source hash drift")
        reject_manifest(
            lambda item: item["runtime_sources"]["pinned_runtime_exceptions"][0]
            .__setitem__("reason", "drift"),
            "Formal pinned runtime exception declaration mismatch")
        first_a5 = suite / plans[0]["load_path"] / "A5"

        def damage_schedule(path: Path) -> None:
            lines = path.read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[0])
            row["media_uuid"] = "different"
            lines[0] = json.dumps(row)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        reject_file(first_a5 / "requests.jsonl", damage_schedule,
                    "schedule field media_uuid mismatch")

        def damage_request(path: Path) -> None:
            lines = path.read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[0])
            row["http_status"] = 500
            lines[0] = json.dumps(row)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        reject_file(first_a5 / "requests.jsonl", damage_request,
                    "Formal request failure")

        def damage_environment(path: Path) -> None:
            item = json.loads(path.read_text(encoding="utf-8"))
            item["environment"]["VLLM_LOGGING_LEVEL"] = "INFO"
            path.write_text(json.dumps(item), encoding="utf-8")

        reject_file(first_a5 / "metadata.json", damage_environment,
                    "environment mismatch")

        def damage_gpu(path: Path) -> None:
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
                fields = list(rows[0])
            sparse = [row for row in rows if not (
                row["role"] == "encoder" and
                101 <= float(row["monotonic_timestamp"]) < 103 and
                round((float(row["monotonic_timestamp"]) - 101) / .2)
                in {2, 3, 4})]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(sparse)

        reject_file(first_a5 / "gpu_samples.csv", damage_gpu,
                    "GPU sample density too low")
        runtime_file = site / RUNTIME_CRITICAL_SOURCES[0]
        reject_file(runtime_file, lambda path: path.write_bytes(b"drift"),
                    "Formal runtime source mismatch")
        exception_file = site / next(iter(runner.PINNED_RUNTIME_EXCEPTIONS))
        reject_file(exception_file, lambda path: path.write_bytes(b"drift"),
                    "Formal runtime source mismatch")

def write_formal_outputs(suite: Path, result: dict) -> dict[str, int]:
    output = suite / "analysis"
    output.mkdir(exist_ok=True)
    (output / "e3_formal_analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    runs = result["run_summaries"]
    run_fields = ["block_index", "load_index", "config", "offered_rps",
                  "seed", "cell_path", "started_at_utc", "ended_at_utc",
                  *runs[0]["metrics"]]
    with (output / "e3_formal_run_summary.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=run_fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({**{key: run[key] for key in run_fields[:8]},
                             **run["metrics"]})

    aggregate = result["aggregate"]
    metric_names = list(aggregate[0]["metrics"])
    stat_names = ("n", "mean", "sample_sd", "median", "min", "max")
    aggregate_fields = ["load_index", "offered_rps", "config", "n"] + [
        f"{metric}_{stat}" for metric in metric_names for stat in stat_names]
    with (output / "e3_formal_aggregate.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate_fields)
        writer.writeheader()
        for item in aggregate:
            writer.writerow({"load_index": item["load_index"],
                             "offered_rps": item["offered_rps"],
                             "config": item["config"], "n": item["n"],
                             **{f"{metric}_{stat}": summary[stat]
                                for metric, summary in item["metrics"].items()
                                for stat in stat_names}})

    effects = result["paired_effects"]
    effect_fields = list(effects[0])
    with (output / "e3_formal_paired_effects.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=effect_fields)
        writer.writeheader()
        for item in effects:
            writer.writerow({key: json.dumps(value) if isinstance(value, list)
                             else value for key, value in item.items()})
    return {"run_rows": len(runs), "aggregate_rows": len(aggregate),
            "paired_effect_rows": len(effects)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite-dir", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        print("analyzer self-test: OK")
        return 0
    if args.suite_dir is None:
        p.error("--suite-dir required")
    manifest = json.loads((args.suite_dir / "suite_manifest.json").read_text(
        encoding="utf-8"))
    if manifest.get("mode") == "formal":
        result = analyze_formal(args.suite_dir.resolve())
        counts = write_formal_outputs(args.suite_dir, result)
        print(json.dumps(counts, indent=2))
        return 0
    result = analyze(args.suite_dir.resolve())
    output = args.suite_dir / "analysis"
    output.mkdir(exist_ok=True)
    (output / "e3_pilot_analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    with (output / "e3_pilot_run_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "config", "offered_rps", "target_images_per_group",
            "target_videos_per_group", "target_video_fraction",
            "measurement_scheduled_image_count", "measurement_scheduled_video_count",
            "measurement_actual_image_video_ratio", "measurement_actual_video_fraction",
            "measurement_video_fraction_deviation", "measurement_mix_one_boundary_tolerance",
            "measurement_mix_warning", "scheduled_offered_rps",
            "measurement_cohort_dispatched_rps", "actual_send_window_rps",
            "actual_send_window_image_rps", "actual_send_window_video_rps",
            "dispatch_lag_mean_ms", "dispatch_lag_p50_ms",
            "dispatch_lag_p95_ms", "dispatch_lag_p99_ms", "dispatch_lag_max_ms",
            "achieved_total_rps", "achieved_image_rps", "achieved_video_rps",
            "window_output_to_scheduled_arrival_ratio",
            "measurement_cohort_completion_rate",
            "measurement_window_arrivals", "measurement_window_actual_dispatches",
            "measurement_window_completions", "measurement_window_failed_completions",
            "measurement_window_all_terminal_completions",
            "outstanding_at_measurement_start", "outstanding_at_measurement_end",
            "measurement_backlog_delta", "flow_balance_residual",
            "actual_dispatch_flow_residual", "outstanding_at_arrival_stop",
            "outstanding_at_drain_cutoff", "drain_duration_s", "failure_count",
            "timeout_count", "image_p95_ttft_ms", "image_p99_ttft_ms",
            "video_p95_ttft_ms", "video_p95_e2e_ms", "encoder_gpu_mean",
            "encoder_gpu_p95", "pd_gpu_mean", "pd_gpu_p95",
            "encoder_memory_mean_mib", "encoder_memory_max_mib",
            "pd_memory_mean_mib", "pd_memory_max_mib",
            "encoder_gpu_sample_density", "encoder_gpu_median_gap_ms",
            "encoder_gpu_max_gap_ms", "encoder_gpu_gap_warnings",
            "pd_gpu_sample_density", "pd_gpu_median_gap_ms",
            "pd_gpu_max_gap_ms", "pd_gpu_gap_warnings",
            "bottleneck_note"])
        writer.writeheader()
        for row in result["run_summaries"]:
            writer.writerow({
                **{key: row.get(key) for key in writer.fieldnames},
                "image_p95_ttft_ms": row["modality"]["image"]["content_ttft_ms"]["p95"],
                "image_p99_ttft_ms": row["modality"]["image"]["content_ttft_ms"]["p99"],
                "video_p95_ttft_ms": row["modality"]["video"]["content_ttft_ms"]["p95"],
                "video_p95_e2e_ms": row["modality"]["video"]["e2e_ms"]["p95"],
                "encoder_gpu_mean": row["gpu"]["encoder"]["utilization_gpu"]["mean"],
                "encoder_gpu_p95": row["gpu"]["encoder"]["utilization_gpu"]["p95"],
                "pd_gpu_mean": row["gpu"]["pd"]["utilization_gpu"]["mean"],
                "pd_gpu_p95": row["gpu"]["pd"]["utilization_gpu"]["p95"],
                "encoder_memory_mean_mib": row["gpu"]["encoder"]["memory_used_mib"]["mean"],
                "encoder_memory_max_mib": row["gpu"]["encoder"]["memory_used_mib"]["max"],
                "pd_memory_mean_mib": row["gpu"]["pd"]["memory_used_mib"]["mean"],
                "pd_memory_max_mib": row["gpu"]["pd"]["memory_used_mib"]["max"],
                "encoder_gpu_sample_density": row["gpu"]["encoder"]["telemetry_quality"]["sample_density_ratio"],
                "encoder_gpu_median_gap_ms": row["gpu"]["encoder"]["telemetry_quality"]["median_gap_ms"],
                "encoder_gpu_max_gap_ms": row["gpu"]["encoder"]["telemetry_quality"]["max_gap_ms"],
                "encoder_gpu_gap_warnings": row["gpu"]["encoder"]["telemetry_quality"]["gaps_over_warning_threshold"],
                "pd_gpu_sample_density": row["gpu"]["pd"]["telemetry_quality"]["sample_density_ratio"],
                "pd_gpu_median_gap_ms": row["gpu"]["pd"]["telemetry_quality"]["median_gap_ms"],
                "pd_gpu_max_gap_ms": row["gpu"]["pd"]["telemetry_quality"]["max_gap_ms"],
                "pd_gpu_gap_warnings": row["gpu"]["pd"]["telemetry_quality"]["gaps_over_warning_threshold"],
                "dispatch_lag_mean_ms": row["dispatch_lag_ms"]["mean"],
                "dispatch_lag_p50_ms": row["dispatch_lag_ms"]["p50"],
                "dispatch_lag_p95_ms": row["dispatch_lag_ms"]["p95"],
                "dispatch_lag_p99_ms": row["dispatch_lag_ms"]["p99"],
                "dispatch_lag_max_ms": row["dispatch_lag_ms"]["max"],
            })
    print(json.dumps({"runs": len(result["run_summaries"]),
                      "candidate_knees": result["candidate_knees"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

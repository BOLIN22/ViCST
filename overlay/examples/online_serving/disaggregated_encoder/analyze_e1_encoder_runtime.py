#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strictly validate and analyze E1 visual-encoder CUDA runtime traces."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


TRACE_PREFIX = "VLLM_EPD_ENCODER_RUNTIME "
REQUEST_ID_RE = re.compile(
    r"^e1-(?P<modality>image|video)-res_(?P<label>.+?)"
    r"(?:-t_(?P<fixed_t>[1248]))?-(?P<phase>warmup|formal)"
    r"-rep_(?P<repetition>\d{2})-(?P<run_token>.+)$"
)
RAW_FIELDS = [
    "config_id",
    "modality",
    "resolution_label",
    "fixed_t",
    "phase",
    "repetition",
    "request_id",
    "trace_request_id",
    "media_uuid",
    "worker_role",
    "invocation_batch_size",
    "expected_size",
    "visual_token_count",
    "encoder_output_token_count",
    "input_patch_count",
    "encoder_runtime_ms",
    "chunk_idx",
    "num_chunks",
    "chunk_size_t",
    "chunk_expected_size",
    "trace_file",
    "trace_line",
]
SUMMARY_FIELDS = [
    "modality",
    "resolution_label",
    "fixed_t",
    "visual_token_count",
    "n",
    "mean_runtime_ms",
    "median_runtime_ms",
    "sample_std_runtime_ms",
    "p25_runtime_ms",
    "p75_runtime_ms",
    "min_runtime_ms",
    "max_runtime_ms",
]


class ValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    phase: str
    repetition: int
    media_uuid: str


@dataclass
class ConfigData:
    config_dir: Path
    manifest_path: Path
    manifest: dict[str, Any]
    modality: str
    label: str
    fixed_t: int | None
    config_id: str
    requests: dict[str, RequestSpec]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def as_int(value: Any, field: str, context: str) -> int:
    require(isinstance(value, int) and not isinstance(value, bool), f"{context}: {field} must be an integer, got {value!r}")
    return value


def as_positive_int(value: Any, field: str, context: str) -> int:
    result = as_int(value, field, context)
    require(result > 0, f"{context}: {field} must be > 0, got {result}")
    return result


def read_config(manifest_path: Path) -> ConfigData:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read manifest {manifest_path}: {exc}") from exc
    require(manifest.get("schema_version") == 1, f"{manifest_path}: unsupported schema_version")
    require(manifest.get("success") is True, f"{manifest_path}: benchmark did not succeed: {manifest.get('failure_reason')}")
    config = manifest.get("config")
    require(isinstance(config, dict), f"{manifest_path}: config must be an object")
    modality = config.get("modality")
    label = config.get("label")
    require(modality in ("image", "video"), f"{manifest_path}: invalid modality {modality!r}")
    require(isinstance(label, str) and label, f"{manifest_path}: missing config label")
    fixed_t = config.get("fixed_t") if modality == "video" else None
    if modality == "video":
        require(fixed_t in (1, 2, 4, 8), f"{manifest_path}: invalid fixed_t {fixed_t!r}")

    policy = manifest.get("request_policy")
    require(isinstance(policy, dict), f"{manifest_path}: missing request_policy")
    require(policy.get("sequential") is True and policy.get("max_in_flight") == 1, f"{manifest_path}: requests were not declared sequential")
    require(policy.get("warmup_repeats") == 2, f"{manifest_path}: expected 2 warmups")
    require(policy.get("formal_repeats") == 10, f"{manifest_path}: expected 10 formal repeats")
    cache = manifest.get("cache_busting")
    require(isinstance(cache, dict) and cache.get("mechanism") == "unique per-media chat content-part uuid", f"{manifest_path}: required UUID cache busting was not recorded")

    request_rows = manifest.get("requests")
    require(isinstance(request_rows, list), f"{manifest_path}: requests must be a list")
    requests: dict[str, RequestSpec] = {}
    phase_counts = defaultdict(int)
    uuids: set[str] = set()
    for row in request_rows:
        require(isinstance(row, dict), f"{manifest_path}: invalid request entry")
        request_id = row.get("request_id")
        phase = row.get("phase")
        repetition = row.get("repetition")
        media_uuid = row.get("media_uuid")
        require(isinstance(request_id, str) and request_id, f"{manifest_path}: missing request_id")
        require(request_id not in requests, f"{manifest_path}: duplicate request_id {request_id}")
        require(phase in ("warmup", "formal"), f"{request_id}: invalid phase")
        repetition = as_int(repetition, "repetition", request_id)
        require(isinstance(media_uuid, str) and media_uuid, f"{request_id}: missing media_uuid")
        require(media_uuid not in uuids, f"{manifest_path}: duplicate media_uuid {media_uuid}")
        require(row.get("success") is True and row.get("status") == 200, f"{request_id}: benchmark request failed")
        parsed = REQUEST_ID_RE.fullmatch(request_id)
        require(parsed is not None, f"{request_id}: request ID label is not recoverable")
        assert parsed is not None
        require(parsed.group("modality") == modality, f"{request_id}: modality label mismatch")
        require(parsed.group("phase") == phase, f"{request_id}: phase label mismatch")
        require(int(parsed.group("repetition")) == repetition, f"{request_id}: repetition label mismatch")
        if modality == "video":
            require(int(parsed.group("fixed_t") or -1) == fixed_t, f"{request_id}: fixed_t label mismatch")
        requests[request_id] = RequestSpec(request_id, phase, repetition, media_uuid)
        uuids.add(media_uuid)
        phase_counts[phase] += 1
    require(phase_counts["warmup"] == 2, f"{manifest_path}: found {phase_counts['warmup']} warmups, expected 2")
    require(phase_counts["formal"] == 10, f"{manifest_path}: found {phase_counts['formal']} formal requests, expected 10")

    config_id = f"{modality}_{label}" + (f"_t{fixed_t}" if fixed_t else "")
    return ConfigData(
        config_dir=manifest_path.parent,
        manifest_path=manifest_path,
        manifest=manifest,
        modality=modality,
        label=label,
        fixed_t=fixed_t,
        config_id=config_id,
        requests=requests,
    )


def discover_configs(input_root: Path) -> list[ConfigData]:
    manifests = sorted(input_root.rglob("benchmark_manifest.json"))
    require(bool(manifests), f"no benchmark_manifest.json files found under {input_root}")
    configs = [read_config(path) for path in manifests]
    ids = [config.config_id for config in configs]
    require(len(ids) == len(set(ids)), f"duplicate configuration IDs found: {ids}")
    return configs


def load_traces(config: ConfigData) -> list[dict[str, Any]]:
    logs = sorted((config.config_dir / "logs").glob("encoder_*.log"))
    require(bool(logs), f"{config.config_dir}: no logs/encoder_*.log trace file found")
    records: list[dict[str, Any]] = []
    for log_path in logs:
        try:
            stream = log_path.open(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise ValidationError(f"cannot open {log_path}: {exc}") from exc
        with stream:
            for line_number, line in enumerate(stream, 1):
                marker = line.find(TRACE_PREFIX)
                if marker < 0:
                    continue
                payload_text = line[marker + len(TRACE_PREFIX) :].strip()
                try:
                    payload = json.loads(payload_text)
                except json.JSONDecodeError as exc:
                    raise ValidationError(f"{log_path}:{line_number}: invalid trace JSON: {exc}") from exc
                require(isinstance(payload, dict), f"{log_path}:{line_number}: trace must be an object")
                payload["_trace_file"] = str(log_path)
                payload["_trace_line"] = line_number
                records.append(payload)
    require(bool(records), f"{config.config_dir}: zero {TRACE_PREFIX.strip()} records found")
    return records


def trace_request_ids(record: dict[str, Any]) -> list[str]:
    values: list[str] = []
    request_id = record.get("request_id")
    if isinstance(request_id, str):
        values.append(request_id)
    elif isinstance(request_id, list):
        values.extend(str(value) for value in request_id)
    request_ids = record.get("request_ids")
    if isinstance(request_ids, list):
        values.extend(str(value) for value in request_ids)
    return list(dict.fromkeys(values))


def id_matches(trace_id: str, parent_id: str) -> bool:
    candidates = (parent_id, f"chatcmpl-{parent_id}")
    return any(trace_id == candidate or trace_id.startswith(candidate + ":") for candidate in candidates)


def match_request(record: dict[str, Any], config: ConfigData) -> RequestSpec:
    trace_ids = trace_request_ids(record)
    matches = {
        request_id
        for request_id in config.requests
        if any(id_matches(trace_id, request_id) for trace_id in trace_ids)
    }
    context = f"{record['_trace_file']}:{record['_trace_line']}"
    require(bool(matches), f"{context}: trace does not match any manifest request; trace IDs={trace_ids}")
    require(len(matches) == 1, f"{context}: trace ambiguously matches {sorted(matches)}")
    return config.requests[next(iter(matches))]


def validate_common(record: dict[str, Any], config: ConfigData, spec: RequestSpec) -> tuple[int, float]:
    context = f"{record['_trace_file']}:{record['_trace_line']} ({spec.request_id})"
    require(record.get("event") == "visual_encoder_runtime", f"{context}: unexpected event")
    require(record.get("worker_role") == "encoder", f"{context}: worker_role must be 'encoder'")
    require(record.get("modality") == config.modality, f"{context}: modality mismatch")
    token_count = as_positive_int(record.get("visual_token_count"), "visual_token_count", context)
    output_count = as_positive_int(record.get("encoder_output_token_count"), "encoder_output_token_count", context)
    require(token_count == output_count, f"{context}: visual/output token counts differ")
    runtime = record.get("encoder_runtime_ms")
    require(isinstance(runtime, (int, float)) and not isinstance(runtime, bool), f"{context}: encoder_runtime_ms must be numeric")
    runtime = float(runtime)
    require(math.isfinite(runtime) and runtime > 0.0, f"{context}: encoder_runtime_ms must be finite and > 0")
    return token_count, runtime


def validate_image(record: dict[str, Any], token_count: int, spec: RequestSpec) -> None:
    context = f"{record['_trace_file']}:{record['_trace_line']} ({spec.request_id})"
    require(record.get("invocation_batch_size") == 1, f"{context}: image invocation_batch_size must be 1")
    expected_size = as_positive_int(record.get("expected_size"), "expected_size", context)
    require(expected_size == token_count, f"{context}: expected_size != visual_token_count")
    require(record.get("chunk_idx") is None and record.get("num_chunks") is None, f"{context}: image record unexpectedly has chunk fields")


def validate_video(record: dict[str, Any], token_count: int, config: ConfigData, spec: RequestSpec) -> None:
    context = f"{record['_trace_file']}:{record['_trace_line']} ({spec.request_id})"
    chunk_expected = as_positive_int(record.get("chunk_expected_size"), "chunk_expected_size", context)
    require(chunk_expected == token_count, f"{context}: chunk_expected_size != visual_token_count")
    as_positive_int(record.get("expected_size"), "expected_size", context)
    chunk_idx = as_int(record.get("chunk_idx"), "chunk_idx", context)
    num_chunks = as_positive_int(record.get("num_chunks"), "num_chunks", context)
    require(0 <= chunk_idx < num_chunks, f"{context}: chunk_idx outside [0, num_chunks)")
    chunk_size_t = as_positive_int(record.get("chunk_size_t"), "chunk_size_t", context)
    assert config.fixed_t is not None
    if chunk_idx < num_chunks - 1:
        require(
            chunk_size_t == config.fixed_t,
            f"{context}: non-final chunk_size_t={chunk_size_t} must equal "
            f"configured fixed_t={config.fixed_t}",
        )
    else:
        require(
            chunk_size_t <= config.fixed_t,
            f"{context}: final chunk_size_t={chunk_size_t} exceeds "
            f"configured fixed_t={config.fixed_t}",
        )


def validate_request_sequences(
    config: ConfigData,
    by_request: dict[str, list[dict[str, Any]]],
) -> None:
    formal_shapes: list[tuple[int, ...]] = []
    warmup_shapes: list[tuple[int, ...]] = []
    for request_id, spec in config.requests.items():
        records = by_request.get(request_id, [])
        require(bool(records), f"{config.config_id}: no real runtime trace records for {request_id}")
        if config.modality == "image":
            require(len(records) == 1, f"{request_id}: expected exactly one image runtime record, got {len(records)}")
            shape = (as_int(records[0]["visual_token_count"], "visual_token_count", request_id),)
        else:
            num_chunks_values = {record.get("num_chunks") for record in records}
            require(len(num_chunks_values) == 1, f"{request_id}: inconsistent num_chunks values {num_chunks_values}")
            num_chunks = as_positive_int(next(iter(num_chunks_values)), "num_chunks", request_id)
            require(len(records) == num_chunks, f"{request_id}: got {len(records)} chunk records, expected {num_chunks}")
            by_index: dict[int, dict[str, Any]] = {}
            for record in records:
                idx = as_int(record.get("chunk_idx"), "chunk_idx", request_id)
                require(idx not in by_index, f"{request_id}: duplicate chunk_idx={idx}")
                by_index[idx] = record
            require(sorted(by_index) == list(range(num_chunks)), f"{request_id}: incomplete chunk_idx sequence {sorted(by_index)}")
            expected_sizes = {record.get("expected_size") for record in records}
            require(len(expected_sizes) == 1, f"{request_id}: inconsistent full-video expected_size")
            shape = tuple(as_int(by_index[idx]["visual_token_count"], "visual_token_count", request_id) for idx in range(num_chunks))
        if spec.phase == "formal":
            formal_shapes.append(shape)
        else:
            warmup_shapes.append(shape)
    require(len(formal_shapes) == 10, f"{config.config_id}: expected 10 formal request shapes, got {len(formal_shapes)}")
    require(len(warmup_shapes) == 2, f"{config.config_id}: expected 2 warmup request shapes, got {len(warmup_shapes)}")
    reference = formal_shapes[0]
    require(all(shape == reference for shape in formal_shapes), f"{config.config_id}: formal requests do not have identical shapes: {formal_shapes}")
    require(all(shape == reference for shape in warmup_shapes), f"{config.config_id}: warmups are not exact-shape matches for formal requests")


def analyze_config(config: ConfigData) -> list[dict[str, Any]]:
    traces = load_traces(config)
    by_request: dict[str, list[dict[str, Any]]] = defaultdict(list)
    formal_rows: list[dict[str, Any]] = []
    for record in traces:
        spec = match_request(record, config)
        token_count, runtime = validate_common(record, config, spec)
        if config.modality == "image":
            validate_image(record, token_count, spec)
        else:
            validate_video(record, token_count, config, spec)
        by_request[spec.request_id].append(record)
        if spec.phase == "warmup":
            continue
        formal_rows.append(
            {
                "config_id": config.config_id,
                "modality": config.modality,
                "resolution_label": config.label,
                "fixed_t": config.fixed_t,
                "phase": spec.phase,
                "repetition": spec.repetition,
                "request_id": spec.request_id,
                "trace_request_id": json.dumps(trace_request_ids(record)),
                "media_uuid": spec.media_uuid,
                "worker_role": record.get("worker_role"),
                "invocation_batch_size": record.get("invocation_batch_size"),
                "expected_size": record.get("expected_size"),
                "visual_token_count": token_count,
                "encoder_output_token_count": record.get("encoder_output_token_count"),
                "input_patch_count": record.get("input_patch_count"),
                "encoder_runtime_ms": runtime,
                "chunk_idx": record.get("chunk_idx"),
                "num_chunks": record.get("num_chunks"),
                "chunk_size_t": record.get("chunk_size_t"),
                "chunk_expected_size": record.get("chunk_expected_size"),
                "trace_file": record.get("_trace_file"),
                "trace_line": record.get("_trace_line"),
            }
        )
    validate_request_sequences(config, by_request)
    expected_minimum = 10 if config.modality == "image" else sum(
        as_positive_int(records[0].get("num_chunks"), "num_chunks", request_id)
        for request_id, records in by_request.items()
        if config.requests[request_id].phase == "formal"
    )
    require(len(formal_rows) == expected_minimum, f"{config.config_id}: got {len(formal_rows)} formal runtime records, expected {expected_minimum}")
    return formal_rows


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    require(bool(ordered), "cannot calculate percentile of empty values")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        key = (
            row["modality"],
            row["resolution_label"],
            row["fixed_t"],
            row["visual_token_count"],
        )
        grouped[key].append(float(row["encoder_runtime_ms"]))
    output = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        modality, label, fixed_t, token_count = key
        output.append(
            {
                "modality": modality,
                "resolution_label": label,
                "fixed_t": fixed_t,
                "visual_token_count": token_count,
                "n": len(values),
                "mean_runtime_ms": statistics.fmean(values),
                "median_runtime_ms": statistics.median(values),
                "sample_std_runtime_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
                "p25_runtime_ms": percentile(values, 0.25),
                "p75_runtime_ms": percentile(values, 0.75),
                "min_runtime_ms": min(values),
                "max_runtime_ms": max(values),
            }
        )
    return output


def average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        rank = ((start + 1) + end) / 2.0
        for offset in range(start, end):
            ranks[indexed[offset][0]] = rank
        start = end
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    mean_x, mean_y = statistics.fmean(x), statistics.fmean(y)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    denominator = math.sqrt(
        sum((a - mean_x) ** 2 for a in x) * sum((b - mean_y) ** 2 for b in y)
    )
    return numerator / denominator if denominator else None


def correlation_stats(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "pearson_r": pearson(x, y),
        "spearman_rho": pearson(average_ranks(x), average_ranks(y)) if x else None,
        "ols": {"intercept_ms": None, "slope_ms_per_token": None, "r_squared": None},
    }
    if len(x) >= 2 and len(set(x)) >= 2:
        mean_x, mean_y = statistics.fmean(x), statistics.fmean(y)
        ss_x = sum((value - mean_x) ** 2 for value in x)
        slope = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y)) / ss_x
        intercept = mean_y - slope * mean_x
        predictions = [intercept + slope * value for value in x]
        ss_res = sum((actual - predicted) ** 2 for actual, predicted in zip(y, predictions))
        ss_tot = sum((actual - mean_y) ** 2 for actual in y)
        r_squared = 1.0 - ss_res / ss_tot if ss_tot else None
        result["ols"] = {
            "intercept_ms": intercept,
            "slope_ms_per_token": slope,
            "r_squared": r_squared,
        }
    return result


def grouped_median_points(
    rows: list[dict[str, Any]], modality: str
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        if row["modality"] != modality:
            continue
        key = (
            row["modality"],
            row["resolution_label"],
            row["fixed_t"],
            row["visual_token_count"],
        )
        grouped[key].append(float(row["encoder_runtime_ms"]))

    points = []
    for key, runtimes in sorted(
        grouped.items(), key=lambda item: tuple(str(part) for part in item[0])
    ):
        _, label, fixed_t, token_count = key
        points.append(
            {
                "resolution_label": label,
                "fixed_t": fixed_t,
                "visual_token_count": token_count,
                "median_encoder_runtime_ms": statistics.median(runtimes),
                "n_raw_observations": len(runtimes),
            }
        )
    return points


def regression_stats(rows: list[dict[str, Any]], modality: str) -> dict[str, Any]:
    selected = [row for row in rows if row["modality"] == modality]
    raw_x = [float(row["visual_token_count"]) for row in selected]
    raw_y = [float(row["encoder_runtime_ms"]) for row in selected]
    points = grouped_median_points(rows, modality)
    grouped_x = [float(point["visual_token_count"]) for point in points]
    grouped_y = [float(point["median_encoder_runtime_ms"]) for point in points]
    raw_statistics = correlation_stats(raw_x, raw_y)
    grouped_statistics = correlation_stats(grouped_x, grouped_y)

    # Preserve the original top-level raw-observation fields while also making
    # the two weighting schemes explicit for downstream consumers.
    return {
        "modality": modality,
        "n_raw_observations": len(selected),
        "n_unique_token_count_levels": len(set(raw_x)),
        "n_grouped_points": len(points),
        **raw_statistics,
        "raw_observation_statistics": {
            "n": len(selected),
            **raw_statistics,
        },
        "grouped_median_statistics": {
            "n": len(points),
            **grouped_statistics,
        },
        "grouped_median_points": points,
    }


def make_plot(rows: list[dict[str, Any]], modality: str, stats: dict[str, Any], path: Path) -> None:
    selected = [row for row in rows if row["modality"] == modality]
    if not selected:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValidationError("matplotlib is required for E1 publication plots; do not install it automatically") from exc

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        label = str(row["resolution_label"])
        if modality == "video":
            label += f", T'={row['fixed_t']}"
        groups[label].append(row)

    fig, axis = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)
    for label, group in sorted(groups.items()):
        axis.scatter(
            [row["visual_token_count"] for row in group],
            [row["encoder_runtime_ms"] for row in group],
            s=27,
            alpha=0.62,
            edgecolors="none",
            label=label,
        )
    ols = stats["ols"]
    if ols["slope_ms_per_token"] is not None:
        x_min = min(row["visual_token_count"] for row in selected)
        x_max = max(row["visual_token_count"] for row in selected)
        line_x = [x_min, x_max]
        line_y = [
            ols["intercept_ms"] + ols["slope_ms_per_token"] * value
            for value in line_x
        ]
        axis.plot(line_x, line_y, color="black", linewidth=1.4, label="Affine OLS")
    axis.set_xlabel("Post-spatial-merge visual-token count")
    axis.set_ylabel("Visual encoder CUDA-event runtime (ms)")
    title_modality = "Image" if modality == "image" else "Video chunk"
    axis.set_title(f"E1: {title_modality} encoder runtime vs. visual tokens")
    axis.grid(True, alpha=0.22, linewidth=0.7)
    axis.legend(frameon=False, fontsize=8, ncol=2 if len(groups) > 5 else 1)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-plots", action="store_true", help="Static/synthetic validation only; publication runs must not use this option.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        input_root = args.input_root.resolve()
        configs = discover_configs(input_root)
        rows: list[dict[str, Any]] = []
        for config in configs:
            rows.extend(analyze_config(config))
        require(bool(rows), "zero formal runtime observations after warmup exclusion")

        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(output_dir / "raw_observations.csv", rows, RAW_FIELDS)
        summary_rows = summarize(rows)
        write_csv(output_dir / "summary_by_token_config.csv", summary_rows, SUMMARY_FIELDS)
        stats_by_modality = {
            modality: regression_stats(rows, modality) for modality in ("image", "video")
        }
        for modality, stats in stats_by_modality.items():
            (output_dir / f"{modality}_statistics.json").write_text(
                json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8"
            )
            if not args.skip_plots:
                plot_name = "image_scatter.png" if modality == "image" else "video_chunk_scatter.png"
                make_plot(rows, modality, stats, output_dir / plot_name)
        report = {
            "input_root": str(input_root),
            "configurations": [config.config_id for config in configs],
            "n_configurations": len(configs),
            "n_raw_observations": len(rows),
            "warmup_records_in_raw_csv": 0,
            "statistics": stats_by_modality,
        }
        (output_dir / "analysis_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"analysis output: {output_dir}")
        return 0
    except ValidationError as exc:
        print(f"E1 ANALYSIS FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

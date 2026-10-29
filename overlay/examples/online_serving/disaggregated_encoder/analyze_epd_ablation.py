# SPDX-License-Identifier: Apache-2.0
"""Analyze EPD multimodal ablation suites from structured JSON outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    from ablation_configs import ablation_configs
except ImportError:  # pragma: no cover
    from examples.online_serving.disaggregated_encoder.ablation_configs import (
        ablation_configs,
    )


EMPTY = ""


@dataclass
class RunRecord:
    config_id: str
    config_name: str
    run_id: str
    run_dir: Path
    valid: bool
    reason: str
    metadata: dict[str, Any] | None
    benchmark: dict[str, Any] | None


def load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing result file"
    except json.JSONDecodeError as exc:
        return None, f"malformed JSON: {exc}"
    if not isinstance(data, dict):
        return None, "JSON root is not an object"
    return data, None


def request_ok(item: Any, *, require_content_ttft: bool = True) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("status") != 200:
        return False
    if item.get("error") or item.get("request_exception"):
        return False
    if item.get("stream_completed") is not True:
        return False
    if require_content_ttft and item.get("content_ttft_ms") is None:
        return False
    return True


def classify_run(run_dir: Path, config_id: str, config_name: str) -> RunRecord:
    run_id = run_dir.name
    metadata, meta_error = load_json(run_dir / "metadata.json")
    benchmark, bench_error = load_json(run_dir / "results" / "benchmark.json")
    if meta_error:
        return RunRecord(config_id, config_name, run_id, run_dir, False, meta_error, metadata, benchmark)
    assert metadata is not None
    shutdown = metadata.get("shutdown") if isinstance(metadata.get("shutdown"), dict) else {}
    if metadata.get("success") is not True:
        return RunRecord(
            config_id,
            config_name,
            run_id,
            run_dir,
            False,
            str(metadata.get("failure_reason") or "runner success is not true"),
            metadata,
            benchmark,
        )
    if metadata.get("safe_to_continue") is not True:
        return RunRecord(config_id, config_name, run_id, run_dir, False, "safe_to_continue is not true", metadata, benchmark)
    if metadata.get("infrastructure_fatal") is True:
        return RunRecord(config_id, config_name, run_id, run_dir, False, "infrastructure_fatal is true", metadata, benchmark)
    if shutdown.get("process_group_gone") is False:
        return RunRecord(config_id, config_name, run_id, run_dir, False, "process group did not terminate", metadata, benchmark)
    if shutdown.get("ports_closed") is False:
        return RunRecord(config_id, config_name, run_id, run_dir, False, "ports remained open", metadata, benchmark)
    if bench_error:
        return RunRecord(config_id, config_name, run_id, run_dir, False, bench_error, metadata, benchmark)
    assert benchmark is not None
    if benchmark.get("success") is not True:
        return RunRecord(config_id, config_name, run_id, run_dir, False, str(benchmark.get("failure_reason") or "benchmark success is not true"), metadata, benchmark)
    formal = benchmark.get("formal")
    if not isinstance(formal, dict):
        return RunRecord(config_id, config_name, run_id, run_dir, False, "missing formal result object", metadata, benchmark)
    if not request_ok(formal.get("video")):
        return RunRecord(config_id, config_name, run_id, run_dir, False, "measured video stream incomplete or missing content TTFT", metadata, benchmark)
    images = formal.get("images")
    if not isinstance(images, list) or len(images) != 4:
        return RunRecord(config_id, config_name, run_id, run_dir, False, "missing required four measured image results", metadata, benchmark)
    for idx, image in enumerate(images):
        if not request_ok(image):
            return RunRecord(config_id, config_name, run_id, run_dir, False, f"measured image {idx} stream incomplete or missing content TTFT", metadata, benchmark)
    return RunRecord(config_id, config_name, run_id, run_dir, True, "", metadata, benchmark)


def discover_runs(suite_dir: Path) -> tuple[list[RunRecord], dict[str, Any]]:
    manifest_path = suite_dir / "manifest.json"
    manifest, _ = load_json(manifest_path)
    manifest = manifest or {}
    configs = ablation_configs()
    selected_ids = manifest.get("selected_config_ids") or list(configs)
    experiment_names = manifest.get("config_experiment_names") or {
        cid: f"{manifest.get('experiment_prefix', 'epd_ablation')}_{cid}"
        for cid in selected_ids
    }
    records: list[RunRecord] = []
    for config_id in selected_ids:
        config = configs.get(config_id)
        if config is None:
            continue
        exp_name = experiment_names.get(config_id, f"*_{config_id}")
        roots = list((suite_dir / "experiments").glob(exp_name))
        if not roots and "*" not in exp_name:
            roots = list((suite_dir / "experiments").glob(f"*{config_id}*"))
        for root in roots:
            for run_dir in sorted(root.glob("*/run_*")):
                if run_dir.is_dir():
                    record = classify_run(run_dir, config_id, config.name)
                    try:
                        record.run_id = run_dir.relative_to(
                            suite_dir / "experiments"
                        ).as_posix()
                    except ValueError:
                        record.run_id = str(run_dir)
                    records.append(record)
    return records, manifest


def selected_config_ids_from_manifest(manifest: dict[str, Any]) -> list[str]:
    configs = ablation_configs()
    selected = manifest.get("selected_config_ids")
    if isinstance(selected, list):
        return [str(config_id) for config_id in selected if str(config_id) in configs]
    return list(configs)


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def std(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1 - weight) + ordered[hi] * weight


def bootstrap_ci_by_run(
    run_values: list[list[float]],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float] | None:
    if not run_values or samples <= 0:
        return None
    import random

    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(samples):
        picked = [run_values[rng.randrange(len(run_values))] for _ in run_values]
        flat = [value for values in picked for value in values]
        if flat:
            stats.append(statistics.fmean(flat))
    if not stats:
        return None
    return percentile(stats, 0.025), percentile(stats, 0.975)  # type: ignore[return-value]


def value_at(data: dict[str, Any], path: Iterable[str]) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_rows(
    records: list[RunRecord],
    *,
    selected_config_ids: list[str],
    requested_runs: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    no_bootstrap: bool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
]:
    configs = ablation_configs()
    per_run: list[dict[str, Any]] = []
    per_image: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    unavailable: dict[str, set[str]] = defaultdict(set)
    by_config: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        by_config[record.config_id].append(record)
        if not record.valid:
            invalid.append({
                "config_id": record.config_id,
                "config_name": record.config_name,
                "run_id": record.run_id,
                "run_dir": str(record.run_dir),
                "reason": record.reason,
            })
            continue
        assert record.benchmark is not None
        formal = record.benchmark["formal"]
        video = formal["video"]
        images = formal["images"]
        image_ttfts = [float(image["content_ttft_ms"]) for image in images]
        per_run.append({
            "config_id": record.config_id,
            "config_name": record.config_name,
            "run_id": record.run_id,
            "run_dir": str(record.run_dir),
            "video_content_ttft_ms": video.get("content_ttft_ms"),
            "video_total_latency_ms": video.get("total_latency_ms"),
            "image_count": len(images),
            "run_mean_image_ttft_ms": mean(image_ttfts),
            "run_max_image_ttft_ms": max(image_ttfts),
            "workload_makespan_ms": workload_makespan(record.benchmark),
        })
        for ordinal, image in enumerate(images):
            per_image.append({
                "config_id": record.config_id,
                "config_name": record.config_name,
                "run_id": record.run_id,
                "image_ordinal": ordinal,
                "request_id": image.get("request_id"),
                "content_ttft_ms": image.get("content_ttft_ms"),
                "total_latency_ms": image.get("total_latency_ms"),
            })

    summary: list[dict[str, Any]] = []
    suite_issues: list[dict[str, Any]] = []
    for config_id in selected_config_ids:
        config = configs.get(config_id)
        if config is None:
            continue
        cfg_records = by_config[config_id]
        valid_records = [record for record in cfg_records if record.valid]
        image_values = [
            float(row["content_ttft_ms"])
            for row in per_image
            if row["config_id"] == config_id and row["content_ttft_ms"] not in (None, "")
        ]
        cfg_run_rows = [row for row in per_run if row["config_id"] == config_id]
        run_mean_values = [float(row["run_mean_image_ttft_ms"]) for row in cfg_run_rows if row.get("run_mean_image_ttft_ms") is not None]
        run_max_values = [float(row["run_max_image_ttft_ms"]) for row in cfg_run_rows if row.get("run_max_image_ttft_ms") is not None]
        video_ttft = [float(row["video_content_ttft_ms"]) for row in cfg_run_rows if row.get("video_content_ttft_ms") is not None]
        video_e2e = [float(row["video_total_latency_ms"]) for row in cfg_run_rows if row.get("video_total_latency_ms") is not None]
        makespan = [float(row["workload_makespan_ms"]) for row in cfg_run_rows if row.get("workload_makespan_ms") is not None]
        run_image_groups = [
            [
                float(row["content_ttft_ms"])
                for row in per_image
                if row["config_id"] == config_id
                and row["run_id"] == run.run_id
                and row["content_ttft_ms"] not in (None, "")
            ]
            for run in valid_records
        ]
        ci = None if no_bootstrap else bootstrap_ci_by_run(
            run_image_groups,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        )
        row = {
            "config_id": config_id,
            "config_name": config.name,
            "requested_runs": requested_runs,
            "discovered_runs": len(cfg_records),
            "valid_runs": len(valid_records),
            "invalid_runs": len(cfg_records) - len(valid_records),
            "missing_runs": max(requested_runs - len(cfg_records), 0),
            "image_count": len(image_values),
            "image_ttft_mean_ms": mean(image_values),
            "image_ttft_median_ms": median(image_values),
            "image_ttft_std_ms": std(image_values),
            "image_ttft_p95_ms": percentile(image_values, 0.95),
            "image_ttft_max_ms": max(image_values) if image_values else None,
            "image_ttft_mean_ci95_low_ms": ci[0] if ci else None,
            "image_ttft_mean_ci95_high_ms": ci[1] if ci else None,
            "run_mean_image_ttft_mean_ms": mean(run_mean_values),
            "run_max_image_ttft_mean_ms": mean(run_max_values),
            "video_ttft_mean_ms": mean(video_ttft),
            "video_e2e_mean_ms": mean(video_e2e),
            "encoder_completion_mean_ms": None,
            "workload_makespan_mean_ms": mean(makespan),
        }
        if row["encoder_completion_mean_ms"] is None:
            unavailable["encoder_completion_mean_ms"].add("no structured encoder completion field in benchmark JSON")
        if not cfg_records:
            suite_issues.append(
                {
                    "config_id": config_id,
                    "issue": "No run directory was discovered for this configuration.",
                }
            )
        summary.append(row)
    return per_run, per_image, summary, invalid, {
        key: sorted(value) for key, value in sorted(unavailable.items())
    }, suite_issues


def workload_makespan(benchmark: dict[str, Any]) -> float | None:
    formal = benchmark.get("formal")
    if not isinstance(formal, dict):
        return None
    requests = [formal.get("video"), *(formal.get("images") or [])]
    starts = [as_float(req.get("send_ts")) for req in requests if isinstance(req, dict)]
    ends = [as_float(req.get("done_ts")) for req in requests if isinstance(req, dict)]
    if not starts or not ends or any(value is None for value in starts + ends):
        return None
    return (max(ends) - min(starts)) * 1000.0  # type: ignore[arg-type]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: EMPTY if row.get(field) is None else row.get(field) for field in fields})


def latex_escape(value: Any) -> str:
    text = "--" if value is None or value == "" else str(value)
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def fmt(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_markdown(
    path: Path,
    summary: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    unavailable: dict[str, Any],
    requested_runs: int,
    suite_issues: list[dict[str, Any]],
) -> None:
    configs = ablation_configs()
    lines = [
        "# EPD Ablation Summary",
        "",
        "No valid latency outliers were removed. Infrastructure failures and invalid runs are reported with explicit reasons.",
        "",
        "## Configuration Matrix",
        "",
        "| Config | Name | Key environment | Warnings |",
        "| --- | --- | --- | --- |",
    ]
    for config in configs.values():
        env = "<br>".join(f"`{k}={v}`" for k, v in sorted(config.env.items()))
        warnings = "<br>".join(config.validity_warnings) or ""
        lines.append(f"| {config.config_id} | {config.name} | {env} | {warnings} |")
    lines.extend(["", "## Validity", "", "| Config | Requested | Discovered | Valid | Invalid | Missing |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in summary:
        warn = " **WARNING**" if row["valid_runs"] < requested_runs else ""
        lines.append(f"| {row['config_id']} | {row['requested_runs']} | {row['discovered_runs']} | {row['valid_runs']} | {row['invalid_runs']} | {row['missing_runs']}{warn} |")
    if suite_issues:
        lines.extend(["", "## Suite Issues", "", "| Config | Issue |", "| --- | --- |"])
        for issue in suite_issues:
            lines.append(f"| {issue['config_id']} | {issue['issue']} |")
    if invalid:
        lines.extend(["", "## Invalid Runs", "", "| Config | Run | Reason |", "| --- | --- | --- |"])
        for row in invalid:
            lines.append(f"| {row['config_id']} | `{row['run_id']}` | {row['reason']} |")
    lines.extend(["", "## Main Metrics", "", "| Config | Image TTFT mean ms | 95% CI | Run mean image TTFT ms | Video TTFT ms | Video E2E ms | Makespan ms |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in summary:
        ci = ""
        if row.get("image_ttft_mean_ci95_low_ms") is not None:
            ci = f"[{fmt(row['image_ttft_mean_ci95_low_ms'])}, {fmt(row['image_ttft_mean_ci95_high_ms'])}]"
        lines.append(
            f"| {row['config_id']} | {fmt(row['image_ttft_mean_ms'])} | {ci} | "
            f"{fmt(row['run_mean_image_ttft_mean_ms'])} | {fmt(row['video_ttft_mean_ms'])} | "
            f"{fmt(row['video_e2e_mean_ms'])} | {fmt(row['workload_makespan_mean_ms'])} |"
        )
    lines.extend(["", "## Differences", ""])
    lines.extend(diff_lines(summary, "A0", "Relative to A0"))
    lines.extend(diff_lines(summary, None, "Adjacent cumulative differences", adjacent=True))
    lines.extend(["", "## Unavailable Metrics", ""])
    if unavailable:
        for metric, reasons in unavailable.items():
            lines.append(f"- `{metric}`: {'; '.join(reasons)}")
    else:
        lines.append("- None recorded.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def diff_lines(summary: list[dict[str, Any]], baseline_id: str | None, title: str, *, adjacent: bool = False) -> list[str]:
    by_id = {row["config_id"]: row for row in summary}
    metric = "image_ttft_mean_ms"
    lines = [f"### {title}", "", "| Comparison | Absolute ms | Percent |", "| --- | ---: | ---: |"]
    pairs = []
    if adjacent:
        ids = ["A0", "A1", "A2", "A3", "A4", "A5"]
        pairs = list(zip(ids, ids[1:]))
    else:
        pairs = [(baseline_id, row["config_id"]) for row in summary if row["config_id"] != baseline_id]
    for left, right in pairs:
        if left not in by_id or right not in by_id:
            continue
        lval = by_id[left].get(metric)
        rval = by_id[right].get(metric)
        if lval is None or rval is None:
            abs_diff = pct = ""
        else:
            abs_diff = float(rval) - float(lval)
            pct = None if float(lval) == 0 else abs_diff / float(lval) * 100.0
        lines.append(f"| {left} -> {right} | {fmt(abs_diff)} | {fmt(pct)} |")
    return lines


def write_latex(path: Path, summary: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{EPD cumulative ablation results. Unavailable values are shown as --.}",
        r"\label{tab:epd-ablation}",
        r"\begin{tabular}{lrrrr}",
        r"\hline",
        r"Config & Valid & Image TTFT & Video TTFT & Video E2E \\",
        r"\hline",
    ]
    for row in summary:
        lines.append(
            f"{latex_escape(row['config_id'])} & {latex_escape(row['valid_runs'])} & "
            f"{latex_escape(fmt(row.get('image_ttft_mean_ms')) or '--')} & "
            f"{latex_escape(fmt(row.get('video_ttft_mean_ms')) or '--')} & "
            f"{latex_escape(fmt(row.get('video_e2e_mean_ms')) or '--')} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def analyze_suite(
    suite_dir: Path,
    *,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 0,
    no_bootstrap: bool = False,
) -> dict[str, Any]:
    records, manifest = discover_runs(suite_dir)
    requested_runs = int(manifest.get("runs", 0) or 0)
    selected_config_ids = selected_config_ids_from_manifest(manifest)
    per_run, per_image, summary, invalid, unavailable, suite_issues = build_rows(
        records,
        selected_config_ids=selected_config_ids,
        requested_runs=requested_runs,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        no_bootstrap=no_bootstrap,
    )
    analysis_dir = suite_dir / "analysis"
    summary_fields = [
        "config_id",
        "config_name",
        "requested_runs",
        "discovered_runs",
        "valid_runs",
        "invalid_runs",
        "missing_runs",
        "image_count",
        "image_ttft_mean_ms",
        "image_ttft_median_ms",
        "image_ttft_std_ms",
        "image_ttft_p95_ms",
        "image_ttft_max_ms",
        "run_mean_image_ttft_mean_ms",
        "run_max_image_ttft_mean_ms",
        "video_ttft_mean_ms",
        "video_e2e_mean_ms",
        "encoder_completion_mean_ms",
        "workload_makespan_mean_ms",
    ]
    write_csv(analysis_dir / "per_run.csv", per_run, ["config_id", "config_name", "run_id", "run_dir", "video_content_ttft_ms", "video_total_latency_ms", "image_count", "run_mean_image_ttft_ms", "run_max_image_ttft_ms", "workload_makespan_ms"])
    write_csv(analysis_dir / "per_image.csv", per_image, ["config_id", "config_name", "run_id", "image_ordinal", "request_id", "content_ttft_ms", "total_latency_ms"])
    write_csv(analysis_dir / "summary.csv", summary, summary_fields)
    write_csv(analysis_dir / "invalid_runs.csv", invalid, ["config_id", "config_name", "run_id", "run_dir", "reason"])
    (analysis_dir / "summary.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "invalid_runs": invalid,
                "suite_issues": suite_issues,
                "unavailable_metrics": unavailable,
                "bootstrap": {
                    "enabled": not no_bootstrap,
                    "samples": bootstrap_samples,
                    "seed": bootstrap_seed,
                    "unit": "run",
                    "percentile_method": "linear interpolation",
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_markdown(
        analysis_dir / "summary.md",
        summary,
        invalid,
        unavailable,
        requested_runs,
        suite_issues,
    )
    write_latex(analysis_dir / "ablation_table.tex", summary)
    return {
        "records": records,
        "summary": summary,
        "invalid_runs": invalid,
        "suite_issues": suite_issues,
        "unavailable_metrics": unavailable,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--no-bootstrap", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = analyze_suite(
        Path(args.suite_dir).resolve(),
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        no_bootstrap=args.no_bootstrap,
    )
    valid = sum(int(row["valid_runs"]) for row in result["summary"])
    invalid = len(result["invalid_runs"])
    print(f"analysis complete: valid_runs={valid} invalid_runs={invalid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

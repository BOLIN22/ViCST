#!/usr/bin/env python3
"""E3 sustained, open-loop, paired image/video EPD workload.

The last incomplete logical group is discarded. All offsets are sampled
before the first request. No client concurrency limit is applied.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from bench_1vNi_random_arrival_stream import extract_delta_content, iter_sse_payloads


FIELDS = [
    "request_id", "modality", "media_path", "media_uuid", "group_index",
    "seed", "cohort", "configured_offered_rps", "scheduled_offset_s",
    "scheduled_send_perf", "scheduled_send_wall", "actual_send_perf",
    "actual_send_wall", "dispatch_lag_ms", "first_sse_perf",
    "first_sse_wall", "first_content_perf", "first_content_wall",
    "completion_perf", "completion_wall", "content_ttft_ms",
    "total_latency_ms", "http_status", "error", "request_exception",
    "stream_completed", "timeout", "content_chars",
]


def make_schedule(rate: float, lead: float, measure: float, trailing: float,
                  seed: int, image_paths: list[str], video_path: str,
                  images_per_group: int = 4,
                  videos_per_group: int = 1) -> list[dict[str, Any]]:
    if rate <= 0 or min(lead, measure, trailing) < 0 or measure <= 0:
        raise ValueError("rate and measurement must be positive; other durations nonnegative")
    if not image_paths or not video_path:
        raise ValueError("image and video media are required")
    if images_per_group < 1 or videos_per_group < 1:
        raise ValueError("E3 mixed groups require at least one image and one video")
    group_size = images_per_group + videos_per_group
    rng = random.Random(seed)
    horizon = lead + measure + trailing
    offsets: list[float] = []
    offset = 0.0
    while True:
        offset += rng.expovariate(rate)
        if offset >= horizon:
            break
        offsets.append(offset)
    offsets = offsets[:len(offsets) // group_size * group_size]
    rows: list[dict[str, Any]] = []
    for group in range(len(offsets) // group_size):
        modalities = ["image"] * images_per_group + ["video"] * videos_per_group
        rng.shuffle(modalities)
        for within, modality in enumerate(modalities):
            index = group * group_size + within
            media = (image_paths[index % len(image_paths)] if modality == "image"
                     else video_path)
            item_offset = offsets[index]
            cohort = ("lead_in" if item_offset < lead else
                      "measurement" if item_offset < lead + measure else "trailing")
            rows.append({
                "request_id": f"e3-{seed}-{index:08d}",
                "modality": modality, "media_path": media,
                "media_uuid": f"e3-media-{seed}-{index:08d}",
                "group_index": group, "seed": seed, "cohort": cohort,
                "configured_offered_rps": rate, "scheduled_offset_s": item_offset,
            })
    return rows


def validate_schedule(rows: list[dict[str, Any]], images_per_group: int = 4,
                      videos_per_group: int = 1) -> None:
    if images_per_group < 1 or videos_per_group < 1:
        raise ValueError("E3 mixed groups require at least one image and one video")
    group_size = images_per_group + videos_per_group
    if len(rows) % group_size:
        raise ValueError("incomplete logical group")
    ids, media_ids = set(), set()
    previous = -1.0
    for i, row in enumerate(rows):
        if row["group_index"] != i // group_size:
            raise ValueError("invalid group index")
        if row["scheduled_offset_s"] < previous:
            raise ValueError("arrival offsets not monotonic")
        previous = row["scheduled_offset_s"]
        if not row.get("media_uuid") or row["media_uuid"] in media_ids:
            raise ValueError("missing or duplicate media UUID")
        if not row.get("request_id") or row["request_id"] in ids:
            raise ValueError("missing or duplicate request ID")
        ids.add(row["request_id"])
        media_ids.add(row["media_uuid"])
    for i in range(0, len(rows), group_size):
        group = [row["modality"] for row in rows[i:i + group_size]]
        if group.count("image") != images_per_group:
            raise ValueError("logical group has wrong image count")
        if group.count("video") != videos_per_group:
            raise ValueError("logical group has wrong video count")


def request_payload(row: dict[str, Any], model: str, max_tokens: int) -> dict[str, Any]:
    if not row.get("media_uuid"):
        raise ValueError("cache-bust UUID is mandatory")
    key = f"{row['modality']}_url"
    return {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": key, key: {"url": Path(row["media_path"]).resolve().as_uri()},
             "uuid": row["media_uuid"]},
            {"type": "text", "text": "Describe the visual content briefly."},
        ]}],
        "request_id": row["request_id"], "temperature": 0.0, "seed": 0,
        "max_tokens": max_tokens, "stream": True,
        "stream_options": {"include_usage": False},
    }


def stamp_dispatch(row: dict[str, Any], actual_perf: float,
                   actual_wall: float) -> None:
    lag_ms = (actual_perf - row["scheduled_send_perf"]) * 1000
    if lag_ms < 0:
        raise ValueError("request dispatched before its absolute deadline")
    row["actual_send_perf"] = actual_perf
    row["actual_send_wall"] = actual_wall
    row["dispatch_lag_ms"] = lag_ms


async def send_one(session: Any, row: dict[str, Any], *, url: str,
                   model: str, max_tokens: int, timeout_s: float) -> None:
    import aiohttp

    row.update(actual_send_perf=None, actual_send_wall=None, dispatch_lag_ms=None,
               http_status=None, error=None, request_exception=None,
               stream_completed=False, timeout=False, content_chars=0,
               first_sse_perf=None, first_sse_wall=None,
               first_content_perf=None, first_content_wall=None,
               completion_perf=None, completion_wall=None,
               content_ttft_ms=None, total_latency_ms=None)
    try:
        payload = request_payload(row, model, max_tokens)
        headers = {"x-request-id": row["request_id"]}
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        stamp_dispatch(row, time.perf_counter(), time.time())
        async with session.post(
            url, json=payload, headers=headers, timeout=timeout,
        ) as response:
            row["http_status"] = response.status
            if response.status != 200:
                row["error"] = (await response.text())[:4096]
            else:
                async for raw in response.content:
                    for chunk in iter_sse_payloads(raw):
                        stamp = time.perf_counter()
                        if row["first_sse_perf"] is None:
                            row["first_sse_perf"] = stamp
                            row["first_sse_wall"] = (row["actual_send_wall"] +
                                                     stamp - row["actual_send_perf"])
                        if chunk == "[DONE]":
                            row["stream_completed"] = True
                            continue
                        try:
                            decoded = json.loads(chunk)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(decoded, dict) and decoded.get("error"):
                            row["error"] = str(decoded["error"])[:4096]
                            continue
                        content = extract_delta_content(decoded)
                        if content:
                            row["content_chars"] += len(content)
                            if row["first_content_perf"] is None:
                                row["first_content_perf"] = stamp
                                row["first_content_wall"] = (
                                    row["actual_send_wall"] + stamp -
                                    row["actual_send_perf"])
    except asyncio.CancelledError:
        row["timeout"] = True
        row["error"] = "drain deadline exceeded"
        raise
    except asyncio.TimeoutError as exc:
        row["timeout"] = True
        row["request_exception"] = type(exc).__name__
        row["error"] = repr(exc)
    except Exception as exc:  # preserve every failed request
        row["request_exception"] = type(exc).__name__
        row["error"] = repr(exc)
    finally:
        row["completion_perf"] = time.perf_counter()
        if row["actual_send_perf"] is not None:
            row["completion_wall"] = (row["actual_send_wall"] +
                                      row["completion_perf"] - row["actual_send_perf"])
            row["total_latency_ms"] = (row["completion_perf"] -
                                       row["actual_send_perf"]) * 1000
        if row["first_content_perf"] is not None and row["actual_send_perf"] is not None:
            row["content_ttft_ms"] = (row["first_content_perf"] -
                                      row["actual_send_perf"]) * 1000


def write_records(output: Path, rows: list[dict[str, Any]]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "requests.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output / "requests.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in FIELDS} for row in rows)


def outstanding_at(rows: list[dict[str, Any]], boundary: float) -> int:
    return sum(row["scheduled_send_perf"] < boundary and
               (row["completion_perf"] is None or
                row["completion_perf"] >= boundary) for row in rows)


async def run(args: argparse.Namespace) -> dict[str, Any]:
    import aiohttp

    rows = make_schedule(args.offered_rps, args.lead_s, args.measure_s,
                         args.trailing_s, args.seed, args.images, args.video,
                         args.images_per_group, args.videos_per_group)
    validate_schedule(rows, args.images_per_group, args.videos_per_group)
    start_perf, start_wall = time.perf_counter(), time.time()
    measure_end = start_perf + args.lead_s + args.measure_s
    stop_perf = measure_end + args.trailing_s
    for row in rows:
        row["scheduled_send_perf"] = start_perf + row["scheduled_offset_s"]
        row["scheduled_send_wall"] = start_wall + row["scheduled_offset_s"]
    tasks: set[asyncio.Task] = set()
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0)
    async with aiohttp.ClientSession(connector=connector) as session:
        for row in rows:
            deadline = row["scheduled_send_perf"]
            await asyncio.sleep(max(0.0, deadline - time.perf_counter()))
            task = asyncio.create_task(send_one(
                session, row, url=args.proxy_url, model=args.model,
                max_tokens=args.max_tokens, timeout_s=args.request_timeout_s))
            tasks.add(task)
        await asyncio.sleep(max(0.0, stop_perf - time.perf_counter()))
        drain_deadline = stop_perf + args.drain_s
        remaining = max(0.0, drain_deadline - time.perf_counter())
        _, pending = await asyncio.wait(tasks, timeout=remaining) if tasks else (set(), set())
        drain_end = time.perf_counter()
        outstanding_at_drain_cutoff = len(pending)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        drain_duration = drain_end - stop_perf
    for row in rows:
        if "actual_send_perf" not in row:
            row.update(actual_send_perf=None, actual_send_wall=None,
                       dispatch_lag_ms=None, http_status=None,
                       error="dispatch never executed", request_exception=None,
                       stream_completed=False, timeout=True, content_chars=0,
                       first_sse_perf=None, first_sse_wall=None,
                       first_content_perf=None, first_content_wall=None,
                       completion_perf=None, completion_wall=None,
                       content_ttft_ms=None,
                       total_latency_ms=None)
    outstanding_at_measurement_end = outstanding_at(rows, measure_end)
    outstanding_at_arrival_stop = outstanding_at(rows, stop_perf)
    write_records(Path(args.output_dir), rows)
    summary = {
        "schema_version": 1, "client_concurrency_gate": False,
        "cache_busting": "unique per-media chat content-part uuid",
        "seed": args.seed, "configured_offered_rps": args.offered_rps,
        "target_ratio": {"image": args.images_per_group,
                         "video": args.videos_per_group},
        "group_size": args.images_per_group + args.videos_per_group,
        "target_video_fraction": args.videos_per_group /
        (args.images_per_group + args.videos_per_group),
        "lead_s": args.lead_s, "measure_s": args.measure_s,
        "trailing_s": args.trailing_s, "drain_deadline_s": args.drain_s,
        "start_perf": start_perf, "start_wall": start_wall,
        "measurement_start_perf": start_perf + args.lead_s,
        "measurement_end_perf": measure_end, "arrival_stop_perf": stop_perf,
        "request_count": len(rows),
        "outstanding_at_measurement_end": outstanding_at_measurement_end,
        "outstanding_at_arrival_stop": outstanding_at_arrival_stop,
        "outstanding_at_drain_cutoff": outstanding_at_drain_cutoff,
        "drain_duration_s": drain_duration, "drain_end_perf": drain_end,
        "timeout_count": sum(bool(row["timeout"]) for row in rows),
        "incomplete_count": sum(not row["stream_completed"] for row in rows),
    }
    (Path(args.output_dir) / "run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def self_test() -> None:
    image_paths = ["/tmp/a.jpg", "/tmp/b.jpg"]
    video_path = "/tmp/v.mp4"
    for images, videos in ((4, 1), (1, 1), (1, 2)):
        a = make_schedule(10, 2, 5, 2, 42, image_paths, video_path,
                          images, videos)
        b = make_schedule(10, 2, 5, 2, 42, image_paths, video_path,
                          images, videos)
        assert a == b and len(a) > 0
        validate_schedule(a, images, videos)
        group_size = images + videos
        assert len(a) % group_size == 0
        for offset in range(0, len(a), group_size):
            group = [row["modality"] for row in a[offset:offset + group_size]]
            assert group.count("image") == images
            assert group.count("video") == videos
    a = make_schedule(10, 2, 5, 2, 42, image_paths, video_path)
    for images, videos in ((0, 1), (1, 0), (-1, 2), (1, -2)):
        try:
            make_schedule(10, 2, 5, 2, 42, image_paths, video_path,
                          images, videos)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid mixed group accepted")
    assert request_payload(a[0], "model", 32)["messages"][0]["content"][0]["uuid"] == a[0]["media_uuid"]
    assert extract_delta_content({"choices": [{"delta": {"content": ""}}]}) == ""
    assert extract_delta_content({"choices": [{"delta": {"content": "yes"}}]}) == "yes"
    assert iter_sse_payloads(b'data: {"choices": []}\n\ndata: [DONE]\n') == ['{"choices": []}', '[DONE]']
    damaged = [dict(row) for row in a]
    damaged[1]["media_uuid"] = damaged[0]["media_uuid"]
    try:
        validate_schedule(damaged)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate media UUID accepted")
    dispatch = {"scheduled_send_perf": 10.0}
    stamp_dispatch(dispatch, 10.1, 100.1)
    assert 99 < dispatch["dispatch_lag_ms"] < 101
    assert dispatch["actual_send_wall"] == 100.1
    assert outstanding_at([
        {"scheduled_send_perf": 1, "completion_perf": 3},
        {"scheduled_send_perf": 2, "completion_perf": 10},
        {"scheduled_send_perf": 7, "completion_perf": None}], 5) == 1
    try:
        stamp_dispatch(dispatch, 9.9, 99.9)
    except ValueError:
        pass
    else:
        raise AssertionError("early dispatch accepted")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--offered-rps", type=float, default=1.0)
    parser.add_argument("--lead-s", type=float, default=15)
    parser.add_argument("--measure-s", type=float, default=90)
    parser.add_argument("--trailing-s", type=float, default=15)
    parser.add_argument("--drain-s", type=float, default=300)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--images-per-group", type=int, default=4)
    parser.add_argument("--videos-per-group", type=int, default=1)
    parser.add_argument("--images", nargs="+", default=[])
    parser.add_argument("--video")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--request-timeout-s", type=float, default=600)
    parser.add_argument("--proxy-url", default="http://127.0.0.1:10001/v1/chat/completions")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("benchmark self-test: OK")
        return 0
    if not args.output_dir or not args.video or not args.images:
        parser.error("--output-dir, --video and --images are required")
    if args.drain_s <= 0 or args.request_timeout_s <= 0:
        parser.error("drain and request timeout must be positive")
    if args.images_per_group < 1 or args.videos_per_group < 1:
        parser.error("E3 mixed groups require both counts >= 1")
    if not all(Path(path).is_file() for path in [*args.images, args.video]):
        parser.error("media files must exist")
    summary = asyncio.run(run(args))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

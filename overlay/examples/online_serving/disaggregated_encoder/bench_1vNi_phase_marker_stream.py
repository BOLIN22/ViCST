#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Phase-marker conditioned 1-video/N-image streaming benchmark.

This benchmark executes exactly one formal workload. Multi-trial service
orchestration and cross-run aggregation belong in run_epd_trials.py.
"""

import argparse
import asyncio
import copy
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

try:
    import aiohttp  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - keeps --help usable on minimal clients.
    aiohttp = None


from ablation_configs import DEFAULT_DATA_ROOT, DEFAULT_WORKDIR

DEFAULT_MARKER_DIR = str(DEFAULT_WORKDIR / "phase_markers")
DEFAULT_PROXY_URL = "http://127.0.0.1:10001/v1/chat/completions"
DEFAULT_WARMUP_IMAGE_URL = (DEFAULT_DATA_ROOT / "mixed/images/warmup.jpg").as_uri()
DEFAULT_WARMUP_VIDEO_URL = (DEFAULT_DATA_ROOT / "mixed/videos/test0.mp4").as_uri()
DEFAULT_IMAGE_DIR = str(DEFAULT_DATA_ROOT / "mixed/images")
DEFAULT_IMAGE_PATTERN = "test_{idx}.jpg"
DEFAULT_VIDEO_URL = (
    DEFAULT_DATA_ROOT / "mixed/videos/resolution_sweep/test3_540p.mp4"
).as_uri()
DEFAULT_MODEL = (
    os.environ.get("MODEL")
    or os.environ.get("VLLM_MODEL")
    or "Qwen/Qwen2.5-VL-3B-Instruct"
)


class StreamMetrics:
    def __init__(
        self,
        request_id,
        response_id,
        send_ts,
        send_perf,
        first_stream_ts,
        first_content_ts,
        done_ts,
        stream_ttft_ms,
        content_ttft_ms,
        total_latency_ms,
        status,
        error,
        request_exception,
        stream_completed,
        content_chars,
    ):
        self.request_id = request_id
        self.response_id = response_id
        self.send_ts = send_ts
        self.send_perf = send_perf
        self.first_stream_ts = first_stream_ts
        self.first_content_ts = first_content_ts
        self.done_ts = done_ts
        self.stream_ttft_ms = stream_ttft_ms
        self.content_ttft_ms = content_ttft_ms
        self.total_latency_ms = total_latency_ms
        self.status = status
        self.error = error
        self.request_exception = request_exception
        self.stream_completed = stream_completed
        self.content_chars = content_chars


class MarkerInfo:
    def __init__(
        self,
        path,
        event,
        request_id,
        marker_ts,
        detected_ts,
        detected_perf,
        payload,
    ):
        self.path = path
        self.event = event
        self.request_id = request_id
        self.marker_ts = marker_ts
        self.detected_ts = detected_ts
        self.detected_perf = detected_perf
        self.payload = payload


def asdict(value):
    if isinstance(value, list):
        return [asdict(item) for item in value]
    if isinstance(value, dict):
        return {key: asdict(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return {key: asdict(item) for key, item in vars(value).items()}
    return value


def now_iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)) + (
        f".{int((ts % 1) * 1_000_000):06d}"
    )


def ms_or_na(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f} ms"


def mean_or_none(values: List[Optional[float]]) -> Optional[float]:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def max_or_none(values: List[Optional[float]]) -> Optional[float]:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return max(present)


def normalize_media_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme in ("file", "http", "https"):
        return value
    if parsed.scheme:
        return value
    return Path(value).absolute().as_uri()


def normalize_proxy_url(value: str) -> str:
    value = value.rstrip("/")
    if value.endswith("/v1/chat/completions"):
        return value
    return f"{value}/v1/chat/completions"


def load_json_file(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    with open(path, encoding="utf-8") as f:
        loaded = json.load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return loaded


def make_mm_payload(
    *,
    model: str,
    modality: str,
    url: str,
    prompt: str,
    max_tokens: int,
) -> Dict[str, Any]:
    if modality == "image":
        mm_part = {"type": "image_url", "image_url": {"url": url}}
    elif modality == "video":
        mm_part = {"type": "video_url", "video_url": {"url": url}}
    else:
        raise ValueError(f"unsupported modality: {modality}")
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    mm_part,
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": False},
    }


def prepare_payload(payload: Dict[str, Any], request_id: str) -> Dict[str, Any]:
    prepared = copy.deepcopy(payload)
    prepared["request_id"] = request_id
    prepared["stream"] = True
    prepared.setdefault("stream_options", {"include_usage": False})
    return prepared


def replace_mm_url(payload: Dict[str, Any], modality: str, url: str) -> Dict[str, Any]:
    """Return a copy of payload with the first image/video URL replaced."""
    key = f"{modality}_url"
    prepared = copy.deepcopy(payload)

    def visit(value: Any) -> bool:
        if isinstance(value, dict):
            if key in value:
                if isinstance(value[key], dict):
                    value[key]["url"] = url
                else:
                    value[key] = {"url": url}
                return True
            for child in value.values():
                if visit(child):
                    return True
        elif isinstance(value, list):
            for child in value:
                if visit(child):
                    return True
        return False

    if not visit(prepared):
        raise ValueError(f"payload template does not contain {key!r}")
    return prepared


def clear_marker_dir(marker_dir: Path) -> int:
    marker_dir.mkdir(parents=True, exist_ok=True)
    removed = 0
    for path in marker_dir.iterdir():
        if path.is_file() or path.is_symlink():
            path.unlink()
            removed += 1
    return removed


def parse_marker_file(
    path: Path,
) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    payload = None
    if not path.name.startswith("."):
        try:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                loaded = json.loads(text)
                if isinstance(loaded, dict):
                    payload = loaded
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            payload = None

    filename_event = None
    filename_request_id = None
    if "." in path.name and not path.name.startswith("."):
        filename_event, filename_request_id = path.name.split(".", 1)

    event = payload.get("event") if payload else None
    request_id = payload.get("request_id") if payload else None
    return (
        str(event or filename_event) if event or filename_event else None,
        (
            str(request_id or filename_request_id)
            if request_id or filename_request_id
            else None
        ),
        payload,
    )


def request_id_matches_marker(marker_request_id: str, formal_request_id: str) -> bool:
    chat_id = f"chatcmpl-{formal_request_id}"
    candidates = {formal_request_id, chat_id}
    if marker_request_id in candidates:
        return True

    # The EPD proxy may generate encoder child ids from the formal id:
    #   <formal>:<item-index>:<short-random>
    # vLLM's OpenAI server then prefixes that with "chatcmpl-".
    if any(
        marker_request_id.startswith(f"{candidate}:") for candidate in candidates
    ):
        return True

    # Unified vLLM may append a generated suffix to its internal request id.
    unified_prefix = f"{chat_id}-"
    return marker_request_id.startswith(unified_prefix) and len(
        marker_request_id
    ) > len(unified_prefix)


def find_marker_once(
    marker_dir: Path,
    trigger_event: str,
    formal_request_id: str,
) -> Optional[MarkerInfo]:
    try:
        paths = sorted(marker_dir.iterdir(), key=lambda item: item.stat().st_mtime_ns)
    except FileNotFoundError:
        return None

    for path in paths:
        if not path.is_file() or path.name.startswith("."):
            continue
        event, request_id, payload = parse_marker_file(path)
        if event != trigger_event or request_id is None:
            continue
        if not request_id_matches_marker(request_id, formal_request_id):
            continue
        detected_ts = time.time()
        return MarkerInfo(
            path=str(path),
            event=event,
            request_id=request_id,
            marker_ts=payload.get("ts") if payload else None,
            detected_ts=detected_ts,
            detected_perf=time.perf_counter(),
            payload=payload,
        )
    return None


async def wait_for_marker(
    *,
    marker_dir: Path,
    trigger_event: str,
    formal_request_id: str,
    timeout_s: float,
    poll_interval_ms: float,
    video_task: asyncio.Task,
) -> Optional[MarkerInfo]:
    deadline = time.perf_counter() + timeout_s
    sleep_s = max(poll_interval_ms / 1000.0, 0.001)
    while time.perf_counter() < deadline:
        marker = find_marker_once(marker_dir, trigger_event, formal_request_id)
        if marker is not None:
            return marker
        if video_task.done():
            return find_marker_once(marker_dir, trigger_event, formal_request_id)
        await asyncio.sleep(sleep_s)
    return None


def extract_delta_content(data: Dict[str, Any]) -> str:
    choices = data.get("choices")
    if not choices:
        return ""
    choice = choices[0] if isinstance(choices, list) else choices
    if not isinstance(choice, dict):
        return ""
    delta = choice.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str):
            return content
    message = choice.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
    return ""


def iter_sse_payloads(raw: bytes) -> List[str]:
    payloads = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            payloads.append(line[len("data:") :].strip())
    return payloads


async def send_streaming_request(
    session: Any,
    *,
    url: str,
    payload: Dict[str, Any],
    request_id: str,
    timeout_s: float,
) -> StreamMetrics:
    send_ts = time.time()
    send_perf = time.perf_counter()
    if aiohttp is None:
        raise RuntimeError("aiohttp is required to send benchmark requests")

    first_stream_perf = None
    first_content_perf = None
    response_id = None
    content_chars = 0
    status = None
    error = None
    request_exception = None
    stream_completed = False
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    headers = {
        "Content-Type": "application/json",
        "x-request-id": request_id,
    }

    try:
        async with session.post(
            url, json=payload, headers=headers, timeout=timeout
        ) as response:
            status = response.status
            if status != 200:
                error = await response.text()
                done_perf = time.perf_counter()
                return StreamMetrics(
                    request_id=request_id,
                    response_id=response_id,
                    send_ts=send_ts,
                    send_perf=send_perf,
                    first_stream_ts=None,
                    first_content_ts=None,
                    done_ts=time.time(),
                    stream_ttft_ms=None,
                    content_ttft_ms=None,
                    total_latency_ms=(done_perf - send_perf) * 1000.0,
                    status=status,
                    error=error,
                    request_exception=request_exception,
                    stream_completed=stream_completed,
                    content_chars=content_chars,
                )

            async for raw in response.content:
                for sse_payload in iter_sse_payloads(raw):
                    timestamp_perf = time.perf_counter()
                    if first_stream_perf is None:
                        first_stream_perf = timestamp_perf
                    if sse_payload == "[DONE]":
                        stream_completed = True
                        continue
                    try:
                        data = json.loads(sse_payload)
                    except json.JSONDecodeError:
                        continue
                    if response_id is None and isinstance(data.get("id"), str):
                        response_id = data["id"]
                    content = extract_delta_content(data)
                    if content:
                        content_chars += len(content)
                        if first_content_perf is None:
                            first_content_perf = timestamp_perf
            stream_completed = True
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        request_exception = type(exc).__name__
        error = repr(exc)

    done_perf = time.perf_counter()
    done_ts = time.time()
    return StreamMetrics(
        request_id=request_id,
        response_id=response_id,
        send_ts=send_ts,
        send_perf=send_perf,
        first_stream_ts=(
            send_ts + (first_stream_perf - send_perf)
            if first_stream_perf is not None
            else None
        ),
        first_content_ts=(
            send_ts + (first_content_perf - send_perf)
            if first_content_perf is not None
            else None
        ),
        done_ts=done_ts,
        stream_ttft_ms=(
            (first_stream_perf - send_perf) * 1000.0
            if first_stream_perf is not None
            else None
        ),
        content_ttft_ms=(
            (first_content_perf - send_perf) * 1000.0
            if first_content_perf is not None
            else None
        ),
        total_latency_ms=(done_perf - send_perf) * 1000.0,
        status=status,
        error=error,
        request_exception=request_exception,
        stream_completed=stream_completed,
        content_chars=content_chars,
    )


def request_succeeded(metrics: StreamMetrics) -> bool:
    return (
        metrics.status == 200
        and metrics.error is None
        and metrics.request_exception is None
        and metrics.stream_completed
    )


def formal_request_succeeded(metrics: StreamMetrics) -> bool:
    return request_succeeded(metrics) and metrics.content_ttft_ms is not None


def print_metrics(label: str, metrics: StreamMetrics) -> None:
    print(
        f"{label} TTFT/content TTFT/total latency: "
        f"{ms_or_na(metrics.stream_ttft_ms)} / "
        f"{ms_or_na(metrics.content_ttft_ms)} / "
        f"{metrics.total_latency_ms:.3f} ms"
    )
    if metrics.error:
        print(f"{label} error: status={metrics.status} error={metrics.error}")


def parse_image_indices(args: argparse.Namespace) -> List[int]:
    if args.image_indices:
        indices = []
        for raw in args.image_indices.split(","):
            raw = raw.strip()
            if not raw:
                continue
            indices.append(int(raw))
        if not indices:
            raise ValueError("--image-indices did not contain any indices")
        return indices
    if args.num_images < 1:
        raise ValueError("--num-images must be at least 1")
    return list(range(args.image_start_index, args.image_start_index + args.num_images))


def make_image_url(image_dir: str, pattern: str, idx: int) -> str:
    filename = pattern.format(idx=idx)
    image_dir = image_dir.rstrip("/")
    if image_dir.startswith(("file://", "http://", "https://")):
        return f"{image_dir}/{filename}"
    return normalize_media_url(f"{image_dir}/{filename}")


def build_image_urls(args: argparse.Namespace) -> Tuple[List[int], List[str]]:
    if args.image_url:
        urls = [normalize_media_url(url) for url in args.image_url]
        return list(range(len(urls))), urls
    image_indices = parse_image_indices(args)
    image_urls = [
        make_image_url(args.image_dir, args.image_pattern, idx)
        for idx in image_indices
    ]
    return image_indices, image_urls


def build_image_templates(
    *,
    args: argparse.Namespace,
    image_urls: List[str],
    image_payload_template: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if image_payload_template is not None:
        return [
            replace_mm_url(image_payload_template, "image", image_url)
            for image_url in image_urls
        ]
    return [
        make_mm_payload(
            model=args.model,
            modality="image",
            url=image_url,
            prompt=args.image_prompt,
            max_tokens=args.max_tokens,
        )
        for image_url in image_urls
    ]


def build_output_path(
    *,
    output_json: Optional[str],
    output_dir: Optional[str],
    tag: Optional[str],
    run_token: str,
) -> Optional[Path]:
    if output_json:
        path = Path(output_json)
    elif output_dir:
        tag_part = f"{tag}_" if tag else ""
        path = Path(output_dir) / f"phase_marker_multi_image_{tag_part}{run_token}.json"
    else:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Warm up EPD with one image and one video request, then send a "
            "formal video request, wait for an Encoder phase marker tied to "
            "that request, send N formal image requests, and report streaming "
            "latencies."
        )
    )
    parser.add_argument("--marker-dir", default=DEFAULT_MARKER_DIR)
    parser.add_argument("--trigger-event", default="video_encoder_start")
    parser.add_argument("--marker-timeout-s", type=float, default=60.0)
    parser.add_argument("--poll-interval-ms", type=float, default=5.0)
    parser.add_argument("--post-marker-delay-ms", type=float, default=0.0)
    parser.add_argument("--post-warmup-settle-s", type=float, default=1.0)
    parser.add_argument("--proxy-url", default=DEFAULT_PROXY_URL)
    parser.add_argument("--output-dir")
    parser.add_argument("--output-json")

    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--warmup-image-url",
        default=os.environ.get("WARMUP_IMAGE_URL", DEFAULT_WARMUP_IMAGE_URL),
    )
    parser.add_argument(
        "--warmup-video-url",
        default=os.environ.get("WARMUP_VIDEO_URL", DEFAULT_WARMUP_VIDEO_URL),
    )
    parser.add_argument("--skip-warmup-image", action="store_true")
    parser.add_argument("--skip-warmup-video", action="store_true")
    parser.add_argument(
        "--video-url", default=os.environ.get("VIDEO_URL", DEFAULT_VIDEO_URL)
    )
    parser.add_argument("--image-url", action="append")
    parser.add_argument("--image-prompt", default="Describe the image briefly.")
    parser.add_argument("--video-prompt", default="Describe the video briefly.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--request-timeout-s", type=float, default=300.0)
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--image-pattern", default=DEFAULT_IMAGE_PATTERN)
    parser.add_argument("--image-start-index", type=int, default=0)
    parser.add_argument(
        "--image-indices",
        help=(
            "Optional comma-separated image indices, e.g. 0,2,5,7. Overrides "
            "--num-images and --image-start-index."
        ),
    )
    parser.add_argument("--image-send-interval-ms", type=float, default=0.0)
    parser.add_argument(
        "--image-payload-file",
        help=(
            "Optional JSON file for image requests; request_id and stream are "
            "overwritten."
        ),
    )
    parser.add_argument(
        "--video-payload-file",
        help=(
            "Optional JSON file for video requests; request_id and stream are "
            "overwritten."
        ),
    )
    parser.add_argument(
        "--request-id-prefix",
        default="epd-phase",
        help="Prefix used for explicit x-request-id values.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Tag used in generated output file names.",
    )
    return parser


def validate_args_and_media(
    args: argparse.Namespace,
    image_urls: List[str],
    formal_video_url: str,
    warmup_image_url: str,
    warmup_video_url: str,
) -> None:
    if args.post_warmup_settle_s < 0:
        raise ValueError("--post-warmup-settle-s must be non-negative")
    if not args.skip_warmup_video and warmup_video_url == formal_video_url:
        raise ValueError("--warmup-video-url must differ from --video-url")
    if not args.skip_warmup_image and warmup_image_url in set(image_urls):
        raise ValueError("--warmup-image-url must not match any formal image URL")


def experiment_semantics(args: argparse.Namespace) -> str:
    if args.skip_warmup_image and args.skip_warmup_video:
        return "runtime-cold, workload-media-cold"
    if args.skip_warmup_image:
        return "video-runtime-warm, image-runtime-cold, workload-media-cold"
    if args.skip_warmup_video:
        return "image-runtime-warm, video-runtime-cold, workload-media-cold"
    return "runtime-warm, workload-media-cold"


def output_summary(
    *,
    args: argparse.Namespace,
    run_token: str,
    video_id: str,
    image_ids: List[str],
    image_indices: List[int],
    image_urls: List[str],
    image_send_records: List[Dict[str, Any]],
    warmup_image: Optional[StreamMetrics],
    warmup_video: Optional[StreamMetrics],
    marker: MarkerInfo,
    video_result: StreamMetrics,
    image_results: List[StreamMetrics],
    output_path: Optional[Path],
    success: bool,
    failure_reason: Optional[str],
) -> None:
    aggregate_image_metrics = {
        "mean_content_ttft_ms": mean_or_none(
            [metrics.content_ttft_ms for metrics in image_results]
        ),
        "max_content_ttft_ms": max_or_none(
            [metrics.content_ttft_ms for metrics in image_results]
        ),
        "mean_total_latency_ms": mean_or_none(
            [metrics.total_latency_ms for metrics in image_results]
        ),
        "max_total_latency_ms": max_or_none(
            [metrics.total_latency_ms for metrics in image_results]
        ),
    }

    summary = {
        "schema_version": 2,
        "experiment_semantics": experiment_semantics(args),
        "warmup_config": {
            "image_enabled": not args.skip_warmup_image,
            "video_enabled": not args.skip_warmup_video,
            "post_warmup_settle_s": args.post_warmup_settle_s,
        },
        "run_token": run_token,
        "success": success,
        "failure_reason": failure_reason,
        "video_request_id": video_id,
        "image_request_ids": image_ids,
        "request_ids": {
            "warmup_image": warmup_image.request_id if warmup_image else None,
            "warmup_video": warmup_video.request_id if warmup_video else None,
            "video": video_id,
            "images": image_ids,
        },
        "marker": asdict(marker),
        "warmup_urls": {
            "image": normalize_media_url(args.warmup_image_url),
            "video": normalize_media_url(args.warmup_video_url),
        },
        "formal_media_urls": {
            "video": normalize_media_url(args.video_url),
            "images": image_urls,
        },
        "image_urls": image_urls,
        "image_send_timestamps": [
            record["send_ts"] for record in image_send_records
        ],
        "image_send_records": image_send_records,
        "warmup": asdict(warmup_image),
        "warmups": {
            "image": asdict(warmup_image),
            "video": asdict(warmup_video),
        },
        "video": asdict(video_result),
        "images": [
            {
                "ordinal": ordinal,
                "image_index": image_indices[ordinal],
                "url": image_urls[ordinal],
                "metrics": asdict(image_result),
            }
            for ordinal, image_result in enumerate(image_results)
        ],
        "formal": {
            "video": asdict(video_result),
            "images": [asdict(image_result) for image_result in image_results],
        },
        "aggregate_image_metrics": aggregate_image_metrics,
        "args": vars(args),
    }
    if output_path:
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"output json: {output_path}")


async def run(args: argparse.Namespace) -> int:
    if aiohttp is None:
        print("ERROR: aiohttp is required to run the benchmark", file=sys.stderr)
        return 1

    args.proxy_url = normalize_proxy_url(args.proxy_url)
    image_indices, image_urls = build_image_urls(args)
    formal_video_url = normalize_media_url(args.video_url)
    warmup_image_url = normalize_media_url(args.warmup_image_url)
    warmup_video_url = normalize_media_url(args.warmup_video_url)
    try:
        validate_args_and_media(
            args,
            image_urls,
            formal_video_url,
            warmup_image_url,
            warmup_video_url,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    marker_dir = Path(args.marker_dir)
    removed_initial = clear_marker_dir(marker_dir)
    print(f"cleared stale marker files before warmup: {removed_initial}")

    image_payload_template = load_json_file(args.image_payload_file)
    image_templates = build_image_templates(
        args=args,
        image_urls=image_urls,
        image_payload_template=image_payload_template,
    )
    video_template = load_json_file(args.video_payload_file) or make_mm_payload(
        model=args.model,
        modality="video",
        url=formal_video_url,
        prompt=args.video_prompt,
        max_tokens=args.max_tokens,
    )
    video_template = replace_mm_url(video_template, "video", formal_video_url)

    warmup_image_template = make_mm_payload(
        model=args.model,
        modality="image",
        url=warmup_image_url,
        prompt=args.image_prompt,
        max_tokens=args.max_tokens,
    )
    warmup_video_template = replace_mm_url(video_template, "video", warmup_video_url)

    run_token = uuid.uuid4().hex[:10]
    warmup_image_id = f"{args.request_id_prefix}-warmup-image-{run_token}"
    warmup_video_id = f"{args.request_id_prefix}-warmup-video-{run_token}"
    video_id = f"{args.request_id_prefix}-video-{run_token}"
    image_ids = [
        f"{args.request_id_prefix}-image{ordinal}-{run_token}"
        for ordinal in range(len(image_urls))
    ]
    output_path = build_output_path(
        output_json=args.output_json,
        output_dir=args.output_dir,
        tag=args.tag,
        run_token=run_token,
    )

    warmup_image = None
    warmup_video = None
    video_result = None
    image_results = []
    marker = None
    image_send_records = []
    failure_reason = None

    async with aiohttp.ClientSession() as session:
        if not args.skip_warmup_image:
            warmup_payload = prepare_payload(warmup_image_template, warmup_image_id)
            warmup_image = await send_streaming_request(
                session,
                url=args.proxy_url,
                payload=warmup_payload,
                request_id=warmup_image_id,
                timeout_s=args.request_timeout_s,
            )
            if not request_succeeded(warmup_image):
                failure_reason = (
                    f"warmup image request failed: status={warmup_image.status} "
                    f"error={warmup_image.error}"
                )
                print(failure_reason, file=sys.stderr)
                if output_path:
                    output_summary(
                        args=args,
                        run_token=run_token,
                        video_id=video_id,
                        image_ids=image_ids,
                        image_indices=image_indices,
                        image_urls=image_urls,
                        image_send_records=image_send_records,
                        warmup_image=warmup_image,
                        warmup_video=warmup_video,
                        marker=MarkerInfo(None, None, None, None, None, None, None),
                        video_result=StreamMetrics(video_id, None, None, None, None, None, None, None, None, None, None, "not started", None, False, 0),
                        image_results=[],
                        output_path=output_path,
                        success=False,
                        failure_reason=failure_reason,
                    )
                return 1

        if not args.skip_warmup_video:
            warmup_payload = prepare_payload(warmup_video_template, warmup_video_id)
            warmup_video = await send_streaming_request(
                session,
                url=args.proxy_url,
                payload=warmup_payload,
                request_id=warmup_video_id,
                timeout_s=args.request_timeout_s,
            )
            if not request_succeeded(warmup_video):
                failure_reason = (
                    f"warmup video request failed: status={warmup_video.status} "
                    f"error={warmup_video.error}"
                )
                print(failure_reason, file=sys.stderr)
                if output_path:
                    output_summary(
                        args=args,
                        run_token=run_token,
                        video_id=video_id,
                        image_ids=image_ids,
                        image_indices=image_indices,
                        image_urls=image_urls,
                        image_send_records=image_send_records,
                        warmup_image=warmup_image,
                        warmup_video=warmup_video,
                        marker=MarkerInfo(None, None, None, None, None, None, None),
                        video_result=StreamMetrics(video_id, None, None, None, None, None, None, None, None, None, None, "not started", None, False, 0),
                        image_results=[],
                        output_path=output_path,
                        success=False,
                        failure_reason=failure_reason,
                    )
                return 1

        if args.post_warmup_settle_s:
            await asyncio.sleep(args.post_warmup_settle_s)

        removed = clear_marker_dir(marker_dir)
        print(f"cleared marker files after warmups: {removed}")

        video_payload = prepare_payload(video_template, video_id)
        video_task = asyncio.create_task(
            send_streaming_request(
                session,
                url=args.proxy_url,
                payload=video_payload,
                request_id=video_id,
                timeout_s=args.request_timeout_s,
            )
        )

        marker = await wait_for_marker(
            marker_dir=marker_dir,
            trigger_event=args.trigger_event,
            formal_request_id=video_id,
            timeout_s=args.marker_timeout_s,
            poll_interval_ms=args.poll_interval_ms,
            video_task=video_task,
        )

        if marker is None:
            failure_reason = (
                "marker not found within "
                f"{args.marker_timeout_s:.3f}s for event={args.trigger_event!r} "
                f"and video request id={video_id!r}"
            )
            print(f"ERROR: {failure_reason}", file=sys.stderr)
            if not video_task.done():
                video_task.cancel()
                try:
                    await video_task
                except asyncio.CancelledError:
                    pass
            else:
                video_result = await video_task
                print_metrics("video", video_result)
            if output_path:
                output_summary(
                    args=args,
                    run_token=run_token,
                    video_id=video_id,
                    image_ids=image_ids,
                    image_indices=image_indices,
                    image_urls=image_urls,
                    image_send_records=image_send_records,
                    warmup_image=warmup_image,
                    warmup_video=warmup_video,
                    marker=MarkerInfo(None, None, None, None, None, None, None),
                    video_result=video_result or StreamMetrics(video_id, None, None, None, None, None, None, None, None, None, None, "marker missing", None, False, 0),
                    image_results=[],
                    output_path=output_path,
                    success=False,
                    failure_reason=failure_reason,
                )
            return 2

        if args.post_marker_delay_ms > 0:
            await asyncio.sleep(args.post_marker_delay_ms / 1000.0)

        image_tasks = []
        interval_s = max(args.image_send_interval_ms, 0.0) / 1000.0
        for ordinal, (image_id, image_url, image_template) in enumerate(
            zip(image_ids, image_urls, image_templates)
        ):
            image_payload = prepare_payload(image_template, image_id)
            image_send_ts = time.time()
            image_send_records.append(
                {
                    "ordinal": ordinal,
                    "image_index": image_indices[ordinal],
                    "request_id": image_id,
                    "url": image_url,
                    "send_ts": image_send_ts,
                    "send_iso": now_iso(image_send_ts),
                }
            )
            image_tasks.append(
                asyncio.create_task(
                    send_streaming_request(
                        session,
                        url=args.proxy_url,
                        payload=image_payload,
                        request_id=image_id,
                        timeout_s=args.request_timeout_s,
                    )
                )
            )
            if interval_s > 0 and ordinal < len(image_ids) - 1:
                await asyncio.sleep(interval_s)

        gathered = await asyncio.gather(video_task, *image_tasks)
        video_result = gathered[0]
        image_results = list(gathered[1:])

    print(f"video request id: {video_id}")
    if video_result.response_id:
        print(f"video response id: {video_result.response_id}")
    for ordinal, image_result in enumerate(image_results):
        print(
            "image request id: "
            f"{image_result.request_id} "
            f"(idx={image_indices[ordinal]}, url={image_urls[ordinal]})"
        )
        if image_result.response_id:
            print(f"image response id: {image_result.response_id}")
    print(f"marker file detected: {marker.path}")
    print(f"marker event: {marker.event}")
    print(f"marker request id: {marker.request_id}")
    print(f"marker ts: {marker.marker_ts if marker.marker_ts is not None else 'n/a'}")
    print(
        "local detection timestamp: "
        f"{marker.detected_ts:.6f} ({now_iso(marker.detected_ts)})"
    )
    for record in image_send_records:
        print(
            "image send timestamp: "
            f"{record['request_id']} idx={record['image_index']} "
            f"{record['send_ts']:.6f} ({record['send_iso']})"
        )
    if warmup_image:
        print_metrics("warmup image", warmup_image)
    if warmup_video:
        print_metrics("warmup video", warmup_video)
    print_metrics("video", video_result)
    for ordinal, image_result in enumerate(image_results):
        print_metrics(f"image{ordinal}", image_result)

    has_image_error = any(
        not formal_request_succeeded(result) for result in image_results
    )
    success = formal_request_succeeded(video_result) and not has_image_error
    if not success and failure_reason is None:
        failure_reason = "formal video or image request failed"

    output_summary(
        args=args,
        run_token=run_token,
        video_id=video_id,
        image_ids=image_ids,
        image_indices=image_indices,
        image_urls=image_urls,
        image_send_records=image_send_records,
        warmup_image=warmup_image,
        warmup_video=warmup_video,
        marker=marker,
        video_result=video_result,
        image_results=image_results,
        output_path=output_path,
        success=success,
        failure_reason=failure_reason,
    )
    return 0 if success else 1


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    if hasattr(asyncio, "run"):
        return asyncio.run(run(args))
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(run(args))


if __name__ == "__main__":
    raise SystemExit(main())

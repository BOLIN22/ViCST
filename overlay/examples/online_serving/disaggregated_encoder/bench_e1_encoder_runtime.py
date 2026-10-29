#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one isolated E1 encoder-runtime measurement configuration.

This client intentionally sends requests sequentially.  Every media part gets
a unique user-provided UUID so identical bytes cannot reuse a multimodal
processor, encoder-output, or EPD connector cache entry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DEFAULT_PROXY_URL = "http://127.0.0.1:10001/v1/chat/completions"
DEFAULT_MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
from ablation_configs import DEFAULT_DATA_ROOT

DEFAULT_IMAGE_SOURCE = str(DEFAULT_DATA_ROOT / "mixed/images/warmup.jpg")
DEFAULT_VIDEO_360P = str(DEFAULT_DATA_ROOT / "mixed/videos/resolution_sweep/test3_360p.mp4")
DEFAULT_VIDEO_540P = str(DEFAULT_DATA_ROOT / "mixed/videos/resolution_sweep/test3_540p.mp4")
TRACE_FLAG = "VLLM_EPD_TRACE_ENCODER_RUNTIME"
RELEVANT_ENV = (
    TRACE_FLAG,
    "VLLM_DEEP_TRACE",
    "VLLM_PREFILL_READY_STATE_COMPARE",
    "VLLM_EPD_TRACE_PHASE_MARKER",
    "VLLM_EPD_TRACE_IMAGE_ADMISSION",
    "VLLM_EPD_VIDEO_CHUNK_ENABLE",
    "VLLM_EPD_VIDEO_CHUNK_MODE",
    "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY",
    "VLLM_EPD_VIDEO_CHUNK_SIZE_T",
    "VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS",
    "VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T",
    "VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T",
    "VLLM_EPD_VIDEO_CHUNK_STRICT",
    "VLLM_EPD_VIDEO_CHUNK_YIELD",
    "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY",
    "VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD",
    "VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS",
    "VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET",
    "VLLM_USE_PREFILL_READY_MMSTATE",
    "VLLM_PREFILL_READY_MMSTATE_STRICT",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(repo: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.rstrip()


def normalize_proxy_url(value: str) -> str:
    value = value.rstrip("/")
    if value.endswith("/v1/chat/completions"):
        return value
    return f"{value}/v1/chat/completions"


def media_url(path_or_url: str) -> str:
    parsed = urlsplit(path_or_url)
    if parsed.scheme:
        return path_or_url
    return Path(path_or_url).resolve().as_uri()


def parse_size(value: str) -> tuple[int, int]:
    try:
        width_text, height_text = value.lower().split("x", 1)
        width, height = int(width_text), int(height_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("image dimensions must be positive")
    return width, height


def safe_label(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() else "_" for ch in value)
    sanitized = sanitized.strip("_")
    if not sanitized:
        raise ValueError(f"label has no usable characters: {value!r}")
    return sanitized


def prepare_image(source: Path, size: tuple[int, int], output_dir: Path) -> Path:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - vLLM requires Pillow.
        raise RuntimeError("Pillow is required to prepare the image sweep") from exc

    width, height = size
    media_dir = output_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    output = media_dir / f"source_resized_{width}x{height}.png"
    with Image.open(source) as image:
        converted = image.convert("RGB")
        resized = converted.resize((width, height), Image.Resampling.LANCZOS)
        resized.save(output, format="PNG", optimize=False)
    return output


def make_payload(
    *,
    model: str,
    modality: str,
    url: str,
    media_uuid: str,
    request_id: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    mm_key = f"{modality}_url"
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": mm_key,
                        mm_key: {"url": url},
                        "uuid": media_uuid,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "request_id": request_id,
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }


def send_request(
    *, url: str, payload: dict[str, Any], request_id: str, timeout_s: float
) -> dict[str, Any]:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-request-id": request_id,
        },
        method="POST",
    )
    started_wall = utc_now()
    started = time.perf_counter()
    status: int | None = None
    response_id: str | None = None
    error: str | None = None
    response_bytes = 0
    try:
        with urlopen(request, timeout=timeout_s) as response:
            status = response.status
            raw = response.read()
            response_bytes = len(raw)
            decoded = json.loads(raw) if raw else {}
            if isinstance(decoded, dict) and isinstance(decoded.get("id"), str):
                response_id = decoded["id"]
    except HTTPError as exc:
        status = exc.code
        raw = exc.read()
        response_bytes = len(raw)
        error = raw.decode("utf-8", errors="replace") or repr(exc)
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        error = repr(exc)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "request_id": request_id,
        "response_id": response_id,
        "started_at": started_wall,
        "completed_at": utc_now(),
        "client_elapsed_ms": elapsed_ms,
        "status": status,
        "response_bytes": response_bytes,
        "error": error,
        "success": status == 200 and error is None,
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def validate_environment(args: argparse.Namespace) -> None:
    if os.environ.get(TRACE_FLAG) != "1":
        raise ValueError(f"{TRACE_FLAG}=1 is required")
    if args.modality == "video":
        expected = {
            "VLLM_EPD_VIDEO_CHUNK_ENABLE": "1",
            "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY": "fixed_t",
            "VLLM_EPD_VIDEO_CHUNK_SIZE_T": str(args.fixed_t),
            "VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS": "0",
            "VLLM_EPD_VIDEO_CHUNK_STRICT": "1",
        }
        mismatches = {
            key: (os.environ.get(key), value)
            for key, value in expected.items()
            if os.environ.get(key) != value
        }
        if mismatches:
            details = ", ".join(
                f"{key}={actual!r} (expected {wanted!r})"
                for key, (actual, wanted) in mismatches.items()
            )
            raise ValueError(f"video server environment mismatch: {details}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=("image", "video"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--proxy-url", default=DEFAULT_PROXY_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--warmup-repeats", type=int, default=2)
    parser.add_argument("--formal-repeats", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--prompt", default="Describe the visual content briefly.")
    parser.add_argument("--image-source", type=Path, default=Path(DEFAULT_IMAGE_SOURCE))
    parser.add_argument("--image-size", type=parse_size)
    parser.add_argument("--video-path", type=Path)
    parser.add_argument("--resolution-label")
    parser.add_argument("--fixed-t", type=int)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.warmup_repeats != 2:
        raise ValueError("E1 requires exactly 2 warmup requests per configuration")
    if args.formal_repeats != 10:
        raise ValueError("E1 requires exactly 10 formal requests per configuration")
    if args.max_tokens <= 0 or args.request_timeout_s <= 0:
        raise ValueError("max tokens and request timeout must be positive")
    if args.modality == "image":
        if args.image_size is None:
            raise ValueError("--image-size is required for image configurations")
        if not args.image_source.is_file():
            raise ValueError(f"image source does not exist: {args.image_source}")
    else:
        if args.video_path is None or not args.video_path.is_file():
            raise ValueError(f"video does not exist: {args.video_path}")
        if not args.resolution_label:
            raise ValueError("--resolution-label is required for video configurations")
        if args.fixed_t not in (1, 2, 4, 8):
            raise ValueError("--fixed-t must be one of 1, 2, 4, 8")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
        validate_environment(args)
    except ValueError as exc:
        parser.error(str(exc))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "benchmark_manifest.json"
    run_token = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"

    if args.modality == "image":
        prepared_path = prepare_image(args.image_source.resolve(), args.image_size, output_dir)
        width, height = args.image_size
        label = f"{width}x{height}"
        source_path = args.image_source.resolve()
        config: dict[str, Any] = {
            "modality": "image",
            "label": label,
            "image_width": width,
            "image_height": height,
            "image_source": str(source_path),
            "image_source_sha256": sha256_file(source_path),
            "prepared_media_path": str(prepared_path),
            "prepared_media_sha256": sha256_file(prepared_path),
        }
        request_media_url = prepared_path.as_uri()
    else:
        assert args.video_path is not None and args.fixed_t is not None
        source_path = args.video_path.resolve()
        label = args.resolution_label
        config = {
            "modality": "video",
            "label": label,
            "resolution_label": label,
            "fixed_t": args.fixed_t,
            "video_path": str(source_path),
            "video_sha256": sha256_file(source_path),
        }
        request_media_url = media_url(str(source_path))

    repo = Path(__file__).resolve().parents[3]
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "E1_encoder_runtime_proxy_validation",
        "started_at": utc_now(),
        "completed_at": None,
        "success": False,
        "failure_reason": None,
        "config": config,
        "request_policy": {
            "sequential": True,
            "max_in_flight": 1,
            "warmup_repeats": args.warmup_repeats,
            "formal_repeats": args.formal_repeats,
            "temperature": 0.0,
            "seed": 0,
            "max_tokens": args.max_tokens,
            "prompt": args.prompt,
        },
        "cache_busting": {
            "mechanism": "unique per-media chat content-part uuid",
            "scope": "every warmup and formal request",
            "request_id_alone_is_not_cache_busting": True,
            "mm_processor_kwargs_present": False,
        },
        "media_url": request_media_url,
        "proxy_url": normalize_proxy_url(args.proxy_url),
        "model": args.model,
        "run_token": run_token,
        "warmup_request_ids": [],
        "formal_request_ids": [],
        "requests": [],
        "environment": {key: os.environ.get(key) for key in RELEVANT_ENV},
        "provenance": {
            "argv": sys.argv,
            "cwd": os.getcwd(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "git_commit": git_output(repo, "rev-parse", "HEAD"),
            "git_status_short": git_output(repo, "status", "--short"),
        },
    }
    write_manifest(manifest_path, manifest)

    failure: str | None = None
    try:
        label_id = safe_label(label)
        phases = (("warmup", args.warmup_repeats), ("formal", args.formal_repeats))
        for phase, repeats in phases:
            for repetition in range(repeats):
                if args.modality == "image":
                    config_id = f"image-res_{label_id}"
                else:
                    config_id = f"video-res_{label_id}-t_{args.fixed_t}"
                request_id = (
                    f"e1-{config_id}-{phase}-rep_{repetition:02d}-{run_token}"
                )
                media_uuid = (
                    f"e1-media-{config_id}-{phase}-rep_{repetition:02d}-{run_token}"
                )
                if phase == "warmup":
                    manifest["warmup_request_ids"].append(request_id)
                else:
                    manifest["formal_request_ids"].append(request_id)

                payload = make_payload(
                    model=args.model,
                    modality=args.modality,
                    url=request_media_url,
                    media_uuid=media_uuid,
                    request_id=request_id,
                    prompt=args.prompt,
                    max_tokens=args.max_tokens,
                )
                result = send_request(
                    url=manifest["proxy_url"],
                    payload=payload,
                    request_id=request_id,
                    timeout_s=args.request_timeout_s,
                )
                result.update(
                    {
                        "phase": phase,
                        "repetition": repetition,
                        "media_uuid": media_uuid,
                    }
                )
                manifest["requests"].append(result)
                write_manifest(manifest_path, manifest)
                print(
                    f"{phase} rep={repetition:02d} request_id={request_id} "
                    f"status={result['status']} elapsed_ms={result['client_elapsed_ms']:.3f}",
                    flush=True,
                )
                if not result["success"]:
                    raise RuntimeError(
                        f"request failed: id={request_id} status={result['status']} "
                        f"error={result['error']}"
                    )
    except Exception as exc:  # noqa: BLE001 - persist full benchmark failure.
        failure = f"{type(exc).__name__}: {exc}"
        print(f"ERROR: {failure}", file=sys.stderr, flush=True)
    finally:
        manifest["completed_at"] = utc_now()
        manifest["failure_reason"] = failure
        manifest["success"] = failure is None
        write_manifest(manifest_path, manifest)
        print(f"manifest: {manifest_path}", flush=True)

    return 0 if failure is None else 1


if __name__ == "__main__":
    raise SystemExit(main())

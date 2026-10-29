# SPDX-License-Identifier: Apache-2.0
"""Configuration definitions for the EPD multimodal ablation suite."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# Separate generated data and results from the source tree. CLI flags take priority.
DEFAULT_WORKDIR = Path(os.environ.get(
    "VICST_WORKDIR", str(Path(__file__).resolve().parents[3] / "vicst-workdir")
)).expanduser().resolve()
DEFAULT_DATA_ROOT = DEFAULT_WORKDIR / "data"
DEFAULT_OUTPUT_ROOT = DEFAULT_WORKDIR / "experiments"
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_GPU_E = "0"
DEFAULT_GPU_PD = "1"
DEFAULT_ENCODE_PORT = "19534"
DEFAULT_PREFILL_DECODE_PORT = "19535"
DEFAULT_PROXY_PORT = "10001"
DEFAULT_TRIGGER_EVENT = "video_pre_encoder_ready"

CONTROLLED_ENV_VARS = frozenset(
    {
        "VLLM_USE_PREFILL_READY_MMSTATE",
        "VLLM_PREFILL_READY_MMSTATE_STRICT",
        "VLLM_PREFILL_READY_STATE_COMPARE",
        "VLLM_DEEP_TRACE",
        "VLLM_EPD_TRACE_PHASE_MARKER",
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
        "VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET",
        "VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS",
    }
)


def path_text(path: Path) -> str:
    posix = path.as_posix()
    return posix if posix.startswith("/") else str(path)


def file_uri(path: Path) -> str:
    posix = path.as_posix()
    if posix.startswith("/"):
        return f"file://{posix}"
    return path.resolve().as_uri()


@dataclass(frozen=True)
class AblationConfig:
    config_id: str
    name: str
    description: str
    env: dict[str, str]
    notes: tuple[str, ...] = ()
    validity_warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "description": self.description,
            "environment": dict(self.env),
            "notes": list(self.notes),
            "validity_warnings": list(self.validity_warnings),
        }


@dataclass(frozen=True)
class WorkloadDefaults:
    data_root: Path = DEFAULT_DATA_ROOT
    model: str = DEFAULT_MODEL
    gpu_e: str = DEFAULT_GPU_E
    gpu_pd: str = DEFAULT_GPU_PD
    encode_port: str = DEFAULT_ENCODE_PORT
    prefill_decode_port: str = DEFAULT_PREFILL_DECODE_PORT
    proxy_port: str = DEFAULT_PROXY_PORT
    num_images: int = 4
    image_start_index: int = 0
    image_pattern: str = "test_{idx}.jpg"
    trigger_event: str = DEFAULT_TRIGGER_EVENT
    marker_timeout_s: float = 120.0
    request_timeout_s: float = 600.0
    post_warmup_settle_s: float = 1.0
    post_marker_delay_ms: float = 0.0
    image_send_interval_ms: float = 0.0
    startup_timeout_s: float = 1800.0
    shutdown_timeout_s: float = 60.0
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def image_dir(self) -> Path:
        return self.data_root / "mixed" / "images"

    @property
    def video_dir(self) -> Path:
        return self.data_root / "mixed" / "videos"

    @property
    def warmup_image_url(self) -> str:
        return file_uri(self.image_dir / "warmup.jpg")

    @property
    def warmup_video_url(self) -> str:
        return file_uri(self.video_dir / "test0.mp4")

    @property
    def video_url(self) -> str:
        return file_uri(self.video_dir / "resolution_sweep" / "test3_540p.mp4")

    def service_env(self) -> dict[str, str]:
        env = {
            "MODEL": self.model,
            "GPU_E": self.gpu_e,
            "GPU_PD": self.gpu_pd,
            "ENCODE_PORT": self.encode_port,
            "PREFILL_DECODE_PORT": self.prefill_decode_port,
            "PROXY_PORT": self.proxy_port,
            "ALLOWED_LOCAL_MEDIA_PATH": path_text(self.data_root),
        }
        env.update(self.extra)
        return env

    def benchmark_args(self) -> list[str]:
        return [
            "--num-images",
            str(self.num_images),
            "--image-start-index",
            str(self.image_start_index),
            "--image-dir",
            path_text(self.image_dir),
            "--image-pattern",
            self.image_pattern,
            "--trigger-event",
            self.trigger_event,
            "--marker-timeout-s",
            str(self.marker_timeout_s),
            "--request-timeout-s",
            str(self.request_timeout_s),
            "--post-warmup-settle-s",
            str(self.post_warmup_settle_s),
            "--post-marker-delay-ms",
            str(self.post_marker_delay_ms),
            "--image-send-interval-ms",
            str(self.image_send_interval_ms),
            "--warmup-image-url",
            self.warmup_image_url,
            "--warmup-video-url",
            self.warmup_video_url,
            "--video-url",
            self.video_url,
        ]


def mode_env(*, correctness_mode: bool) -> dict[str, str]:
    env = {
        "VLLM_EPD_TRACE_PHASE_MARKER": "1",
        "VLLM_DEEP_TRACE": "1" if correctness_mode else "0",
        "VLLM_PREFILL_READY_STATE_COMPARE": "1" if correctness_mode else "0",
    }
    return env


def _chunk_common() -> dict[str, str]:
    return {
        "VLLM_EPD_VIDEO_CHUNK_ENABLE": "1",
        "VLLM_EPD_VIDEO_CHUNK_MODE": "post_processor_visual_encoder",
        "VLLM_EPD_VIDEO_CHUNK_STRICT": "1",
        "VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS": "0",
    }


def ablation_configs() -> dict[str, AblationConfig]:
    configs = [
        AblationConfig(
            "A0",
            "Original EPD baseline",
            "No prefill-ready state transfer and no video chunking.",
            {
                "VLLM_USE_PREFILL_READY_MMSTATE": "0",
                "VLLM_PREFILL_READY_MMSTATE_STRICT": "0",
                "VLLM_EPD_VIDEO_CHUNK_ENABLE": "0",
                "VLLM_EPD_VIDEO_CHUNK_YIELD": "0",
            },
        ),
        AblationConfig(
            "A1",
            "Prefill-ready state transfer only",
            "Enable prefill-ready state transfer without video chunking.",
            {
                "VLLM_USE_PREFILL_READY_MMSTATE": "1",
                "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
                "VLLM_EPD_VIDEO_CHUNK_ENABLE": "0",
                "VLLM_EPD_VIDEO_CHUNK_YIELD": "0",
            },
        ),
        AblationConfig(
            "A2",
            "State transfer + chunk execution, no image admission",
            (
                "Fixed-T chunk execution with scheduler-visible continuation "
                "boundaries but without admitting image requests between chunks."
            ),
            {
                "VLLM_USE_PREFILL_READY_MMSTATE": "1",
                "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
                **_chunk_common(),
                "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY": "fixed_t",
                "VLLM_EPD_VIDEO_CHUNK_SIZE_T": "4",
                "VLLM_EPD_VIDEO_CHUNK_YIELD": "1",
                "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY": "none",
                "VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD": "0",
            },
            notes=(
                "Uses the no-admission policy: chunk bootstrap and continuation "
                "remain enabled, while waiting images are fenced at video "
                "chunk boundaries.",
            ),
        ),
        AblationConfig(
            "A3",
            "Fixed-T chunking + image-first yield",
            "Fixed temporal chunks with one waiting image admitted per boundary.",
            {
                "VLLM_USE_PREFILL_READY_MMSTATE": "1",
                "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
                **_chunk_common(),
                "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY": "fixed_t",
                "VLLM_EPD_VIDEO_CHUNK_SIZE_T": "4",
                "VLLM_EPD_VIDEO_CHUNK_YIELD": "1",
                "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY": "image_first",
                "VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD": "1",
            },
        ),
        AblationConfig(
            "A4",
            "Fixed-T chunking + image-token-budget admission",
            "Fixed temporal chunks with image admission constrained by visual tokens.",
            {
                "VLLM_USE_PREFILL_READY_MMSTATE": "1",
                "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
                **_chunk_common(),
                "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY": "fixed_t",
                "VLLM_EPD_VIDEO_CHUNK_SIZE_T": "4",
                "VLLM_EPD_VIDEO_CHUNK_YIELD": "1",
                "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY": "image_token_budget",
                "VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET": "1000",
            },
            notes=(
                "The current image_token_budget scheduler policy does not use "
                "VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD.",
            ),
        ),
        AblationConfig(
            "A5",
            "Final candidate",
            "Target-visual-token chunk sizing with token-budget image admission.",
            {
                "VLLM_USE_PREFILL_READY_MMSTATE": "1",
                "VLLM_PREFILL_READY_MMSTATE_STRICT": "1",
                **_chunk_common(),
                "VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY": "target_visual_tokens",
                "VLLM_EPD_VIDEO_CHUNK_SIZE_T": "0",
                "VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS": "2000",
                "VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T": "1",
                "VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T": "0",
                "VLLM_EPD_VIDEO_CHUNK_YIELD": "1",
                "VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY": "image_token_budget",
                "VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET": "1000",
            },
        ),
    ]
    return {config.config_id: config for config in configs}


def select_configs(
    *,
    only: str | None = None,
    skip: str | None = None,
) -> list[AblationConfig]:
    configs = ablation_configs()
    selected_ids = list(configs)
    if only:
        requested = [item.strip() for item in only.split(",") if item.strip()]
        unknown = [item for item in requested if item not in configs]
        if unknown:
            raise ValueError(f"unknown config id(s): {', '.join(unknown)}")
        selected_ids = requested
    if skip:
        skipped = {item.strip() for item in skip.split(",") if item.strip()}
        unknown = sorted(skipped - set(configs))
        if unknown:
            raise ValueError(f"unknown config id(s): {', '.join(unknown)}")
        selected_ids = [item for item in selected_ids if item not in skipped]
    return [configs[item] for item in selected_ids]


def config_experiment_name(prefix: str, config: AblationConfig) -> str:
    return f"{prefix}_{config.config_id}"

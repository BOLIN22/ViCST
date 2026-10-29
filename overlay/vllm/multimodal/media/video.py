# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import base64
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from vllm import envs
from vllm.v1.deep_trace import (
    deep_trace,
    get_deep_trace_event_prefix_from_role,
    get_deep_trace_request_id,
    get_deep_trace_worker_role,
)

from ..video import VIDEO_LOADER_REGISTRY
from .base import MediaIO
from .image import ImageMediaIO


class VideoMediaIO(MediaIO[tuple[npt.NDArray, dict[str, Any]]]):
    def __init__(
        self,
        image_io: ImageMediaIO,
        num_frames: int = 32,
        **kwargs,
    ) -> None:
        super().__init__()

        self.image_io = image_io
        self.num_frames = num_frames
        # `kwargs` contains custom arguments from
        # --media-io-kwargs for this modality.
        # They can be passed to the underlying
        # media loaders (e.g. custom implementations)
        # for flexible control.

        # Allow per-request override of video backend via kwargs.
        # This enables users to specify a different backend than the
        # global VLLM_VIDEO_LOADER_BACKEND env var, e.g.:
        #   --media-io-kwargs '{"video": {"video_backend": "torchcodec"}}'
        video_loader_backend = (
            kwargs.pop("video_backend", None) or envs.VLLM_VIDEO_LOADER_BACKEND
        )
        self.kwargs = kwargs
        self.trace_request_id = get_deep_trace_request_id()
        self.video_loader = VIDEO_LOADER_REGISTRY.load(video_loader_backend)

    def load_bytes(self, data: bytes) -> tuple[npt.NDArray, dict[str, Any]]:
        start_time = time.perf_counter()
        frames: npt.NDArray | None = None
        metadata: dict[str, Any] | None = None
        worker_role = get_deep_trace_worker_role()
        event_prefix = get_deep_trace_event_prefix_from_role(worker_role)
        deep_trace(
            "video_decode_start",
            request_id=self.trace_request_id,
            modality="video",
            num_frames=None,
            elapsed_ms=None,
        )
        deep_trace(
            f"{event_prefix}_video_decode_start",
            worker_role=worker_role,
            request_id=self.trace_request_id,
            parent_request_id=None,
            child_request_id=None,
            modality="video",
            phase="video_decode",
            num_frames=None,
            fps=None,
            video_duration=None,
            elapsed_ms=None,
        )
        try:
            frames, metadata = self.video_loader.load_bytes(
                data, num_frames=self.num_frames, **self.kwargs
            )
            return frames, metadata
        finally:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            deep_trace(
                "video_decode_end",
                request_id=self.trace_request_id,
                modality="video",
                num_frames=None if frames is None else int(frames.shape[0]),
                elapsed_ms=elapsed_ms,
            )
            deep_trace(
                f"{event_prefix}_video_decode_end",
                worker_role=worker_role,
                request_id=self.trace_request_id,
                parent_request_id=None,
                child_request_id=None,
                modality="video",
                phase="video_decode",
                num_frames=None if frames is None else int(frames.shape[0]),
                fps=_metadata_value(metadata, "fps"),
                video_duration=_metadata_value(metadata, "duration"),
                elapsed_ms=elapsed_ms,
            )

    def load_base64(
        self, media_type: str, data: str
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        if media_type.lower() == "video/jpeg":
            start_time = time.perf_counter()
            frames: npt.NDArray | None = None
            worker_role = get_deep_trace_worker_role()
            event_prefix = get_deep_trace_event_prefix_from_role(worker_role)
            deep_trace(
                "video_decode_start",
                request_id=self.trace_request_id,
                modality="video",
                num_frames=None,
                elapsed_ms=None,
            )
            deep_trace(
                f"{event_prefix}_video_decode_start",
                worker_role=worker_role,
                request_id=self.trace_request_id,
                parent_request_id=None,
                child_request_id=None,
                modality="video",
                phase="video_decode",
                num_frames=None,
                fps=None,
                video_duration=None,
                elapsed_ms=None,
            )
            load_frame = partial(
                self.image_io.load_base64,
                "image/jpeg",
            )

            try:
                frames = np.stack(
                    [
                        np.asarray(load_frame(frame_data))
                        for frame_data in data.split(",")
                    ]
                )
                return frames, {}
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                deep_trace(
                    "video_decode_end",
                    request_id=self.trace_request_id,
                    modality="video",
                    num_frames=None if frames is None else int(frames.shape[0]),
                    elapsed_ms=elapsed_ms,
                )
                deep_trace(
                    f"{event_prefix}_video_decode_end",
                    worker_role=worker_role,
                    request_id=self.trace_request_id,
                    parent_request_id=None,
                    child_request_id=None,
                    modality="video",
                    phase="video_decode",
                    num_frames=None if frames is None else int(frames.shape[0]),
                    fps=None,
                    video_duration=None,
                    elapsed_ms=elapsed_ms,
                )

        return self.load_bytes(base64.b64decode(data))

    def load_file(self, filepath: Path) -> tuple[npt.NDArray, dict[str, Any]]:
        with filepath.open("rb") as f:
            data = f.read()

        return self.load_bytes(data)

    def encode_base64(
        self,
        media: npt.NDArray,
        *,
        video_format: str = "JPEG",
    ) -> str:
        video = media

        if video_format == "JPEG":
            encode_frame = partial(
                self.image_io.encode_base64,
                image_format=video_format,
            )

            return ",".join(encode_frame(Image.fromarray(frame)) for frame in video)

        msg = "Only JPEG format is supported for now."
        raise NotImplementedError(msg)


def _metadata_value(metadata: dict[str, Any] | None, key: str) -> Any:
    if not isinstance(metadata, dict):
        return None
    return metadata.get(key)

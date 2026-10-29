# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Define EC connector functionality mixin for model runners.
"""

import time
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING

import torch

from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorBase
from vllm.logger import init_logger
from vllm.v1.deep_trace import (
    active_phase_end,
    active_phase_start,
    deep_trace,
    get_deep_trace_event_prefix,
    get_deep_trace_worker_role,
)
from vllm.v1.outputs import ECConnectorOutput

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)


def _tensor_trace_fields(tensor: torch.Tensor | None) -> dict[str, object]:
    if tensor is None:
        return {
            "tensor_shape": None,
            "tensor_dtype": None,
            "num_visual_tokens": None,
            "num_bytes": None,
        }
    return {
        "tensor_shape": list(tensor.shape),
        "tensor_dtype": str(tensor.dtype),
        "num_visual_tokens": int(tensor.shape[0]) if tensor.ndim > 0 else None,
        "num_bytes": int(tensor.numel() * tensor.element_size()),
    }


def _cache_path_for_connector(connector: object, mm_hash: str) -> str | None:
    path_fn = getattr(connector, "_generate_filename_debug", None)
    if callable(path_fn):
        try:
            return str(path_fn(mm_hash))
        except Exception:
            return None
    return None


# Defined as a EC connector functionality mixin for ModelRunner (GPU, TPU)
class ECConnectorModelRunnerMixin:
    @staticmethod
    def maybe_save_ec_to_connector(
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
        request_id: str | None = None,
        modality: str | None = None,
    ):
        if not has_ec_transfer():
            logger.debug("Not have ec transfer please check")
            return
        connector = get_ec_transfer()
        start_time = time.perf_counter()
        tensor = encoder_cache.get(mm_hash)
        worker_role = get_deep_trace_worker_role("encoder")
        event_prefix = get_deep_trace_event_prefix("e")
        cache_path = _cache_path_for_connector(connector, mm_hash)
        logger.info(
            "epd_ec_save_begin request_id=%s modality=%s cache_key=%s "
            "cache_path=%s tensor_shape=%s",
            request_id, modality, mm_hash, cache_path,
            tuple(tensor.shape) if tensor is not None else None,
        )
        active_start_ts = active_phase_start(
            phase="ec_save",
            request_id=request_id,
            modality=modality,
            worker_role=worker_role,
            cache_key=mm_hash,
        )
        deep_trace(
            "ec_connector_save_start",
            request_id=request_id,
            cache_key=mm_hash,
            cache_path=cache_path,
            modality=modality,
            elapsed_ms=None,
        )
        deep_trace(
            f"{event_prefix}_ec_save_start",
            worker_role=worker_role,
            request_id=request_id,
            parent_request_id=None,
            child_request_id=None,
            modality=modality,
            phase="ec_save",
            cache_key=mm_hash,
            identifier=mm_hash,
            cache_path=cache_path,
            **_tensor_trace_fields(tensor),
            elapsed_ms=None,
        )
        connector.save_caches(encoder_cache=encoder_cache, mm_hash=mm_hash)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "epd_ec_save_end request_id=%s modality=%s cache_key=%s "
            "cache_path=%s elapsed_ms=%.3f",
            request_id, modality, mm_hash, cache_path, elapsed_ms,
        )
        deep_trace(
            "ec_connector_save_end",
            request_id=request_id,
            cache_key=mm_hash,
            cache_path=cache_path,
            modality=modality,
            elapsed_ms=elapsed_ms,
        )
        deep_trace(
            f"{event_prefix}_ec_save_end",
            worker_role=worker_role,
            request_id=request_id,
            parent_request_id=None,
            child_request_id=None,
            modality=modality,
            phase="ec_save",
            cache_key=mm_hash,
            identifier=mm_hash,
            cache_path=cache_path,
            **_tensor_trace_fields(tensor),
            elapsed_ms=elapsed_ms,
        )
        active_phase_end(
            phase="ec_save",
            request_id=request_id,
            modality=modality,
            start_ts=active_start_ts,
            worker_role=worker_role,
        )

    @staticmethod
    def get_finished_ec_transfers(
        scheduler_output: "SchedulerOutput",
    ) -> tuple[set[str] | None, set[str] | None]:
        if has_ec_transfer():
            return get_ec_transfer().get_finished(scheduler_output.finished_req_ids)
        return None, None

    @staticmethod
    def maybe_get_ec_connector_output(
        scheduler_output: "SchedulerOutput",
        encoder_cache: dict[str, torch.Tensor],
        **kwargs,
    ) -> AbstractContextManager[ECConnectorOutput | None]:
        return (
            ECConnectorModelRunnerMixin._get_ec_connector_output(
                scheduler_output, encoder_cache, **kwargs
            )
            if has_ec_transfer()
            else nullcontext()
        )

    # This context manager must be used within an active forward context.
    # It encapsulates the entire EC connector lifecycle within execute_model
    @staticmethod
    @contextmanager
    def _get_ec_connector_output(
        scheduler_output: "SchedulerOutput",
        encoder_cache: dict[str, torch.Tensor],
        **kwargs,
    ) -> Generator[ECConnectorOutput, None, None]:
        output = ECConnectorOutput()

        ec_connector = get_ec_transfer()
        assert isinstance(ec_connector, ECConnectorBase)
        assert scheduler_output.ec_connector_metadata is not None
        ec_connector.bind_connector_metadata(scheduler_output.ec_connector_metadata)

        # Load caches for consumer or both roles
        if ec_connector.is_consumer:
            load_cache_keys = _get_ec_metadata_cache_keys(
                scheduler_output.ec_connector_metadata
            )
            start_time = time.perf_counter()
            worker_role = get_deep_trace_worker_role("pd")
            event_prefix = get_deep_trace_event_prefix("pd")
            deep_trace(
                "ec_connector_load_start",
                request_id=None,
                cache_key=load_cache_keys,
                cache_path=None,
                elapsed_ms=None,
            )
            deep_trace(
                f"{event_prefix}_ec_load_start",
                worker_role=worker_role,
                request_id=None,
                parent_request_id=None,
                child_request_id=None,
                modality="unknown",
                phase="ec_load",
                cache_key=load_cache_keys,
                identifier=load_cache_keys,
                cache_path=None,
                tensor_shape=None,
                tensor_dtype=None,
                num_visual_tokens=None,
                num_bytes=None,
                elapsed_ms=None,
            )
            logger.info("ec_connector_load_start cache_key=%s", load_cache_keys)
            ec_connector.start_load_caches(encoder_cache, **kwargs)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            loaded_tensors = {
                key: _tensor_trace_fields(encoder_cache.get(key))
                for key in (load_cache_keys or [])
            }
            deep_trace(
                "ec_connector_load_end",
                request_id=None,
                cache_key=load_cache_keys,
                cache_path=None,
                elapsed_ms=elapsed_ms,
            )
            deep_trace(
                f"{event_prefix}_ec_load_end",
                worker_role=worker_role,
                request_id=None,
                parent_request_id=None,
                child_request_id=None,
                modality="unknown",
                phase="ec_load",
                cache_key=load_cache_keys,
                identifier=load_cache_keys,
                cache_path=None,
                loaded_tensors=loaded_tensors,
                elapsed_ms=elapsed_ms,
            )
            logger.info(
                "ec_connector_load_end cache_key=%s elapsed_ms=%.3f",
                load_cache_keys,
                elapsed_ms,
            )

        try:
            yield output
        finally:
            output.finished_sending, output.finished_recving = (
                ec_connector.get_finished(scheduler_output.finished_req_ids)
            )

            ec_connector.clear_connector_metadata()


def _get_ec_metadata_cache_keys(metadata: object) -> list[str] | None:
    mm_datas = getattr(metadata, "mm_datas", None)
    if mm_datas is None:
        return None
    return [str(getattr(mm_data, "mm_hash", mm_data)) for mm_data in mm_datas]

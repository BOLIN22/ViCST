# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import threading
import time
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

DEEP_TRACE_ENABLED = os.environ.get("VLLM_DEEP_TRACE") == "1"
PHASE_MARKER_ENABLED = os.environ.get("VLLM_EPD_TRACE_PHASE_MARKER") == "1"
ENCODER_RUNTIME_TRACE_ENABLED = (
    os.environ.get("VLLM_EPD_TRACE_ENCODER_RUNTIME") == "1"
)
PHASE_MARKER_DIR = os.environ.get(
    "VLLM_EPD_PHASE_MARKER_DIR", "/tmp/vllm_epd_phase_markers"
)
_DEEP_TRACE_REQUEST_ID: ContextVar[str | None] = ContextVar(
    "vllm_deep_trace_request_id", default=None
)
_ENCODER_RUNTIME_TRACE_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar(
    "vllm_encoder_runtime_trace_context", default=None
)
_ACTIVE_PHASE: dict[str, Any] = {
    "active_request_id": None,
    "active_parent_request_id": None,
    "active_modality": None,
    "active_phase": "idle",
    "phase_start_ts": None,
}
_ACTIVE_PHASE_LOCK = threading.Lock()


def _json_default(value: Any) -> Any:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {
            "type": type(value).__name__,
            "shape": list(shape),
        }
    return str(value)


def deep_trace_ts() -> float:
    return time.perf_counter()


def deep_trace(event: str, **fields: Any) -> None:
    if not DEEP_TRACE_ENABLED:
        return
    try:
        payload = {
            "ts": deep_trace_ts(),
            "event": event,
            "pid": os.getpid(),
            "thread_id": threading.get_ident(),
            **fields,
        }
        print(
            "VLLM_DEEP_TRACE "
            + json.dumps(payload, default=_json_default, separators=(",", ":")),
            flush=True,
        )
    except Exception:
        logger.debug("Failed to emit VLLM_DEEP_TRACE event %s", event, exc_info=True)


def emit_encoder_runtime_trace(
    *,
    modality: str,
    encoder_output_token_count: int,
    encoder_runtime_ms: float,
    input_patch_count: int | None = None,
    chunk_idx: int | None = None,
    num_chunks: int | None = None,
    chunk_size_t: int | None = None,
    chunk_expected_size: int | None = None,
    expected_size: int | None = None,
) -> None:
    """Emit one CUDA-timed visual-encoder invocation record."""
    if not ENCODER_RUNTIME_TRACE_ENABLED:
        return
    context = _ENCODER_RUNTIME_TRACE_CONTEXT.get()
    if context is None:
        # Exclude model profiling and other calls not tied to scheduled requests.
        return
    try:
        payload = {
            "event": "visual_encoder_runtime",
            "ts": deep_trace_ts(),
            "pid": os.getpid(),
            "thread_id": threading.get_ident(),
            **context,
            "modality": modality,
            # This is the number of merged embedding rows returned by the
            # visual tower, not the raw input patch count.
            "visual_token_count": encoder_output_token_count,
            "encoder_output_token_count": encoder_output_token_count,
            "input_patch_count": input_patch_count,
            "encoder_runtime_ms": encoder_runtime_ms,
            "chunk_idx": chunk_idx,
            "num_chunks": num_chunks,
            "chunk_size_t": chunk_size_t,
            "chunk_expected_size": chunk_expected_size,
        }
        if expected_size is not None:
            payload["expected_size"] = expected_size
        print(
            "VLLM_EPD_ENCODER_RUNTIME "
            + json.dumps(payload, default=_json_default, separators=(",", ":")),
            flush=True,
        )
    except Exception:
        logger.debug("Failed to emit encoder runtime trace", exc_info=True)


def get_active_phase_snapshot() -> dict[str, Any]:
    with _ACTIVE_PHASE_LOCK:
        return {
            "current_active_request_id": _ACTIVE_PHASE["active_request_id"],
            "current_active_parent_request_id": _ACTIVE_PHASE[
                "active_parent_request_id"
            ],
            "current_active_modality": _ACTIVE_PHASE["active_modality"],
            "current_active_phase": _ACTIVE_PHASE["active_phase"],
        }


def active_phase_start(
    *,
    phase: str,
    request_id: str | None,
    modality: str | None,
    worker_role: str = "encoder",
    parent_request_id: str | None = None,
    **fields: Any,
) -> float:
    start_ts = deep_trace_ts()
    with _ACTIVE_PHASE_LOCK:
        _ACTIVE_PHASE.update(
            {
                "active_request_id": request_id,
                "active_parent_request_id": parent_request_id,
                "active_modality": modality,
                "active_phase": phase,
                "phase_start_ts": start_ts,
            }
        )
    deep_trace(
        "e_active_phase_start",
        worker_role=worker_role,
        active_request_id=request_id,
        active_parent_request_id=parent_request_id,
        active_modality=modality,
        active_phase=phase,
        phase=phase,
        request_id=request_id,
        parent_request_id=parent_request_id,
        modality=modality,
        **fields,
    )
    write_phase_marker(
        event=f"{phase}_start",
        request_id=request_id,
        modality=modality,
        phase=phase,
    )
    return start_ts


def active_phase_end(
    *,
    phase: str,
    request_id: str | None,
    modality: str | None,
    start_ts: float | None,
    worker_role: str = "encoder",
    parent_request_id: str | None = None,
    **fields: Any,
) -> None:
    end_ts = deep_trace_ts()
    elapsed_ms = None if start_ts is None else (end_ts - start_ts) * 1000.0
    deep_trace(
        "e_active_phase_end",
        worker_role=worker_role,
        active_request_id=request_id,
        active_parent_request_id=parent_request_id,
        active_modality=modality,
        active_phase=phase,
        phase=phase,
        request_id=request_id,
        parent_request_id=parent_request_id,
        modality=modality,
        elapsed_ms=elapsed_ms,
        **fields,
    )
    with _ACTIVE_PHASE_LOCK:
        if (
            _ACTIVE_PHASE["active_request_id"] == request_id
            and _ACTIVE_PHASE["active_phase"] == phase
        ):
            _ACTIVE_PHASE.update(
                {
                    "active_request_id": None,
                    "active_parent_request_id": None,
                    "active_modality": None,
                    "active_phase": "idle",
                    "phase_start_ts": None,
                }
            )
    write_phase_marker(
        event=f"{phase}_end",
        request_id=request_id,
        modality=modality,
        phase=phase,
    )


def write_phase_marker(
    *,
    event: str,
    request_id: str | None,
    modality: str | None,
    phase: str,
) -> None:
    if not PHASE_MARKER_ENABLED:
        return
    if not request_id:
        return
    marker_event = event
    if phase == "mm_encoder":
        marker_event = f"{modality or 'unknown'}_encoder_{event.rsplit('_', 1)[-1]}"
    elif phase == "ec_save":
        marker_event = f"{modality or 'unknown'}_ec_save_{event.rsplit('_', 1)[-1]}"
    marker_name = f"{marker_event}.{request_id}"
    payload = {
        "ts": deep_trace_ts(),
        "event": marker_event,
        "request_id": request_id,
        "modality": modality,
        "phase": phase,
        "pid": os.getpid(),
        "thread_id": threading.get_ident(),
    }
    try:
        marker_dir = Path(PHASE_MARKER_DIR)
        marker_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = marker_dir / f".{marker_name}.tmp.{os.getpid()}"
        final_path = marker_dir / marker_name
        tmp_path.write_text(
            json.dumps(payload, default=_json_default, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_path, final_path)
    except Exception:
        logger.warning(
            "Failed to write EPD phase marker event=%s request_id=%s",
            marker_event,
            request_id,
            exc_info=True,
        )


def get_deep_trace_request_id() -> str | None:
    return _DEEP_TRACE_REQUEST_ID.get()


def get_encoder_runtime_trace_context() -> dict[str, Any] | None:
    return _ENCODER_RUNTIME_TRACE_CONTEXT.get()


def get_deep_trace_worker_role(default: str = "unknown") -> str:
    role = os.environ.get("VLLM_EPD_WORKER_ROLE", default).lower()
    if role in ("e", "encoder"):
        return "encoder"
    if role in ("p", "pd", "prefill", "decode"):
        return "pd"
    return role


def get_deep_trace_event_prefix(default: str = "e") -> str:
    role = get_deep_trace_worker_role(default)
    if role == "encoder":
        return "e"
    if role == "pd":
        return "pd"
    return role


def get_deep_trace_worker_role_from_config(
    vllm_config: Any,
    default: str = "encoder",
) -> str:
    ec_config = getattr(vllm_config, "ec_transfer_config", None)
    if ec_config is not None:
        if getattr(ec_config, "is_ec_producer", False) and not getattr(
            ec_config, "is_ec_consumer", False
        ):
            return "encoder"
        if getattr(ec_config, "is_ec_consumer", False) and not getattr(
            ec_config, "is_ec_producer", False
        ):
            return "pd"
    return get_deep_trace_worker_role(default)


def get_deep_trace_event_prefix_from_role(role: str) -> str:
    if role == "encoder":
        return "e"
    if role == "pd":
        return "pd"
    return role


def set_deep_trace_request_id(request_id: str | None) -> Token[str | None]:
    return _DEEP_TRACE_REQUEST_ID.set(request_id)


def set_encoder_runtime_trace_context(
    context: dict[str, Any],
) -> Token[dict[str, Any] | None]:
    return _ENCODER_RUNTIME_TRACE_CONTEXT.set(context)


def reset_deep_trace_request_id(token: Token[str | None]) -> None:
    _DEEP_TRACE_REQUEST_ID.reset(token)


def reset_encoder_runtime_trace_context(
    token: Token[dict[str, Any] | None],
) -> None:
    _ENCODER_RUNTIME_TRACE_CONTEXT.reset(token)

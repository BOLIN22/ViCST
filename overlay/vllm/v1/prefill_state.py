# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.deep_trace import deep_trace

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal.inputs import MultiModalFeatureSpec

logger = init_logger(__name__)

_STATE_VERSION = 1
_LARGE_MM_KWARG_KEYS = {
    "pixel_values",
    "pixel_values_videos",
    "image_embeds",
    "video_embeds",
}


@dataclass(frozen=True)
class SavedVideoMediaState:
    request_id: str
    state_id: str
    state_path: str
    map_path: str


def maybe_dump_or_compare_video_media_state(
    vllm_config: "VllmConfig",
    request_id: str,
    mm_features: list["MultiModalFeatureSpec"] | None,
    prompt_token_ids: list[int] | None,
) -> None:
    if not mm_features:
        return

    state_transfer_enabled = prefill_ready_mmstate_enabled()
    strict_transfer = (
        state_transfer_enabled and prefill_ready_mmstate_strict_enabled()
    )
    state_compare_enabled = prefill_ready_state_compare_enabled()
    state_export_required = prefill_ready_state_export_required()
    if not state_export_required and not state_compare_enabled:
        return
    video_feature_count = _count_video_features(mm_features)

    ec_config = getattr(vllm_config, "ec_transfer_config", None)
    if ec_config is None:
        if strict_transfer and video_feature_count:
            logger.error(
                "prefill_state_strict_failure request_id=%s reason=%s "
                "state_transfer_enabled=%s strict=%s expected_videos=%d",
                request_id,
                "ec_transfer_config_missing",
                state_transfer_enabled,
                strict_transfer,
                video_feature_count,
            )
            raise RuntimeError(
                "prefill-ready state transfer is strict, but "
                "ec_transfer_config is unavailable"
            )
        return

    try:
        logger.info(
            "prefill_ready_state_flags request_id=%s "
            "state_transfer_enabled=%s strict=%s "
            "state_export_required=%s state_compare_enabled=%s",
            request_id,
            state_transfer_enabled,
            strict_transfer,
            state_export_required,
            state_compare_enabled,
        )
        if ec_config.is_ec_producer and state_export_required:
            saved_states = _save_video_media_states(
                vllm_config,
                request_id=request_id,
                mm_features=mm_features,
                prompt_token_ids=prompt_token_ids,
                strict=strict_transfer,
            )
            if strict_transfer and video_feature_count:
                _validate_saved_video_media_states(
                    request_id=request_id,
                    expected_video_count=video_feature_count,
                    saved_states=saved_states,
                )
        if ec_config.is_ec_consumer and state_compare_enabled:
            _compare_video_media_states(
                vllm_config,
                request_id=request_id,
                mm_features=mm_features,
                prompt_token_ids=prompt_token_ids,
            )
    except Exception:
        if strict_transfer:
            logger.exception(
                "prefill_state_error request_id=%s "
                "state_transfer_enabled=%s strict=%s expected_videos=%d",
                request_id,
                state_transfer_enabled,
                strict_transfer,
                video_feature_count,
            )
        else:
            logger.warning(
                "prefill_state_error request_id=%s "
                "state_transfer_enabled=%s strict=%s expected_videos=%d",
                request_id,
                state_transfer_enabled,
                strict_transfer,
                video_feature_count,
                exc_info=True,
            )
        if strict_transfer:
            logger.error(
                "prefill_state_strict_failure request_id=%s reason=%s "
                "state_transfer_enabled=%s strict=%s expected_videos=%d",
                request_id,
                "state_export_error",
                state_transfer_enabled,
                strict_transfer,
                video_feature_count,
            )
            raise


def _save_video_media_states(
    vllm_config: "VllmConfig",
    *,
    request_id: str,
    mm_features: list["MultiModalFeatureSpec"],
    prompt_token_ids: list[int] | None,
    strict: bool = False,
) -> list[SavedVideoMediaState]:
    video_feature_count = _count_video_features(mm_features)
    storage_path = _get_shared_storage_path(vllm_config)
    if storage_path is None:
        if strict and video_feature_count:
            raise RuntimeError(
                "prefill-ready state export requires shared_storage_path"
            )
        return []

    map_path = _state_map_path(storage_path, request_id)
    if map_path is None:
        if strict and video_feature_count:
            raise RuntimeError(
                "prefill-ready state export requires a non-empty request_id "
                "to write state_map"
            )

    os.makedirs(storage_path, exist_ok=True)
    saved_states: list[SavedVideoMediaState] = []
    for feature in mm_features:
        if feature.modality != "video":
            continue

        state = _build_video_media_state(
            vllm_config,
            request_id=request_id,
            role="encoder",
            feature=feature,
            prompt_token_ids=prompt_token_ids,
        )
        state_path = _state_path(storage_path, state)
        state["state_path"] = state_path
        state_id = state.get("mm_hash") or state.get("identifier")
        if strict and not state_id:
            raise RuntimeError(
                "prefill-ready state export requires mm_hash or identifier "
                f"(request_id={request_id})"
            )
        log_fields = _state_log_fields(state)
        start_ts = time.perf_counter()
        logger.info("prefill_state_save_start %s", _json_dumps(log_fields))
        deep_trace(
            "e_prefill_state_save_start",
            worker_role="encoder",
            parent_request_id=None,
            child_request_id=request_id,
            phase="prefill_state_save",
            elapsed_ms=None,
            **log_fields,
        )
        _torch_save(state, state_path)
        if strict and not os.path.exists(state_path):
            raise RuntimeError(
                "prefill-ready state file missing after save "
                f"(request_id={request_id}, state_path={state_path})"
            )

        if map_path is not None:
            _write_state_map(
                map_path,
                request_id=request_id,
                mm_hash=state.get("mm_hash"),
                identifier=state.get("identifier"),
                state_path=state_path,
            )
            if strict and not os.path.exists(map_path):
                raise RuntimeError(
                    "prefill-ready state map missing after save "
                    f"(request_id={request_id}, map_path={map_path})"
                )
            logger.info(
                "prefill_state_map_written request_id=%s map_path=%s "
                "state_path=%s mm_hash=%s identifier=%s",
                request_id,
                map_path,
                state_path,
                state.get("mm_hash"),
                state.get("identifier"),
            )
            saved_states.append(
                SavedVideoMediaState(
                    request_id=request_id,
                    state_id=str(state_id),
                    state_path=state_path,
                    map_path=map_path,
                )
            )

        logger.info("prefill_state_save_end %s", _json_dumps(log_fields))
        deep_trace(
            "e_prefill_state_save_end",
            worker_role="encoder",
            parent_request_id=None,
            child_request_id=request_id,
            phase="prefill_state_save",
            elapsed_ms=(time.perf_counter() - start_ts) * 1000,
            **log_fields,
        )
    return saved_states


def _count_video_features(
    mm_features: list["MultiModalFeatureSpec"] | None,
) -> int:
    if not mm_features:
        return 0
    return sum(
        1
        for feature in mm_features
        if getattr(feature, "modality", None) == "video"
    )


def _validate_saved_video_media_states(
    *,
    request_id: str,
    expected_video_count: int,
    saved_states: list[SavedVideoMediaState],
) -> None:
    if len(saved_states) != expected_video_count:
        raise RuntimeError(
            "prefill-ready state export saved an unexpected number of video "
            f"states (request_id={request_id}, expected={expected_video_count}, "
            f"saved={len(saved_states)})"
        )
    for saved_state in saved_states:
        if not os.path.exists(saved_state.state_path):
            raise RuntimeError(
                "prefill-ready state file missing after export "
                f"(request_id={request_id}, state_path={saved_state.state_path})"
            )
        if not os.path.exists(saved_state.map_path):
            raise RuntimeError(
                "prefill-ready state map missing after export "
                f"(request_id={request_id}, map_path={saved_state.map_path})"
            )


def _compare_video_media_states(
    vllm_config: "VllmConfig",
    *,
    request_id: str,
    mm_features: list["MultiModalFeatureSpec"],
    prompt_token_ids: list[int] | None,
) -> None:
    storage_path = _get_shared_storage_path(vllm_config)
    if storage_path is None:
        return

    for feature in mm_features:
        if feature.modality != "video":
            continue

        pd_state = _build_video_media_state(
            vllm_config,
            request_id=request_id,
            role="pd",
            feature=feature,
            prompt_token_ids=prompt_token_ids,
        )
        state_path = _find_state_path(storage_path, pd_state)
        logger.info(
            "prefill_state_compare_start %s",
            _json_dumps(
                {
                    "request_id": request_id,
                    "state_path": state_path,
                    "mm_hash": pd_state.get("mm_hash"),
                    "identifier": pd_state.get("identifier"),
                    "pd_video_grid_thw": pd_state.get("video_grid_thw"),
                    "pd_num_visual_tokens": pd_state.get("num_visual_tokens"),
                    "pd_mm_position_summary": pd_state.get("mm_position_summary"),
                }
            ),
        )

        if state_path is None or not os.path.exists(state_path):
            logger.info(
                "prefill_state_compare_skipped %s",
                _json_dumps(
                    {
                        "request_id": request_id,
                        "reason": "state_missing",
                        "mm_hash": pd_state.get("mm_hash"),
                        "identifier": pd_state.get("identifier"),
                    }
                ),
            )
            continue

        e_state = _torch_load(state_path)
        mismatched_fields = _compare_state_fields(e_state, pd_state)
        compare_result = "match" if not mismatched_fields else "mismatch"
        logger.info(
            "prefill_state_compare_end %s",
            _json_dumps(
                {
                    "request_id": request_id,
                    "state_path": state_path,
                    "compare_result": compare_result,
                    "mismatched_fields": mismatched_fields,
                    "pd_video_grid_thw": pd_state.get("video_grid_thw"),
                    "e_video_grid_thw": e_state.get("video_grid_thw"),
                    "pd_num_visual_tokens": pd_state.get("num_visual_tokens"),
                    "e_num_visual_tokens": e_state.get("num_visual_tokens"),
                    "pd_mm_position_summary": pd_state.get("mm_position_summary"),
                    "e_mm_position_summary": e_state.get("mm_position_summary"),
                    "pd_prompt_token_ids_len": pd_state.get("prompt_token_ids_len"),
                    "e_prompt_token_ids_len": e_state.get("prompt_token_ids_len"),
                }
            ),
        )


def _build_video_media_state(
    vllm_config: "VllmConfig",
    *,
    request_id: str,
    role: str,
    feature: "MultiModalFeatureSpec",
    prompt_token_ids: list[int] | None,
) -> dict[str, Any]:
    mm_position = feature.mm_position
    video_grid_thw = _feature_data_as_small_value(feature, "video_grid_thw")
    second_per_grid_ts = _feature_data_as_small_value(feature, "second_per_grid_ts")
    num_encoder_embeds = mm_position.get_num_embeds()

    return {
        "version": _STATE_VERSION,
        "model_name": _get_model_name(vllm_config),
        "role": role,
        "request_id": request_id,
        "child_request_id": request_id,
        "mm_hash": feature.mm_hash,
        "identifier": feature.identifier,
        "modality": "video",
        "video_grid_thw": video_grid_thw,
        "second_per_grid_ts": second_per_grid_ts,
        "num_visual_tokens": num_encoder_embeds,
        "num_encoder_embeds": num_encoder_embeds,
        "required_budget": num_encoder_embeds,
        "num_placeholder_tokens": mm_position.length,
        "mm_position_summary": _summarize_mm_position(mm_position),
        "mm_placeholders": _placeholder_ranges(mm_position),
        "placeholder_ranges": _placeholder_ranges(mm_position),
        "prompt_token_ids_len": (
            None if prompt_token_ids is None else len(prompt_token_ids)
        ),
        "mm_kwargs_summary": _summarize_mm_kwargs(feature),
        "media_metadata": _media_metadata(feature, video_grid_thw),
    }


def _compare_state_fields(
    e_state: dict[str, Any],
    pd_state: dict[str, Any],
) -> list[str]:
    fields = (
        "mm_hash",
        "identifier",
        "video_grid_thw",
        "second_per_grid_ts",
        "num_visual_tokens",
        "required_budget",
        "num_placeholder_tokens",
        "mm_position_summary",
        "placeholder_ranges",
        "mm_placeholders",
    )
    return [
        field
        for field in fields
        if _normalize_for_compare(e_state.get(field))
        != _normalize_for_compare(pd_state.get(field))
    ]


def _get_shared_storage_path(vllm_config: "VllmConfig") -> str | None:
    ec_config = getattr(vllm_config, "ec_transfer_config", None)
    if ec_config is None:
        return None
    storage_path = ec_config.get_from_extra_config("shared_storage_path", "/tmp")
    return None if storage_path is None else str(storage_path)


def prefill_ready_mmstate_enabled() -> bool:
    """Real prefill-ready state transfer for proxy/PD consumption."""
    return envs.VLLM_USE_PREFILL_READY_MMSTATE


def prefill_ready_mmstate_strict_enabled() -> bool:
    """Fail instead of falling back for the real state-transfer path."""
    return envs.VLLM_PREFILL_READY_MMSTATE_STRICT


def prefill_ready_state_compare_enabled() -> bool:
    """Extra correctness validation; not required for normal transfer."""
    return envs.VLLM_PREFILL_READY_STATE_COMPARE


def prefill_ready_state_export_required() -> bool:
    """Build/export state when transfer is active or comparison needs it."""
    return prefill_ready_mmstate_enabled() or prefill_ready_state_compare_enabled()


def prefill_ready_mmstate_storage_path(default: str = "/tmp") -> str:
    return os.environ.get("EC_SHARED_STORAGE_PATH", default)


def state_map_path_for_request(storage_path: str, request_id: str) -> str | None:
    return _state_map_path(storage_path, request_id)


def video_media_state_path(storage_path: str, state_id: str) -> str:
    return os.path.join(storage_path, f"{_safe_filename(str(state_id))}.mmstate.pt")


def find_video_media_state_path(storage_path: str, state_id: str) -> str | None:
    path = video_media_state_path(storage_path, state_id)
    return path if os.path.exists(path) else None


VideoMediaState = dict[str, Any]


def load_video_media_state(
    state_id: str,
    storage_path: str | None = None,
) -> VideoMediaState:
    storage_path = storage_path or prefill_ready_mmstate_storage_path()
    path = video_media_state_path(storage_path, state_id)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return _torch_load(path)


def _get_model_name(vllm_config: "VllmConfig") -> str | None:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    return getattr(model_config, "model", None) or getattr(
        model_config, "served_model_name", None
    )


def _state_path(storage_path: str, state: dict[str, Any]) -> str:
    key = state.get("mm_hash") or state.get("identifier")
    return os.path.join(storage_path, f"{_safe_filename(str(key))}.mmstate.pt")


def _find_state_path(storage_path: str, state: dict[str, Any]) -> str | None:
    keys = [state.get("mm_hash"), state.get("identifier")]
    for key in keys:
        if key is None:
            continue
        path = os.path.join(storage_path, f"{_safe_filename(str(key))}.mmstate.pt")
        if os.path.exists(path):
            return path
    key = state.get("mm_hash") or state.get("identifier")
    return None if key is None else os.path.join(storage_path, f"{key}.mmstate.pt")


def _state_map_path(storage_path: str, request_id: str) -> str | None:
    if not request_id:
        return None
    return os.path.join(storage_path, f"{_safe_filename(request_id)}.state_map.json")


def _safe_filename(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(os.sep, "_")


def _write_state_map(
    path: str,
    *,
    request_id: str,
    mm_hash: Any,
    identifier: Any,
    state_path: str,
) -> None:
    payload = {
        "request_id": request_id,
        "mm_hash": mm_hash,
        "identifier": identifier,
        "state_path": state_path,
    }
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True)
    os.replace(tmp_path, path)


def _torch_save(state: dict[str, Any], path: str) -> None:
    import torch

    tmp_path = f"{path}.tmp.{os.getpid()}.{time.time_ns()}"
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def _torch_load(path: str) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _feature_data_as_small_value(
    feature: "MultiModalFeatureSpec",
    key: str,
) -> Any:
    data = _feature_data(feature, key)
    return _small_value(data)


def _feature_data(feature: "MultiModalFeatureSpec", key: str) -> Any:
    if feature.data is None:
        return None
    elem = feature.data.get(key)
    if elem is None:
        return None
    return getattr(elem, "data", elem)


def _small_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "numel"):
        tensor = value.detach().cpu()
        if tensor.numel() <= 64:
            return tensor.tolist()
        return _tensor_summary(tensor)
    if isinstance(value, (list, tuple)):
        return [_small_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _small_value(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _summarize_mm_kwargs(feature: "MultiModalFeatureSpec") -> dict[str, Any] | None:
    if feature.data is None:
        return None
    summary = {}
    for key, elem in feature.data.items():
        value = getattr(elem, "data", elem)
        if key in _LARGE_MM_KWARG_KEYS:
            summary[key] = _tensor_summary(value)
        else:
            summary[key] = _small_value(value)
    return summary


def _tensor_summary(value: Any) -> dict[str, Any]:
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    numel = value.numel() if hasattr(value, "numel") else None
    return {
        "type": type(value).__name__,
        "shape": None if shape is None else list(shape),
        "dtype": None if dtype is None else str(dtype),
        "numel": numel,
    }


def _summarize_mm_position(mm_position: Any) -> dict[str, Any]:
    is_embed = getattr(mm_position, "is_embed", None)
    summary = {
        "offset": mm_position.offset,
        "length": mm_position.length,
        "num_embeds": mm_position.get_num_embeds(),
        "embed_ranges": _placeholder_ranges(mm_position),
    }
    if is_embed is not None:
        if hasattr(is_embed, "detach"):
            tensor = is_embed.detach().cpu()
            summary["is_embed_shape"] = list(tensor.shape)
            summary["is_embed_true_count"] = int(tensor.sum().item())
        else:
            summary["is_embed"] = _small_value(is_embed)
    return summary


def _placeholder_ranges(mm_position: Any) -> list[list[int]] | None:
    try:
        return [list(item) for item in mm_position.extract_embeds_range()]
    except Exception:
        return None


def _media_metadata(
    feature: "MultiModalFeatureSpec",
    video_grid_thw: Any,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    num_frames = _feature_data_as_small_value(feature, "num_frames")
    if num_frames is not None:
        metadata["num_frames"] = num_frames
    elif isinstance(video_grid_thw, list) and video_grid_thw:
        first_grid = video_grid_thw[0]
        if isinstance(first_grid, list) and first_grid:
            metadata["num_frames"] = first_grid[0]
    return metadata


def _state_log_fields(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "request_id": state.get("request_id"),
        "state_path": state.get("state_path"),
        "mm_hash": state.get("mm_hash"),
        "identifier": state.get("identifier"),
        "modality": state.get("modality"),
        "video_grid_thw": state.get("video_grid_thw"),
        "second_per_grid_ts": state.get("second_per_grid_ts"),
        "num_visual_tokens": state.get("num_visual_tokens"),
        "num_placeholder_tokens": state.get("num_placeholder_tokens"),
        "mm_position_summary": state.get("mm_position_summary"),
    }


def _normalize_for_compare(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, tuple):
        return [_normalize_for_compare(item) for item in value]
    if isinstance(value, list):
        return [_normalize_for_compare(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _normalize_for_compare(value[key])
            for key in sorted(value, key=str)
        }
    return value


def _json_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(
        payload,
        default=str,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )

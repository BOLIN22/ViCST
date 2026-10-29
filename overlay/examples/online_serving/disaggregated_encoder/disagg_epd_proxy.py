#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
disagg_encoder_proxy.py

Proxy that routes OpenAI-compatible “/v1/chat/completions” requests to two
clusters:
  • encode  (multimodal feature extraction)
  • decode  (language-model inference)

For MM input we:
    1. Extract *every* image/audio item.
    2. Fire N concurrent requests to the encoder cluster
       (one request per item, with **all text removed**).
    3. Wait for all of them to succeed.
    4. Forward the *original* request to a decode server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import time
import uuid
from collections.abc import AsyncIterator

import aiohttp
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from vllm.v1.prefill_state import (
    find_video_media_state_path,
    prefill_ready_mmstate_enabled,
    prefill_ready_mmstate_strict_enabled,
    prefill_ready_mmstate_storage_path,
    state_map_path_for_request,
)

###############################################################################
# FastAPI app & global state
###############################################################################

PROXY_TRACE_ENABLED = os.environ.get("VLLM_EPD_PROXY_TRACE", "1") == "1"
logging.basicConfig(
    level=logging.DEBUG if PROXY_TRACE_ENABLED else logging.WARNING,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger("proxy")
if not PROXY_TRACE_ENABLED:
    logger.setLevel(logging.WARNING)

app = FastAPI()
encode_session: aiohttp.ClientSession | None = None
prefill_session: aiohttp.ClientSession | None = None
decode_session: aiohttp.ClientSession | None = None
outbound_connector: aiohttp.TCPConnector | None = None


def proxy_keepalive_timeout_s() -> float | None:
    """An unset override preserves aiohttp's existing connector default."""
    raw = os.environ.get("VLLM_EPD_PROXY_KEEPALIVE_TIMEOUT_S")
    if raw is None:
        return None
    try:
        timeout_s = float(raw)
    except ValueError as exc:
        raise ValueError("VLLM_EPD_PROXY_KEEPALIVE_TIMEOUT_S must be a "
                         "positive finite number of seconds") from exc
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("VLLM_EPD_PROXY_KEEPALIVE_TIMEOUT_S must be a "
                         "positive finite number of seconds")
    return timeout_s

###############################################################################
# Utils
###############################################################################


MM_TYPES = {"image_url",  "video_url", "audio_url", "input_audio"}


def mm_modality(mm_type: str | None) -> str | None:
    if mm_type == "image_url":
        return "image"
    if mm_type == "video_url":
        return "video"
    if mm_type in ("audio_url", "input_audio"):
        return "audio"
    return mm_type


def mm_trace_fields(mm_items: list[dict]) -> dict:
    modalities = [mm_modality(item.get("type")) for item in mm_items]
    modality_counts: dict[str, int] = {}
    for modality in modalities:
        if modality is not None:
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
    return {
        "mm_count": len(mm_items),
        "mm_types": [item.get("type") for item in mm_items],
        "modalities": modalities,
        "modality_counts": modality_counts,
    }


def trace_epd(req_id: str, event: str, **fields) -> None:
    if not PROXY_TRACE_ENABLED:
        return
    try:
        logger.info(
            "EPD_TRACE %s",
            json.dumps(
                {
                    "request_id": req_id,
                    "event": event,
                    "ts": time.perf_counter(),
                    "time": time.time(),
                    "worker_role": "proxy",
                    "pid": os.getpid(),
                    **fields,
                },
                sort_keys=True,
            ),
        )
    except Exception:
        logger.exception("[%s] Failed to emit EPD_TRACE event %s", req_id, event)


def extract_mm_items(request_data: dict) -> list[dict]:
    """
    Return *all* image/audio items that appear anywhere in `messages`.

    Each returned dict looks like:
        { "type": "image_url", "image_url": {...} }
    """
    items: list[dict] = []
    for msg in request_data.get("messages", []):
        content = msg.get("content")
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") in MM_TYPES:
                items.append(item)
    return items


def _state_map_candidate_ids(child_req_id: str) -> list[str]:
    candidate_ids = [child_req_id]

    if child_req_id.startswith("chatcmpl-"):
        candidate_ids.append(child_req_id[len("chatcmpl-"):])
    else:
        candidate_ids.append(f"chatcmpl-{child_req_id}")

    # 去重但保持顺序
    seen = set()
    result = []
    for candidate in candidate_ids:
        if candidate not in seen:
            result.append(candidate)
            seen.add(candidate)
    return result


def _strict_transfer_enabled() -> bool:
    return (
        prefill_ready_mmstate_enabled()
        and prefill_ready_mmstate_strict_enabled()
    )


def _strict_example_connector_cache_path(
    storage_path: str, identifier: object
) -> str | None:
    """Mirror ECExampleConnector's shared-filesystem key layout.

    The strict prefill-ready prototype uses ``identifier`` as its EC key,
    whereas the state file may be keyed by a different ``mm_hash``. Keep this
    connector-specific check separate from the generic video-state rewrite.
    """
    if not isinstance(identifier, str) or not identifier:
        return None
    if identifier in {".", ".."} or os.path.basename(identifier) != identifier:
        return None
    return os.path.join(storage_path, identifier, "encoder_cache.safetensors")


def _count_video_url_items(request_data: dict) -> int:
    count = 0
    for msg in request_data.get("messages", []):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        count += sum(
            1
            for item in content
            if isinstance(item, dict) and item.get("type") == "video_url"
        )
    return count


def _count_video_state_items(request_data: dict) -> int:
    count = 0
    for msg in request_data.get("messages", []):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        count += sum(
            1
            for item in content
            if isinstance(item, dict) and item.get("type") == "video_state"
        )
    return count


def _format_mmstate_failure(
    *,
    req_id: str,
    child_req_id: str | None,
    item_index: int | None,
    storage_path: str,
    reason: str,
    candidate_paths: list[str] | None = None,
    map_path: str | None = None,
    state_path: str | None = None,
) -> str:
    return (
        "Prefill-ready state transfer is enabled in strict mode, but the "
        "encoder did not produce a valid state artifact "
        f"(parent_request_id={req_id}, child_request_id={child_req_id}, "
        f"video_item_index={item_index}, storage_path={storage_path}, "
        f"candidate_paths={candidate_paths}, map_path={map_path}, "
        f"state_path={state_path}, reason={reason}, strict=true)"
    )


def _handle_mmstate_failure(
    *,
    req_id: str,
    child_req_id: str | None,
    item_index: int | None,
    storage_path: str,
    reason: str,
    candidate_paths: list[str] | None = None,
    map_path: str | None = None,
    state_path: str | None = None,
    exc_info: bool = False,
) -> None:
    strict = _strict_transfer_enabled()
    log_message = (
        "[%s] proxy_mmstate_strict_failure parent_request_id=%s "
        "child_request_id=%s video_item_index=%s storage_path=%s "
        "candidate_paths=%s map_path=%s state_path=%s reason=%s strict=%s"
    )
    if strict:
        logger.error(
            log_message,
            req_id,
            req_id,
            child_req_id,
            item_index,
            storage_path,
            candidate_paths,
            map_path,
            state_path,
            reason,
            "true",
            exc_info=exc_info,
        )
        raise HTTPException(
            status_code=502,
            detail=_format_mmstate_failure(
                req_id=req_id,
                child_req_id=child_req_id,
                item_index=item_index,
                storage_path=storage_path,
                reason=reason,
                candidate_paths=candidate_paths,
                map_path=map_path,
                state_path=state_path,
            ),
        )
    logger.warning(
        "[%s] proxy_mmstate_fallback parent_request_id=%s child_request_id=%s "
        "video_item_index=%s storage_path=%s candidate_paths=%s map_path=%s "
        "state_path=%s reason=%s strict=false",
        req_id,
        req_id,
        child_req_id,
        item_index,
        storage_path,
        candidate_paths,
        map_path,
        state_path,
        reason,
        exc_info=exc_info,
    )


def _load_mmstate_rewrite(
    req_id: str,
    child_req_id: str,
    item_index: int,
) -> dict | None:
    storage_path = prefill_ready_mmstate_storage_path()

    map_path = None
    matched_child_req_id = None
    candidate_paths = []

    for candidate_id in _state_map_candidate_ids(child_req_id):
        candidate_path = state_map_path_for_request(storage_path, candidate_id)
        if candidate_path is not None:
            candidate_paths.append(candidate_path)
        logger.info(
            "[%s] proxy_state_map_candidate child_request_id=%s "
            "candidate_request_id=%s path=%s",
            req_id,
            child_req_id,
            candidate_id,
            candidate_path,
        )
        if candidate_path is not None and os.path.exists(candidate_path):
            map_path = candidate_path
            matched_child_req_id = candidate_id
            logger.info(
                "[%s] proxy_state_map_found child_request_id=%s "
                "matched_request_id=%s path=%s",
                req_id,
                child_req_id,
                matched_child_req_id,
                map_path,
            )
            break

    logger.info(
        "[%s] proxy_encoder_child_request_id=%s "
        "proxy_expected_state_map_path=%s",
        req_id,
        child_req_id,
        map_path,
    )

    if map_path is None:
        logger.warning(
            "[%s] proxy_found_mmstate=false state_id=null item_index=%d "
            "state_transfer_enabled=true reason=state_map_missing "
            "child_request_id=%s storage_path=%s",
            req_id,
            item_index,
            child_req_id,
            storage_path,
        )
        _handle_mmstate_failure(
            req_id=req_id,
            child_req_id=child_req_id,
            item_index=item_index,
            storage_path=storage_path,
            reason="state_map_missing",
            candidate_paths=candidate_paths,
        )
        return None

    try:
        with open(map_path, encoding="utf-8") as f:
            state_map = json.load(f)
    except Exception:
        logger.info(
            "[%s] proxy_found_mmstate=false state_id=null item_index=%d",
            req_id,
            item_index,
        )
        _handle_mmstate_failure(
            req_id=req_id,
            child_req_id=child_req_id,
            item_index=item_index,
            storage_path=storage_path,
            reason="state_map_parse_failed",
            candidate_paths=candidate_paths,
            map_path=map_path,
            exc_info=True,
        )
        return None

    state_id = state_map.get("mm_hash") or state_map.get("identifier")
    if not state_id:
        logger.info(
            "[%s] proxy_found_mmstate=false state_id=null item_index=%d",
            req_id,
            item_index,
        )
        _handle_mmstate_failure(
            req_id=req_id,
            child_req_id=child_req_id,
            item_index=item_index,
            storage_path=storage_path,
            reason="state_id_missing",
            candidate_paths=candidate_paths,
            map_path=map_path,
        )
        return None

    state_path = state_map.get("state_path")
    if not state_path:
        state_path = find_video_media_state_path(storage_path, str(state_id))
    if not state_path:
        logger.info(
            "[%s] proxy_found_mmstate=false state_id=%s item_index=%d "
            "state_path=null",
            req_id,
            state_id,
            item_index,
        )
        _handle_mmstate_failure(
            req_id=req_id,
            child_req_id=child_req_id,
            item_index=item_index,
            storage_path=storage_path,
            reason="state_path_missing",
            candidate_paths=candidate_paths,
            map_path=map_path,
        )
        return None

    found_mmstate = bool(state_id and state_path and os.path.exists(str(state_path)))
    logger.info(
        "[%s] proxy_found_mmstate=%s state_id=%s item_index=%d state_path=%s",
        req_id,
        str(found_mmstate).lower(),
        state_id,
        item_index,
        state_path,
    )
    if not found_mmstate:
        logger.warning(
            "[%s] proxy_found_mmstate=false state_id=%s item_index=%d "
            "state_transfer_enabled=true reason=state_file_missing "
            "state_path=%s",
            req_id,
            state_id,
            item_index,
            state_path,
        )
        _handle_mmstate_failure(
            req_id=req_id,
            child_req_id=child_req_id,
            item_index=item_index,
            storage_path=storage_path,
            reason="state_file_missing",
            candidate_paths=candidate_paths,
            map_path=map_path,
            state_path=str(state_path),
        )
        return None

    if _strict_transfer_enabled():
        cache_path = _strict_example_connector_cache_path(
            storage_path, state_map.get("identifier")
        )
        if cache_path is None or not os.path.isfile(cache_path):
            logger.error(
                "[%s] proxy_example_ec_cache_missing child_request_id=%s "
                "identifier=%s cache_path=%s",
                req_id,
                child_req_id,
                state_map.get("identifier"),
                cache_path,
            )
            _handle_mmstate_failure(
                req_id=req_id,
                child_req_id=child_req_id,
                item_index=item_index,
                storage_path=storage_path,
                reason="ec_cache_missing",
                candidate_paths=candidate_paths,
                map_path=map_path,
                state_path=str(state_path),
            )
            return None

    return {
        "item_index": item_index,
        "child_request_id": child_req_id,
        "matched_child_request_id": matched_child_req_id,
        "state_id": str(state_id),
        "state_path": str(state_path),
    }


def rewrite_video_urls_to_mmstate(
    request_data: dict,
    rewrites: list[dict],
    req_id: str,
) -> bool:
    start_ts = time.perf_counter()
    expected_video_count = _count_video_url_items(request_data)
    strict = _strict_transfer_enabled()
    rewrite_by_item_index = {
        rewrite["item_index"]: rewrite for rewrite in rewrites if rewrite
    }
    valid_indices = set(rewrite_by_item_index)
    expected_indices = set(range(expected_video_count))
    if not rewrite_by_item_index or valid_indices != expected_indices:
        result = "failure" if strict else "fallback"
        logger.info(
            "[%s] proxy_mmstate_rewrite_validation expected_videos=%d "
            "valid_states=%d rewritten_videos=0 strict=%s result=%s",
            req_id,
            expected_video_count,
            len(rewrite_by_item_index),
            str(strict).lower(),
            result,
        )
        logger.info(
            "[%s] proxy_pd_request_uses_mmstate=false state_id=null",
            req_id,
        )
        if strict and expected_video_count:
            _handle_mmstate_failure(
                req_id=req_id,
                child_req_id=None,
                item_index=None,
                storage_path=prefill_ready_mmstate_storage_path(),
                reason="rewrite_count_mismatch",
            )
        return False

    trace_epd(
        req_id,
        "proxy_rewrite_video_url_to_video_state_start",
        parent_request_id=req_id,
        old_modality="video_url",
        new_modality="video_state",
        state_path=None,
        identifier=None,
        elapsed_ms=None,
    )
    current_video_index = 0
    rewritten_state_ids: list[str] = []
    rewritten_state_paths: list[str] = []
    for msg in request_data.get("messages", []):
        content = msg.get("content")
        if not isinstance(content, list):
            continue

        for idx, item in enumerate(content):
            if not isinstance(item, dict) or item.get("type") != "video_url":
                continue
            rewrite = rewrite_by_item_index.get(current_video_index)
            current_video_index += 1
            if rewrite is None:
                continue
            state_id = rewrite["state_id"]
            content[idx] = {
                "type": "video_state",
                "video_state": {
                    "state_id": state_id,
                },
            }
            rewritten_state_ids.append(state_id)
            rewritten_state_paths.append(str(rewrite.get("state_path")))

    logger.info(
        "[%s] proxy_pd_request_uses_mmstate=%s state_id=%s",
        req_id,
        str(bool(rewritten_state_ids)).lower(),
        ",".join(rewritten_state_ids) if rewritten_state_ids else "null",
    )
    remaining_video_urls = _count_video_url_items(request_data)
    rewritten_video_count = _count_video_state_items(request_data)
    result = (
        "success"
        if (
            expected_video_count == len(rewrite_by_item_index)
            and expected_video_count == rewritten_video_count
            and remaining_video_urls == 0
        )
        else "failure"
    )
    logger.info(
        "[%s] proxy_mmstate_rewrite_validation expected_videos=%d "
        "valid_states=%d rewritten_videos=%d remaining_video_url=%d "
        "strict=%s result=%s",
        req_id,
        expected_video_count,
        len(rewrite_by_item_index),
        rewritten_video_count,
        remaining_video_urls,
        str(strict).lower(),
        result,
    )
    if strict and result != "success":
        _handle_mmstate_failure(
            req_id=req_id,
            child_req_id=None,
            item_index=None,
            storage_path=prefill_ready_mmstate_storage_path(),
            reason="rewrite_validation_failed",
        )
    trace_epd(
        req_id,
        "proxy_rewrite_video_url_to_video_state_end",
        parent_request_id=req_id,
        old_modality="video_url",
        new_modality="video_state",
        state_path=rewritten_state_paths,
        identifier=rewritten_state_ids,
        elapsed_ms=(time.perf_counter() - start_ts) * 1000,
    )
    return bool(rewritten_state_ids)


async def post_encoder_request(
    req_id: str,
    child_req_id: str,
    item_index: int,
    item: dict,
    target_url: str,
    encoder_req: dict,
    mm_fields: dict,
) -> aiohttp.ClientResponse:
    mm_type = item.get("type")
    trace_epd(
        req_id,
        "encoder_submit_time",
        child_request_id=child_req_id,
        item_index=item_index,
        item_mm_type=mm_type,
        item_modality=mm_modality(mm_type),
        target_url=target_url,
        **mm_fields,
    )
    resp = await encode_session.post(
        f"{target_url}/v1/chat/completions",
        json=encoder_req,
        headers={"x-request-id": child_req_id},
    )
    trace_epd(
        req_id,
        "encoder_response_time",
        child_request_id=child_req_id,
        item_index=item_index,
        item_mm_type=mm_type,
        item_modality=mm_modality(mm_type),
        target_url=target_url,
        status=resp.status,
        **mm_fields,
    )
    return resp


async def fanout_encoder_primer(
    orig_request: dict,
    e_urls: list[str],
    req_id: str,
) -> list[dict]:
    """
    1. Build one request *per MM item* with all text removed.
    2. Send them concurrently to the encode cluster.
    3. Raise if any of them fails.
    """
    logger.info("[%s] Processing multimodal items...", req_id)

    mm_items = extract_mm_items(orig_request)
    if not mm_items:
        logger.info("[%s] No multimodal items, skipping encoder", req_id)
        return []  # nothing to do

    mm_fields = mm_trace_fields(mm_items)
    logger.info("[%s] got %d multimodal items...", req_id, len(mm_items))

    tasks = []
    child_requests = []
    video_item_index = 0

    # Round-robin over encode servers to distribute load a bit
    url_cycle = (e_urls[i % len(e_urls)] for i in range(len(mm_items)))

    for idx, (item, target_url) in enumerate(zip(mm_items, url_cycle)):
        # Derive a *child* request id:  <parent>:<index>:<random-short>
        child_req_id = f"{req_id}:{idx}:{uuid.uuid4().hex[:6]}"

        encoder_req = {
            # You *may* need to keep additional fields
            "model": orig_request.get("model"),
            "messages": [
                {"role": "user", "content": [item]},
            ],
            # Only need 1 token so the server actually runs the encoder path
            "max_tokens": 1,
            "stream": False,
        }
        if item.get("type") == "video_url":
            child_requests.append(
                {
                    "child_request_id": child_req_id,
                    "item_index": video_item_index,
                }
            )
            video_item_index += 1
        tasks.append(
            post_encoder_request(
                req_id,
                child_req_id,
                idx,
                item,
                target_url,
                encoder_req,
                mm_fields,
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Fail fast if any sub-request failed
    for idx, r in enumerate(results):
        if isinstance(r, Exception):
            logger.error(
                "[%s] Encoder request #%d raised exception: %s",
                req_id,
                idx,
                r,
                exc_info=r,
            )
            raise HTTPException(
                status_code=502, detail=f"Encoder request failed: {str(r)}"
            )
        if r.status != 200:
            try:
                detail = await r.text()
            except Exception:
                detail = "<unable to read body>"
            logger.error(
                "[%s] Encoder request #%d returned status %s: %s",
                req_id,
                idx,
                r.status,
                detail,
            )
            raise HTTPException(
                status_code=r.status,
                detail=f"Encoder request failed: {detail}",
            )
        await r.read()

    logger.info(
        "[%s] All %d encoder requests completed successfully", req_id, len(mm_items)
    )

    if not prefill_ready_mmstate_enabled():
        return []

    rewrites = []
    for child_request in child_requests:
        rewrite = _load_mmstate_rewrite(
            req_id,
            child_request["child_request_id"],
            child_request["item_index"],
        )
        if rewrite is not None:
            rewrites.append(rewrite)
    strict = _strict_transfer_enabled()
    if len(rewrites) != len(child_requests):
        result = "failure" if strict else "fallback"
        logger.info(
            "[%s] proxy_mmstate_rewrite_validation expected_videos=%d "
            "valid_states=%d rewritten_videos=0 strict=%s result=%s",
            req_id,
            len(child_requests),
            len(rewrites),
            str(strict).lower(),
            result,
        )
        if strict:
            _handle_mmstate_failure(
                req_id=req_id,
                child_req_id=None,
                item_index=None,
                storage_path=prefill_ready_mmstate_storage_path(),
                reason="valid_rewrite_count_mismatch",
            )
        return []
    return rewrites


async def maybe_prefill(
    req_data: dict,
    p_url: str,
    req_id: str,
) -> dict:
    """
    - Do prefill-only task if p_url exist;
    - Return modified request data with kv transfer params (for nixl connector)
    - Else, skip and return the original request data for decode
    """
    if p_url:
        logger.info("[%s] Processing through prefill: %s", req_id, p_url)

        prefill_response = await process_prefill_stage(req_data, p_url, req_id)
        # for nixl connector to facilitate kv transfer...
        prefill_response_json = await prefill_response.json()
        kv_transfer_params = prefill_response_json.get("kv_transfer_params", {})
        if kv_transfer_params:
            req_data["kv_transfer_params"] = kv_transfer_params

        return req_data
    else:
        return req_data


async def process_prefill_stage(
    req_data: dict,
    p_url: str,
    req_id: str,
) -> dict:
    """Process request through Prefill stage and return kv_transfer_params"""
    logger.info("[%s] Sending prefill request to: %s", req_id, p_url)

    prefill_request = req_data.copy()
    prefill_request["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    prefill_request["stream"] = False
    prefill_request["max_tokens"] = 1
    if "max_completion_tokens" in prefill_request:
        prefill_request["max_completion_tokens"] = 1
    if "stream_options" in prefill_request:
        del prefill_request["stream_options"]

    headers = {"x-request-id": req_id}
    try:
        prefill_response = await prefill_session.post(
            f"{p_url}/v1/chat/completions", json=prefill_request, headers=headers
        )
        prefill_response.raise_for_status()

        if prefill_response.status != 200:
            error_text = await prefill_response.text()
            logger.error(
                "[%s] Prefill request failed with status %d: %s",
                req_id,
                prefill_response.status,
                error_text,
            )
            raise HTTPException(
                status_code=prefill_response.status,
                detail={"error": "Prefill request failed", "message": error_text},
            )
        logger.info("[%s] Prefill request completed successfully", req_id)

        return prefill_response

    except Exception as e:
        logger.error("Prefill processing failed: %s", str(e))
        raise HTTPException(
            status_code=500,
            detail={"error": "Prefill processing error", "message": str(e)},
        ) from e


###############################################################################
# Middleware for request/response logging
###############################################################################


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Middleware to log all incoming requests and responses"""
    req_id = (
        request.headers["x-request-id"]
        if "x-request-id" in request.headers
        else str(uuid.uuid4())
    )

    # Log incoming request
    logger.info(
        ">>> [%s] %s %s from %s",
        req_id,
        request.method,
        request.url.path,
        request.client.host if request.client else "unknown",
    )

    try:
        # Process request
        response = await call_next(request)

        # Log response
        logger.info(
            "<<< [%s] %s %s completed with status %d",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
        )

        return response
    except Exception as e:
        # Log errors
        logger.exception(
            "!!! [%s] %s %s failed with error: %s",
            req_id,
            request.method,
            request.url.path,
            str(e),
        )
        raise


###############################################################################
# FastAPI lifecycle
###############################################################################


@app.on_event("startup")
async def on_startup() -> None:
    global encode_session, prefill_session, decode_session, outbound_connector
    timeout = aiohttp.ClientTimeout(total=100_000)
    connector_kwargs = {"limit": 0, "force_close": False}
    keepalive_timeout_s = proxy_keepalive_timeout_s()
    if keepalive_timeout_s is not None:
        connector_kwargs["keepalive_timeout"] = keepalive_timeout_s
    outbound_connector = aiohttp.TCPConnector(**connector_kwargs)
    encode_session = aiohttp.ClientSession(
        timeout=timeout, connector=outbound_connector, connector_owner=False)
    if app.state.p_urls:
        # only setup if prefill instance(s) exist
        prefill_session = aiohttp.ClientSession(
            timeout=timeout, connector=outbound_connector, connector_owner=False)
    decode_session = aiohttp.ClientSession(
        timeout=timeout, connector=outbound_connector, connector_owner=False)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    global encode_session, prefill_session, decode_session, outbound_connector
    try:
        for session in (encode_session, prefill_session, decode_session):
            if session:
                await session.close()
    finally:
        if outbound_connector:
            await outbound_connector.close()
        encode_session = prefill_session = decode_session = None
        outbound_connector = None


###############################################################################
# Core forwarding
###############################################################################


async def forward_non_stream(
    req_data: dict, req_id: str, e_urls: list[str], p_url: str, d_url: str
) -> dict:
    try:
        mm_fields = mm_trace_fields(extract_mm_items(req_data))
        # Step 1: Process through Encoder instance (if has MM input)
        mmstate_rewrites = await fanout_encoder_primer(req_data, e_urls, req_id)
        rewrite_video_urls_to_mmstate(req_data, mmstate_rewrites, req_id)

        # Step 2: Process through Prefill instance
        req_data = await maybe_prefill(req_data, p_url, req_id)

        # Step 3: Process through Decode instance
        logger.info("[%s] Forwarding to decode: %s", req_id, d_url)
        headers = {"x-request-id": req_id}
        trace_epd(
            req_id,
            "pd_submit_time",
            target_url=d_url,
            stream=False,
            **mm_fields,
        )

        # Non-streaming response
        async with decode_session.post(
            f"{d_url}/v1/chat/completions", json=req_data, headers=headers
        ) as resp:
            resp.raise_for_status()
            result = await resp.json()
            trace_epd(
                req_id,
                "finish_time",
                status=resp.status,
                stream=False,
                **mm_fields,
            )
            return result

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[%s] Error in forward_non_stream: %s", req_id, str(e))
        raise HTTPException(status_code=500, detail=f"Proxy error: {str(e)}") from e


async def forward_stream(
    req_data: dict, req_id: str, e_urls: list[str], p_url: str, d_url: str
) -> AsyncIterator[str]:
    try:
        mm_fields = mm_trace_fields(extract_mm_items(req_data))
        # Step 1: Process through Encoder instance (if has MM input)
        mmstate_rewrites = await fanout_encoder_primer(req_data, e_urls, req_id)
        rewrite_video_urls_to_mmstate(req_data, mmstate_rewrites, req_id)

        # Step 2: Process through Prefill instance
        req_data = await maybe_prefill(req_data, p_url, req_id)

        # Step 3: Process through Decode instance
        logger.info("[%s] Starting streaming from decode: %s", req_id, d_url)
        headers = {"x-request-id": req_id}
        trace_epd(
            req_id,
            "pd_submit_time",
            target_url=d_url,
            stream=True,
            **mm_fields,
        )

        # Streaming response
        async with decode_session.post(
            f"{d_url}/v1/chat/completions",
            json=req_data,
            headers=headers,
        ) as resp:
            resp.raise_for_status()
            first_sse_chunk_seen = False
            first_content_seen = False
            async for chunk in resp.content.iter_chunked(1024):
                if chunk:
                    chunk_text = chunk.decode("utf-8", errors="ignore")
                    if not first_sse_chunk_seen:
                        first_sse_chunk_seen = True
                        trace_epd(
                            req_id,
                            "first_sse_chunk_time",
                            bytes=len(chunk),
                            status=resp.status,
                            **mm_fields,
                        )
                    if not first_content_seen:
                        for raw_line in chunk_text.splitlines():
                            line = raw_line.strip()
                            if not line.startswith("data:"):
                                continue
                            data = line[len("data:") :].strip()
                            if data == "[DONE]":
                                continue
                            try:
                                obj = json.loads(data)
                            except json.JSONDecodeError:
                                continue
                            choices = obj.get("choices", [])
                            if not choices:
                                continue
                            content = choices[0].get("delta", {}).get("content")
                            if content:
                                first_content_seen = True
                                trace_epd(
                                    req_id,
                                    "first_content_time",
                                    status=resp.status,
                                    **mm_fields,
                                )
                                trace_epd(
                                    req_id,
                                    "pd_first_token",
                                    parent_request_id=req_id,
                                    status=resp.status,
                                    **mm_fields,
                                )
                                break
                    yield chunk_text

        logger.info("[%s] Streaming completed", req_id)
        trace_epd(req_id, "finish_time", stream=True, **mm_fields)

    except HTTPException:
        logger.exception("[%s] HTTPException in forward_stream", req_id)
        raise
    except Exception as e:
        logger.exception("[%s] Error in forward_stream: %s", req_id, str(e))
        raise HTTPException(
            status_code=500, detail=f"Proxy streaming error: {str(e)}"
        ) from e


###############################################################################
# Public routes
###############################################################################


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        req_data = await request.json()
        req_id = (
            request.headers["x-request-id"]
            if "x-request-id" in request.headers
            else str(uuid.uuid4())
        )
        mm_items = extract_mm_items(req_data)
        trace_epd(
            req_id,
            "proxy_receive_time",
            method=request.method,
            path=request.url.path,
            stream=bool(req_data.get("stream", False)),
            **mm_trace_fields(mm_items),
        )

        e_urls = app.state.e_urls  # we want the full list for fan-out
        p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
        d_url = random.choice(app.state.d_urls)

        is_streaming = req_data.get("stream", False)

        if is_streaming:
            return StreamingResponse(
                forward_stream(req_data, req_id, e_urls, p_url, d_url),
                media_type="text/event-stream",
            )
        result = await forward_non_stream(req_data, req_id, e_urls, p_url, d_url)
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in chat_completions endpoint: %s", str(e))
        raise HTTPException(
            status_code=500, detail=f"Request processing error: {str(e)}"
        ) from e


@app.get("/v1/models")
async def list_models():
    async with decode_session.get(f"{app.state.d_urls[0]}/v1/models") as resp:
        resp.raise_for_status()
        return await resp.json()


@app.get("/health")
async def health_check():
    async def healthy(urls):
        if not urls:
            return "empty"
        for u in urls:
            try:
                async with encode_session.get(f"{u}/health") as resp:
                    resp.raise_for_status()
            except Exception:
                return "unhealthy"
        return "healthy"

    e_status, p_status, d_status = await asyncio.gather(
        healthy(app.state.e_urls), healthy(app.state.p_urls), healthy(app.state.d_urls)
    )

    overall_healthy = all(
        status != "unhealthy" for status in (e_status, p_status, d_status)
    )

    status_code = 200 if overall_healthy else 503

    return JSONResponse(
        {
            "proxy": "healthy",
            "encode_cluster": e_status,
            "prefill_cluster": p_status,
            "decode_cluster": d_status,
        },
        status_code=status_code,
    )


###############################################################################
# Simple profiler fan-out (unchanged except for sessions)
###############################################################################


async def _post_if_available(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict,
    headers: dict,
) -> dict | None:
    """
    POST `payload` to `url`.

    Returns
    -------
    • The decoded JSON body on success (2xx)
    • None if the endpoint does not exist (404)
    • Raises for anything else.
    """
    try:
        resp = await session.post(url, json=payload, headers=headers)
        if resp.status == 404:  # profiling disabled on that server
            logger.warning("Profiling endpoint missing on %s", url)
            return None
        resp.raise_for_status()
        return await resp.json(content_type=None)
    except aiohttp.ClientResponseError as exc:
        # Pass 404 through the branch above, re-raise everything else
        if exc.status == 404:
            logger.warning("Profiling endpoint missing on %s", url)
            return None
        raise
    except Exception:
        # Network errors etc.: propagate
        raise


async def _profile_cmd(cmd: str, payload: dict, e_url: str, p_url: str, d_url: str):
    """
    Fire & forget to both clusters, tolerate 404.
    """
    headers = {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}"}

    encode_task = _post_if_available(
        encode_session, f"{e_url}/{cmd}_profile", payload, headers
    )
    prefill_task = (
        _post_if_available(prefill_session, f"{p_url}/{cmd}_profile", payload, headers)
        if p_url is not None
        else asyncio.sleep(0)
    )
    decode_task = _post_if_available(
        decode_session, f"{d_url}/{cmd}_profile", payload, headers
    )

    encode_res, prefill_res, decode_res = await asyncio.gather(
        encode_task, prefill_task, decode_task
    )

    # If *all* clusters said “I don’t have that route”, surface an error
    if encode_res is prefill_res is decode_res is None:
        raise HTTPException(
            status_code=503,
            detail="Profiling endpoints are disabled on all clusters",
        )

    return {
        "encode": encode_res,  # may be None
        "prefill": prefill_res,  # may be None
        "decode": decode_res,  # may be None
    }


@app.post("/start_profile")
async def start_profile(request: Request):
    body = await request.json()
    # TODO: handle multi urls properly
    e_url = random.choice(app.state.e_urls)
    p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
    d_url = random.choice(app.state.d_urls)
    return await _profile_cmd("start", body, e_url, p_url, d_url)


@app.post("/stop_profile")
async def stop_profile(request: Request):
    body = await request.json()
    # TODO: handle multi urls properly
    e_url = random.choice(app.state.e_urls)
    p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
    d_url = random.choice(app.state.d_urls)
    return await _profile_cmd("stop", body, e_url, p_url, d_url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--encode-servers-urls",
        required=True,
        help='Comma-separated encode URLs ("http://e1:8001,http://e2:8001")',
    )
    parser.add_argument(
        "--prefill-servers-urls",
        required=True,
        help=(
            'Comma-separated prefill URLs ("http://p1:8003,http://p2:8004") ',
            'to enable E->P->D, set "disable" or "none" to enable E->PD',
        ),
    )
    parser.add_argument(
        "--decode-servers-urls",
        required=True,
        help='Comma-separated decode URLs ("http://d1:8005,http://d2:8006")',
    )

    args = parser.parse_args()
    app.state.e_urls = [
        u.strip() for u in args.encode_servers_urls.split(",") if u.strip()
    ]
    app.state.d_urls = [
        u.strip() for u in args.decode_servers_urls.split(",") if u.strip()
    ]
    # handle prefill instances
    if args.prefill_servers_urls.lower() in ("disable", "none", ""):
        app.state.p_urls = []
        logger.info(
            "Disaggregated prefill phase explicitly disabled by user. Running E + PD..."
        )
    else:
        app.state.p_urls = [
            u.strip() for u in args.prefill_servers_urls.split(",") if u.strip()
        ]
        logger.info("Disaggregated prefill phase is enabled. Running E + P + D...")

    logger.info("Proxy listening on %s:%s", args.host, args.port)
    logger.info("Encode servers: %s", app.state.e_urls)
    logger.info("Prefill instances %s", app.state.p_urls)
    logger.info("Decode servers: %s", app.state.d_urls)

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info" if PROXY_TRACE_ENABLED else "warning",
        loop="uvloop",
        access_log=PROXY_TRACE_ENABLED,
    )

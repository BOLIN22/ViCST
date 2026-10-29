#!/usr/bin/env python3
"""Reconstruct and plot vLLM EPD execution timelines from trace logs.

Example:
    python plot_epd_timeline.py \
      --encoder-log encoder_offset7.1s.log \
      --pd-log pd_offset7.1s.log \
      --proxy-log proxy_offset7.1s.log \
      --out-prefix outputs/timeline_offset7p1
"""

import argparse
import ast
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union


EVENT_NAMES = {
    "proxy_receive",
    "encoder_response",
    "pd_submit",
    "first_content",
    "finish",
    "media_load_start",
    "media_load_end",
    "video_decode_start",
    "video_decode_end",
    "mm_processor_start",
    "mm_processor_end",
    "input_processor_start",
    "input_processor_end",
    "mm_encoder_batch_start",
    "mm_encoder_batch_end",
    "ec_connector_save_start",
    "ec_connector_save_end",
    "pd_mmstate_load_start",
    "pd_mmstate_load_end",
    "pd_state_based_prompt_build_start",
    "pd_state_based_prompt_build_end",
    "pd_state_based_mm_inputs_built",
    "ec_connector_load_start",
    "ec_connector_load_end",
    "external_encoder_cache_hit",
}

EVENT_ALIASES = {
    "proxy_receive_time": "proxy_receive",
    "proxy_received": "proxy_receive",
    "receive": "proxy_receive",
    "received": "proxy_receive",
    "request_received": "proxy_receive",
    "encoder_resp": "encoder_response",
    "encoder_response_time": "encoder_response",
    "encoder_done": "encoder_response",
    "pd_submit_time": "pd_submit",
    "submit_pd": "pd_submit",
    "submit_to_pd": "pd_submit",
    "first_content_time": "first_content",
    "first_token": "first_content",
    "first_token_time": "first_content",
    "first_token_received": "first_content",
    "finish_time": "finish",
    "finished": "finish",
    "request_finish": "finish",
    "proxy_finish": "finish",
    "ec_save_start": "ec_connector_save_start",
    "ec_save_end": "ec_connector_save_end",
    "ec_load_start": "ec_connector_load_start",
    "ec_load_end": "ec_connector_load_end",
    "pd_state_load_start": "pd_mmstate_load_start",
    "pd_state_load_end": "pd_mmstate_load_end",
    "state_based_prompt_build_start": "pd_state_based_prompt_build_start",
    "state_based_prompt_build_end": "pd_state_based_prompt_build_end",
    "state_based_mm_inputs_built": "pd_state_based_mm_inputs_built",
}

REQUEST_ID_KEYS = (
    "request_id",
    "requestid",
    "req_id",
    "reqid",
    "rid",
    "request",
    "x_request_id",
    "x-request-id",
)
REQUEST_IDS_KEYS = ("request_ids", "selected_request_ids")
INVALID_REQUEST_IDS = {
    "video_grid_thw",
    "image_grid_thw",
    "second_per_grid_ts",
    "mm_hash",
    "identifier",
    "state_path",
    "state_id",
    "modality",
}

EVENT_KEYS = ("event", "trace_event", "name", "stage", "phase")
TIMESTAMP_KEYS = (
    "timestamp",
    "ts",
    "time",
    "event_time",
    "created",
    "created_at",
    "t",
)

STAGE_PAIRS = (
    ("proxy", "proxy_encoder_roundtrip", "proxy_receive", "encoder_response"),
    ("proxy", "proxy_to_first_content", "pd_submit", "first_content"),
    ("proxy", "proxy_stream_finish", "first_content", "finish"),
    ("encoder", "media_load", "media_load_start", "media_load_end"),
    ("encoder", "video_decode", "video_decode_start", "video_decode_end"),
    ("encoder", "mm_processor", "mm_processor_start", "mm_processor_end"),
    ("encoder", "input_processor", "input_processor_start", "input_processor_end"),
    ("encoder", "mm_encoder_batch", "mm_encoder_batch_start", "mm_encoder_batch_end"),
    ("encoder", "ec_save", "ec_connector_save_start", "ec_connector_save_end"),
    ("pd", "mmstate_load", "pd_mmstate_load_start", "pd_mmstate_load_end"),
    (
        "pd",
        "state_based_prompt_build",
        "pd_state_based_prompt_build_start",
        "pd_state_based_prompt_build_end",
    ),
    ("pd", "ec_load", "ec_connector_load_start", "ec_connector_load_end"),
    ("pd", "pd_first_token", "pd_submit", "first_content"),
    ("pd", "pd_decode_finish", "first_content", "finish"),
)

POINT_EVENTS = {
    "pd_state_based_mm_inputs_built": ("pd", "pd_mm_inputs_built"),
    "external_encoder_cache_hit": ("pd", "external_encoder_cache_hit"),
}

ANNOTATIONS = {
    "video_decode": "E decode",
    "mm_processor": "E processor",
    "mm_encoder_batch": "E encoder",
    "ec_save": "EC save",
    "pd_first_token": "PD first-token",
}


def _normalize_token(value: Any) -> str:
    text = str(value).strip().strip("\"'")
    text = re.sub(r"(?<!^)([A-Z][a-z]+)", r"_\1", text)
    text = re.sub(r"[^0-9A-Za-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_").lower()
    return EVENT_ALIASES.get(text, text)


def _coerce_scalar(value: Any) -> Any:
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1]
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        if re.fullmatch(r"[-+]?\d+", text):
            return int(text)
        if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text):
            return float(text)
    except ValueError:
        pass
    return text


def _safe_json_default(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True)
    except TypeError:
        return str(value)


PathLike = Union[str, Path]


def _extract_braced_payload(line: str) -> Dict[str, Any]:
    start = line.find("{")
    end = line.rfind("}")
    if start < 0 or end <= start:
        return {}

    payload = line[start : end + 1]
    for parser in (json.loads, ast.literal_eval):
        try:
            obj = parser(payload)
        except Exception:
            continue
        if isinstance(obj, dict):
            return {str(k): v for k, v in obj.items()}
    return {}


def _extract_kv_pairs(line: str) -> Dict[str, Any]:
    fields = {}  # type: Dict[str, Any]
    pattern = re.compile(
        r"(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)\s*[:=]\s*"
        r"(?P<value>\"[^\"]*\"|'[^']*'|\[[^\]]*\]|\{[^}]*\}|[^,\s;]+)"
    )
    for match in pattern.finditer(line):
        key = match.group("key").strip()
        value = match.group("value").strip()
        fields[key] = _coerce_scalar(value)
    return fields


def _parse_datetime_text(text: str, default_year: Optional[int] = None) -> Optional[float]:
    text = str(text).strip().strip("\"'")
    if not text:
        return None

    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text):
        value = float(text)
        if value > 1_000_000_000_000:
            value /= 1000.0
        return value

    normalized = text.replace("Z", "+00:00")
    if hasattr(datetime, "fromisoformat"):
        try:
            return datetime.fromisoformat(normalized).timestamp()
        except ValueError:
            pass

    timezone_normalized = normalized
    timezone_match = re.search(r"([+-]\d{2}):(\d{2})$", timezone_normalized)
    if timezone_match:
        timezone_normalized = (
            timezone_normalized[: timezone_match.start()]
            + timezone_match.group(1)
            + timezone_match.group(2)
        )

    formats = (
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S.%f%z",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%m-%d %H:%M:%S.%f",
        "%m-%d %H:%M:%S",
    )
    for fmt in formats:
        try:
            parsed = datetime.strptime(timezone_normalized, fmt)
            if "%Y" not in fmt:
                parsed = parsed.replace(year=default_year or date.today().year)
            return parsed.timestamp()
        except ValueError:
            continue
    return None


def _extract_log_timestamp(line: str, default_year: Optional[int] = None) -> Tuple[Optional[float], str]:
    patterns = (
        r"(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)",
        r"(?P<ts>\d{4}/\d{2}/\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)",
        r"\b(?P<ts>\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, line)
        if match:
            raw = match.group("ts")
            return _parse_datetime_text(raw, default_year), raw
    return None, ""


def _find_event(line: str, fields: Dict[str, Any]) -> Optional[str]:
    for key in EVENT_KEYS:
        for candidate_key in (key, key.replace("_", "-")):
            if candidate_key in fields:
                event = _normalize_token(fields[candidate_key])
                if event in EVENT_NAMES:
                    return event

    normalized_line = _normalize_token(line)
    for event in sorted(EVENT_NAMES, key=len, reverse=True):
        if re.search(rf"(?:^|_){re.escape(event)}(?:_|$)", normalized_line):
            return event
    for alias in sorted(EVENT_ALIASES, key=len, reverse=True):
        normalized_alias = _normalize_token(alias)
        if re.search(rf"(?:^|_){re.escape(normalized_alias)}(?:_|$)", normalized_line):
            return EVENT_ALIASES[alias]
    return None


def _find_request_ids(line: str, fields: Dict[str, Any]) -> List[str]:
    lowered_fields = {str(k).lower().replace("-", "_"): v for k, v in fields.items()}
    for key in REQUEST_ID_KEYS:
        normalized_key = key.lower().replace("-", "_")
        if normalized_key in lowered_fields and lowered_fields[normalized_key] not in (None, ""):
            return [str(lowered_fields[normalized_key]).strip().strip("\"'")]

    for key in REQUEST_IDS_KEYS:
        normalized_key = key.lower().replace("-", "_")
        if normalized_key not in lowered_fields:
            continue
        value = lowered_fields[normalized_key]
        if isinstance(value, (list, tuple)):
            return [str(item).strip().strip("\"'") for item in value if item not in (None, "")]
        if value not in (None, ""):
            return [str(value).strip().strip("\"'")]

    patterns = (
        r"\b(?:x[-_]request[-_]id|request[-_]?id|req[-_]?id|reqid|rid)\b\s*[:=]\s*['\"]?(?P<rid>[A-Za-z0-9_.:/@-]+)",
        r"\b(?:request|req)\s+['\"]?(?P<rid>[A-Za-z0-9_.:/@-]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, line, flags=re.IGNORECASE)
        if match:
            return [match.group("rid").strip().strip("\"'")]
    return []


def _canonical_request_id(request_id: str) -> Optional[str]:
    """Normalize request ids that differ only by OpenAI chat completion prefix."""
    request_id = str(request_id).strip().strip("\"'")
    if not request_id or request_id in INVALID_REQUEST_IDS:
        return None

    request_id = re.sub(r"^chatcmpl-", "", request_id)
    while True:
        previous = request_id
        request_id = re.sub(r"-[0-9a-f]{8}$", "", request_id)
        request_id = re.sub(r":\d+:[0-9a-f]{6}$", "", request_id)
        if request_id == previous:
            break

    if not request_id or request_id in INVALID_REQUEST_IDS:
        return None
    return request_id


def _find_timestamp(
    fields: Dict[str, Any],
    log_ts: Optional[float],
    default_year: Optional[int],
) -> Tuple[Optional[float], str]:
    lowered_fields = {str(k).lower().replace("-", "_"): v for k, v in fields.items()}
    for key in TIMESTAMP_KEYS:
        normalized_key = key.lower().replace("-", "_")
        if normalized_key in lowered_fields:
            raw = lowered_fields[normalized_key]
            parsed = _parse_datetime_text(str(raw), default_year)
            if parsed is not None:
                return parsed, str(raw)
    return log_ts, ""


def _infer_modality(request_id: str, fields: Optional[Dict[str, Any]] = None, raw: str = "") -> str:
    fields = fields or {}
    for key, value in fields.items():
        if str(key).lower() in {"modality", "media_type", "input_type"}:
            normalized = str(value).lower()
            if "video" in normalized:
                return "video"
            if "image" in normalized:
                return "image"
    text = f"{request_id} {raw}".lower()
    if "video" in text:
        return "video"
    if "image" in text:
        return "image"
    return "unknown"


def extract_json_or_kv(line: str) -> Dict[str, Any]:
    """Extract JSON/Python-dict fields and key=value pairs from one log line."""
    fields = {}  # type: Dict[str, Any]
    fields.update(_extract_braced_payload(line))
    for key, value in _extract_kv_pairs(line).items():
        fields.setdefault(key, value)
    return fields


def parse_log_file(path: PathLike, worker: str) -> List[Dict[str, Any]]:
    """Parse one log file into normalized timestamped trace events."""
    log_path = Path(path)
    events = []  # type: List[Dict[str, Any]]
    default_year = date.today().year
    try:
        default_year = datetime.fromtimestamp(log_path.stat().st_mtime).year
    except OSError:
        pass

    with log_path.open("r", encoding="utf-8-sig", errors="replace") as file_obj:
        for line_no, line in enumerate(file_obj, start=1):
            raw = line.rstrip("\n")
            fields = extract_json_or_kv(raw)
            log_ts, log_ts_raw = _extract_log_timestamp(raw, default_year)
            event = _find_event(raw, fields)
            if event is None:
                continue

            raw_request_ids = _find_request_ids(raw, fields)
            if not raw_request_ids:
                continue

            ts, ts_raw = _find_timestamp(fields, log_ts, default_year)
            if ts is None:
                continue

            for raw_request_id in raw_request_ids:
                request_id = _canonical_request_id(raw_request_id)
                if request_id is None:
                    continue

                modality = _infer_modality(raw_request_id, fields, raw)
                events.append(
                    {
                        "request_id": request_id,
                        "raw_request_id": raw_request_id,
                        "modality": modality,
                        "worker": worker,
                        "event": event,
                        "timestamp": float(ts),
                        "timestamp_raw": ts_raw or log_ts_raw,
                        "timestamp_is_coarse": not bool(ts_raw),
                        "line_no": line_no,
                        "source_file": str(log_path),
                        "fields": fields,
                        "raw": raw,
                    }
                )
    return events


def collect_events(
    encoder_log: PathLike,
    pd_log: PathLike,
    proxy_log: PathLike,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse all logs, merge events, infer missing modality, and sort by time."""
    warnings = []  # type: List[str]
    events = []  # type: List[Dict[str, Any]]
    for worker, path in (
        ("encoder", encoder_log),
        ("pd", pd_log),
        ("proxy", proxy_log),
    ):
        parsed = parse_log_file(path, worker)
        if not parsed:
            warnings.append(f"No recognized trace events found in {worker} log: {path}")
        events.extend(parsed)

    request_modalities = {}  # type: Dict[str, str]
    for event in events:
        if event["modality"] != "unknown":
            request_modalities[event["request_id"]] = event["modality"]
    for event in events:
        if event["modality"] == "unknown":
            event["modality"] = request_modalities.get(event["request_id"], "unknown")

    events.sort(key=lambda item: (item["timestamp"], item["request_id"], item["worker"], item["event"]))
    return events, warnings


def filter_events(
    events: List[Dict[str, Any]],
    include_request_regex: Optional[str] = None,
    exclude_request_regex: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Filter events by canonical or raw request id."""
    include_re = re.compile(include_request_regex) if include_request_regex else None
    exclude_re = re.compile(exclude_request_regex) if exclude_request_regex else None
    filtered = []  # type: List[Dict[str, Any]]
    for event in events:
        request_text = "{} {}".format(event["request_id"], event.get("raw_request_id", ""))
        if include_re and not include_re.search(request_text):
            continue
        if exclude_re and exclude_re.search(request_text):
            continue
        filtered.append(event)
    return filtered


def list_requests(events: List[Dict[str, Any]]) -> None:
    """Print parsed request ids and compact coverage information."""
    grouped = _events_by_request(events)
    print("request_id\tmodalities\tworkers\tevent_count")
    for request_id in sorted(grouped):
        request_events = grouped[request_id]
        modalities = sorted({event.get("modality", "unknown") for event in request_events})
        workers = sorted({event.get("worker", "unknown") for event in request_events})
        print(
            "{}\t{}\t{}\t{}".format(
                request_id,
                ",".join(modalities),
                ",".join(workers),
                len(request_events),
            )
        )


def _events_by_request(events: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped = defaultdict(list)  # type: Dict[str, List[Dict[str, Any]]]
    for event in events:
        grouped[event["request_id"]].append(event)
    for request_events in grouped.values():
        request_events.sort(key=lambda item: item["timestamp"])
    return grouped


def _first_event(
    request_events: List[Dict[str, Any]],
    event_name: str,
    worker: Optional[str] = None,
    high_precision_only: bool = False,
) -> Optional[Dict[str, Any]]:
    for event in request_events:
        if event["event"] != event_name:
            continue
        if worker is not None and event["worker"] != worker:
            continue
        if high_precision_only and event.get("timestamp_is_coarse"):
            continue
        return event
    return None


def _next_event_after(
    request_events: List[Dict[str, Any]],
    event_name: str,
    timestamp: float,
    worker: Optional[str] = None,
    high_precision_only: bool = False,
) -> Optional[Dict[str, Any]]:
    for event in request_events:
        if event["event"] != event_name or event["timestamp"] < timestamp:
            continue
        if worker is not None and event["worker"] != worker:
            continue
        if high_precision_only and event.get("timestamp_is_coarse"):
            continue
        return event
    return None


def _add_interval(
    intervals: List[Dict[str, Any]],
    request_id: str,
    modality: str,
    worker: str,
    stage: str,
    start_event: Dict[str, Any],
    end_event: Dict[str, Any],
) -> bool:
    start = start_event["timestamp"]
    end = end_event["timestamp"]
    if end < start:
        return False
    intervals.append(
        {
            "request_id": request_id,
            "modality": modality,
            "worker": worker,
            "stage": stage,
            "start": start,
            "end": end,
            "duration_s": end - start,
            "start_event": start_event["event"],
            "end_event": end_event["event"],
            "kind": "interval",
        }
    )
    return True


def _add_gap(
    intervals: List[Dict[str, Any]],
    request_id: str,
    modality: str,
    worker: str,
    stage: str,
    start_event: Optional[Dict[str, Any]],
    end_event: Optional[Dict[str, Any]],
) -> None:
    if not start_event or not end_event:
        return
    start = start_event["timestamp"]
    end = end_event["timestamp"]
    if end <= start:
        return
    intervals.append(
        {
            "request_id": request_id,
            "modality": modality,
            "worker": worker,
            "stage": stage,
            "start": start,
            "end": end,
            "duration_s": end - start,
            "start_event": start_event["event"],
            "end_event": end_event["event"],
            "kind": "gap",
        }
    )


def build_intervals(
    events: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], float]:
    """Build plottable intervals and per-request summary rows."""
    if not events:
        return [], [], ["No events parsed from logs."], 0.0

    proxy_receives = [event["timestamp"] for event in events if event["event"] == "proxy_receive"]
    warnings = []  # type: List[str]
    if proxy_receives:
        t0 = min(proxy_receives)
    else:
        t0 = min(event["timestamp"] for event in events)
        warnings.append("No proxy_receive events found; using earliest parsed event as t=0.")

    grouped = _events_by_request(events)
    intervals = []  # type: List[Dict[str, Any]]
    summaries = []  # type: List[Dict[str, Any]]

    for request_id, request_events in grouped.items():
        modality = _infer_modality(request_id, request_events[0].get("fields"), request_events[0].get("raw", ""))
        if modality == "unknown":
            for event in request_events:
                if event["modality"] != "unknown":
                    modality = event["modality"]
                    break

        by_event = defaultdict(list)  # type: Dict[str, List[Dict[str, Any]]]
        for event in request_events:
            by_event[event["event"]].append(event)

        for worker, stage, start_name, end_name in STAGE_PAIRS:
            if worker == "encoder":
                source_worker = "encoder"
            elif worker == "proxy" or stage in {"pd_first_token", "pd_decode_finish"}:
                source_worker = "proxy"
            else:
                source_worker = "pd"

            high_precision_only = source_worker == "pd"
            start_events = [
                event
                for event in by_event.get(start_name, [])
                if event["worker"] == source_worker
                and not (high_precision_only and event.get("timestamp_is_coarse"))
            ]
            if not start_events:
                continue
            matched = 0
            for start_event in start_events:
                end_event = _next_event_after(
                    request_events,
                    end_name,
                    start_event["timestamp"],
                    worker=source_worker,
                    high_precision_only=high_precision_only,
                )
                if end_event and _add_interval(intervals, request_id, modality, worker, stage, start_event, end_event):
                    matched += 1
            if matched == 0:
                warnings.append(f"{request_id}: found {start_name} but no matching {end_name}; skipped {stage}.")

        _add_gap(
            intervals,
            request_id,
            modality,
            "encoder",
            "e_wait_media_to_processor",
            _first_event(request_events, "media_load_end", worker="encoder")
            or _first_event(request_events, "video_decode_end", worker="encoder"),
            _first_event(request_events, "mm_processor_start", worker="encoder"),
        )
        _add_gap(
            intervals,
            request_id,
            modality,
            "encoder",
            "e_wait_processor_to_input",
            _first_event(request_events, "mm_processor_end", worker="encoder"),
            _first_event(request_events, "input_processor_start", worker="encoder"),
        )
        _add_gap(
            intervals,
            request_id,
            modality,
            "encoder",
            "e_wait_before_encoder",
            _first_event(request_events, "input_processor_end", worker="encoder")
            or _first_event(request_events, "mm_processor_end", worker="encoder"),
            _first_event(request_events, "mm_encoder_batch_start", worker="encoder"),
        )
        _add_gap(
            intervals,
            request_id,
            modality,
            "pd",
            "pd_wait_after_mm_inputs",
            _first_event(request_events, "pd_state_based_mm_inputs_built", worker="pd", high_precision_only=True)
            or _first_event(request_events, "ec_connector_load_end", worker="pd", high_precision_only=True)
            or _first_event(request_events, "pd_state_based_prompt_build_end", worker="pd", high_precision_only=True),
            _first_event(request_events, "first_content", worker="proxy"),
        )

        for event_name, (worker, stage) in POINT_EVENTS.items():
            for event in by_event.get(event_name, []):
                if event["worker"] != worker:
                    continue
                if worker == "pd" and event.get("timestamp_is_coarse"):
                    continue
                intervals.append(
                    {
                        "request_id": request_id,
                        "modality": modality,
                        "worker": worker,
                        "stage": stage,
                        "start": event["timestamp"],
                        "end": event["timestamp"],
                        "duration_s": 0.0,
                        "start_event": event_name,
                        "end_event": event_name,
                        "kind": "point",
                    }
                )

        key_names = [
            "proxy_receive",
            "encoder_response",
            "pd_submit",
            "first_content",
            "finish",
            "media_load_start",
            "mm_processor_start",
            "mm_encoder_batch_start",
            "ec_connector_save_end",
            "ec_connector_load_end",
        ]
        row = {
            "request_id": request_id,
            "modality": modality,
            "first_event_rel_s": min(event["timestamp"] for event in request_events) - t0,
            "last_event_rel_s": max(event["timestamp"] for event in request_events) - t0,
            "observed_duration_s": max(event["timestamp"] for event in request_events)
            - min(event["timestamp"] for event in request_events),
            "event_count": len(request_events),
        }
        for name in key_names:
            event = _first_event(request_events, name)
            row[f"{name}_rel_s"] = "" if event is None else event["timestamp"] - t0

        for interval in intervals:
            if interval["request_id"] == request_id and interval["kind"] != "point":
                row[f"{interval['stage']}_s"] = interval["duration_s"]

        for key_name in ("proxy_receive", "pd_submit", "first_content", "finish"):
            if not by_event.get(key_name):
                warnings.append(f"{request_id}: missing key event {key_name}.")
        summaries.append(row)

    intervals.sort(key=lambda item: (item["start"], item["request_id"], item["worker"], item["stage"]))
    summaries.sort(key=lambda item: ({"video": 0, "image": 1, "unknown": 2}.get(item["modality"], 3), item["first_event_rel_s"], item["request_id"]))
    return intervals, summaries, warnings, t0


def _format_abs_time(ts: float) -> str:
    if ts > 946684800:
        return datetime.fromtimestamp(ts).isoformat(sep=" ", timespec="microseconds")
    return f"{ts:.6f}"


def write_events_csv(events: List[Dict[str, Any]], out_path: PathLike, t0: float) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "request_id",
        "raw_request_id",
        "modality",
        "worker",
        "event",
        "timestamp_abs",
        "timestamp_rel_s",
        "timestamp_raw",
        "timestamp_is_coarse",
        "line_no",
        "source_file",
        "fields_json",
        "raw",
    ]
    with path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=columns)
        writer.writeheader()
        for event in events:
            writer.writerow(
                {
                    "request_id": event["request_id"],
                    "raw_request_id": event.get("raw_request_id", event["request_id"]),
                    "modality": event["modality"],
                    "worker": event["worker"],
                    "event": event["event"],
                    "timestamp_abs": _format_abs_time(event["timestamp"]),
                    "timestamp_rel_s": f"{event['timestamp'] - t0:.6f}",
                    "timestamp_raw": event.get("timestamp_raw", ""),
                    "timestamp_is_coarse": event.get("timestamp_is_coarse", False),
                    "line_no": event.get("line_no", ""),
                    "source_file": event.get("source_file", ""),
                    "fields_json": _safe_json_default(event.get("fields", {})),
                    "raw": event.get("raw", ""),
                }
            )


def write_summary_csv(summaries: List[Dict[str, Any]], out_path: PathLike) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = []  # type: List[str]
    preferred = [
        "request_id",
        "modality",
        "first_event_rel_s",
        "last_event_rel_s",
        "observed_duration_s",
        "event_count",
    ]
    for column in preferred:
        if any(column in row for row in summaries):
            columns.append(column)
    for row in summaries:
        for column in row:
            if column not in columns:
                columns.append(column)

    with path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=columns)
        writer.writeheader()
        for row in summaries:
            formatted = {}
            for key in columns:
                value = row.get(key, "")
                if isinstance(value, float):
                    formatted[key] = f"{value:.6f}"
                else:
                    formatted[key] = value
            writer.writerow(formatted)


def _request_order(events: List[Dict[str, Any]], intervals: List[Dict[str, Any]], t0: float) -> List[str]:
    request_info = {}  # type: Dict[str, Tuple[str, float]]
    for event in events:
        current = request_info.get(event["request_id"])
        modality = event.get("modality", "unknown")
        rel = event["timestamp"] - t0
        if current is None or rel < current[1]:
            request_info[event["request_id"]] = (modality, rel)
    for interval in intervals:
        current = request_info.get(interval["request_id"])
        modality = interval.get("modality", "unknown")
        rel = interval["start"] - t0
        if current is None or rel < current[1]:
            request_info[interval["request_id"]] = (modality, rel)

    modality_rank = {"video": 0, "image": 1, "unknown": 2}
    return [
        request_id
        for request_id, _ in sorted(
            request_info.items(),
            key=lambda item: (modality_rank.get(item[1][0], 3), item[1][1], item[0]),
        )
    ]


def plot_timeline(
    events: List[Dict[str, Any]],
    intervals: List[Dict[str, Any]],
    out_png: PathLike,
    out_pdf: PathLike,
    t0: float,
) -> None:
    """Plot a Gantt-style EPD timeline using matplotlib only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    out_png = Path(out_png)
    out_pdf = Path(out_pdf)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    request_ids = _request_order(events, intervals, t0)
    if not request_ids:
        raise RuntimeError("No requests available to plot.")

    y_positions = {request_id: idx for idx, request_id in enumerate(request_ids)}
    lane_offsets = {"encoder": -0.24, "proxy": 0.0, "pd": 0.24}
    lane_heights = {"encoder": 0.18, "proxy": 0.18, "pd": 0.18}

    colors = {
        "proxy_encoder_roundtrip": "#7a5195",
        "proxy_to_first_content": "#ef5675",
        "proxy_stream_finish": "#ffa600",
        "media_load": "#4c78a8",
        "video_decode": "#72b7b2",
        "mm_processor": "#54a24b",
        "input_processor": "#8cd17d",
        "mm_encoder_batch": "#f58518",
        "ec_save": "#b279a2",
        "mmstate_load": "#9ecae9",
        "state_based_prompt_build": "#ffbf79",
        "ec_load": "#d62728",
        "pd_first_token": "#e45756",
        "pd_decode_finish": "#ff9da6",
        "e_wait_media_to_processor": "#c7c7c7",
        "e_wait_processor_to_input": "#bdbdbd",
        "e_wait_before_encoder": "#969696",
        "pd_wait_after_mm_inputs": "#737373",
    }
    point_colors = {
        "pd_mm_inputs_built": "#2ca02c",
        "external_encoder_cache_hit": "#17becf",
    }

    max_rel = 0.0
    for event in events:
        max_rel = max(max_rel, event["timestamp"] - t0)
    for interval in intervals:
        max_rel = max(max_rel, interval["end"] - t0)

    height = max(4.0, 1.1 + 0.72 * len(request_ids))
    width = max(10.0, min(22.0, 8.0 + 0.12 * max_rel))
    fig, ax = plt.subplots(figsize=(width, height))

    for interval in intervals:
        request_id = interval["request_id"]
        y_base = y_positions[request_id]
        y = y_base + lane_offsets.get(interval["worker"], 0.0)
        start = interval["start"] - t0
        end = interval["end"] - t0
        duration = end - start

        if interval["kind"] == "point":
            ax.scatter(
                [start],
                [y],
                marker="D",
                s=28,
                color=point_colors.get(interval["stage"], "#333333"),
                zorder=4,
            )
            continue

        if duration <= 0:
            duration = max(max_rel * 0.002, 0.002)
        color = colors.get(interval["stage"], "#888888")
        hatch = "///" if interval["kind"] == "gap" else None
        ax.barh(
            y,
            duration,
            left=start,
            height=lane_heights.get(interval["worker"], 0.18),
            color=color,
            edgecolor="#333333" if interval["kind"] == "gap" else "white",
            linewidth=0.45,
            hatch=hatch,
            alpha=0.88 if interval["kind"] == "interval" else 0.55,
            zorder=3,
        )

        label = ANNOTATIONS.get(interval["stage"])
        if label and duration >= max(0.04 * max_rel, 0.05):
            ax.text(
                start + duration / 2.0,
                y,
                label,
                ha="center",
                va="center",
                fontsize=7,
                color="black",
                clip_on=True,
                zorder=5,
            )

    ax.set_yticks([y_positions[request_id] for request_id in request_ids])
    ax.set_yticklabels(request_ids, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Time since earliest proxy_receive (s)")
    ax.set_ylabel("request_id grouped by modality")
    ax.set_title("vLLM EPD Execution Timeline")
    ax.grid(axis="x", color="#dddddd", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(left=min(0.0, -0.01 * max_rel), right=max_rel * 1.03 + 0.05)

    modality_by_request = {}  # type: Dict[str, str]
    for event in events:
        modality_by_request.setdefault(event["request_id"], event.get("modality", "unknown"))
    for interval in intervals:
        modality_by_request.setdefault(interval["request_id"], interval.get("modality", "unknown"))

    last_modality = None
    group_start = 0
    for idx, request_id in enumerate(request_ids + ["__end__"]):
        modality = modality_by_request.get(request_id)
        if idx == 0:
            last_modality = modality
            group_start = 0
            continue
        if modality != last_modality:
            group_mid = (group_start + idx - 1) / 2.0
            ax.text(
                -0.01,
                group_mid,
                str(last_modality).upper(),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8,
                fontweight="bold",
            )
            if idx < len(request_ids):
                ax.axhline(idx - 0.5, color="#222222", linewidth=0.8, alpha=0.55)
            group_start = idx
            last_modality = modality

    legend_items = [  # type: List[Any]
        Patch(facecolor=colors["video_decode"], edgecolor="white", label="E decode"),
        Patch(facecolor=colors["mm_processor"], edgecolor="white", label="E processor"),
        Patch(facecolor=colors["mm_encoder_batch"], edgecolor="white", label="E encoder"),
        Patch(facecolor=colors["ec_save"], edgecolor="white", label="EC save"),
        Patch(facecolor=colors["pd_first_token"], edgecolor="white", label="PD first-token"),
        Patch(facecolor="#969696", edgecolor="#333333", hatch="///", alpha=0.55, label="wait gap"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#17becf", markersize=6, label="point event"),
    ]
    ax.legend(handles=legend_items, loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct and plot vLLM EPD timelines from encoder, PD, and proxy logs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python plot_epd_timeline.py \\\n"
            "    --encoder-log encoder_offset7.1s.log \\\n"
            "    --pd-log pd_offset7.1s.log \\\n"
            "    --proxy-log proxy_offset7.1s.log \\\n"
            "    --out-prefix outputs/timeline_offset7p1 \\\n"
            "    --exclude-request-regex \"warmup|image_only_1i\""
        ),
    )
    parser.add_argument("--encoder-log", required=True, help="Path to encoder log.")
    parser.add_argument("--pd-log", required=True, help="Path to PD log.")
    parser.add_argument("--proxy-log", required=True, help="Path to proxy log.")
    parser.add_argument("--out-prefix", help="Output path prefix.")
    parser.add_argument("--include-request-regex", help="Only include request ids matching this regex.")
    parser.add_argument("--exclude-request-regex", help="Exclude request ids matching this regex.")
    parser.add_argument(
        "--list-requests",
        action="store_true",
        help="List parsed request ids after filtering, then exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.list_requests and not args.out_prefix:
        print("ERROR: --out-prefix is required unless --list-requests is used.", file=sys.stderr)
        return 2

    out_prefix = Path(args.out_prefix) if args.out_prefix else None
    if args.out_prefix:
        out_prefix.parent.mkdir(parents=True, exist_ok=True)

    events, parse_warnings = collect_events(args.encoder_log, args.pd_log, args.proxy_log)
    try:
        events = filter_events(events, args.include_request_regex, args.exclude_request_regex)
    except re.error as exc:
        print(f"ERROR: invalid request regex: {exc}", file=sys.stderr)
        return 2
    if not events:
        print("ERROR: no events remain after request filtering.", file=sys.stderr)
        for warning in parse_warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
        return 2

    if args.list_requests:
        list_requests(events)
        for warning in parse_warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
        return 0

    intervals, summaries, build_warnings, t0 = build_intervals(events)

    events_csv = Path(f"{out_prefix}_events.csv")
    summary_csv = Path(f"{out_prefix}_summary.csv")
    timeline_png = Path(f"{out_prefix}_timeline.png")
    timeline_pdf = Path(f"{out_prefix}_timeline.pdf")

    write_events_csv(events, events_csv, t0)
    write_summary_csv(summaries, summary_csv)
    if intervals:
        plot_timeline(events, intervals, timeline_png, timeline_pdf, t0)
    else:
        print("WARNING: no intervals to plot; timeline files were not written.", file=sys.stderr)

    for warning in parse_warnings + build_warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    print(f"Wrote {events_csv}")
    print(f"Wrote {summary_csv}")
    if intervals:
        print(f"Wrote {timeline_png}")
        print(f"Wrote {timeline_pdf}")
    print(f"Parsed {len(events)} events, built {len(intervals)} intervals for {len(summaries)} requests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

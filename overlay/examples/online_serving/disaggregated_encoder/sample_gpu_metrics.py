#!/usr/bin/env python3
"""External NVML time-series sampler; no vLLM, torch, or CUDA import."""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, TextIO


FIELDS = ["wall_timestamp", "epoch_timestamp", "monotonic_timestamp",
          "physical_gpu_index", "gpu_uuid", "role", "utilization_gpu_pct",
          "utilization_memory_pct", "memory_used_mib", "power_draw_w"]


def load_nvml() -> Any:
    # Keep the sampler independent of vLLM's package initialization (and torch).
    import pynvml

    return pynvml


def mapped_devices(nvml: Any, encoder: int, pd: int) -> tuple[dict, dict]:
    if encoder == pd:
        raise ValueError("Encoder and PD must use distinct physical GPUs")
    mapping = {}
    handles = {}
    for role, index in (("encoder", encoder), ("pd", pd)):
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        uuid = nvml.nvmlDeviceGetUUID(handle)
        if isinstance(uuid, bytes):
            uuid = uuid.decode("ascii")
        if not isinstance(uuid, str) or not uuid:
            raise ValueError(f"invalid GPU UUID for physical index {index}")
        mapping[role] = {"physical_index": index, "uuid": uuid}
        handles[role] = handle
    return mapping, handles


def gpu_mapping(encoder: int, pd: int) -> dict:
    """Resolve physical devices for the E3 runner without leaving NVML open."""
    nvml = load_nvml()
    nvml.nvmlInit()
    try:
        mapping, _ = mapped_devices(nvml, encoder, pd)
        return mapping
    finally:
        nvml.nvmlShutdown()


def metric_row(nvml: Any, role: str, device: dict, handle: Any,
               tick_wall: float, tick_mono: float) -> dict:
    utilization = nvml.nvmlDeviceGetUtilizationRates(handle)
    memory = nvml.nvmlDeviceGetMemoryInfo(handle)
    try:
        power_w = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
    except nvml.NVMLError_NotSupported:
        power_w = None
    return {
        "wall_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S",
                                        time.localtime(tick_wall)),
        "epoch_timestamp": tick_wall,
        "monotonic_timestamp": tick_mono,
        "physical_gpu_index": device["physical_index"],
        "gpu_uuid": device["uuid"],
        "role": role,
        "utilization_gpu_pct": utilization.gpu,
        "utilization_memory_pct": utilization.memory,
        "memory_used_mib": memory.used / (1024 ** 2),
        "power_draw_w": power_w,
    }


def advance_deadline(current_tick: float, interval_s: float,
                     after_query: float) -> float:
    """Return the next future nominal tick, skipping missed grid points."""
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("sampling interval must be positive and finite")
    next_tick = current_tick + interval_s
    if next_tick <= after_query:
        missed = math.floor((after_query - next_tick) / interval_s) + 1
        next_tick += missed * interval_s
        # Correct possible floating-point rounding at an exact boundary.
        if next_tick <= after_query:
            next_tick += interval_s
    return next_tick


def sample_loop(nvml: Any, mapping: dict, handles: dict,
                writer: csv.DictWriter, output: TextIO, interval_s: float,
                should_stop: Callable[[], bool], *, clock: Any = time,
                max_ticks: int | None = None) -> None:
    next_tick = clock.perf_counter()
    ticks = 0
    while not should_stop() and (max_ticks is None or ticks < max_ticks):
        now = clock.perf_counter()
        if now < next_tick:
            clock.sleep(next_tick - now)
        if should_stop():
            break
        tick_mono = clock.perf_counter()
        tick_wall = clock.time()
        for role in ("encoder", "pd"):
            writer.writerow(metric_row(nvml, role, mapping[role], handles[role],
                                       tick_wall, tick_mono))
        output.flush()
        ticks += 1
        next_tick = advance_deadline(next_tick, interval_s,
                                     clock.perf_counter())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval-ms", type=int, default=200)
    parser.add_argument("--gpu-e", type=int, required=True)
    parser.add_argument("--gpu-pd", type=int, required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    if args.interval_ms < 100:
        parser.error("--interval-ms must be >= 100")

    nvml = load_nvml()
    stop_requested = False

    def stop(_sig: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_term = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    initialized = False
    try:
        nvml.nvmlInit()
        initialized = True
        mapping, handles = mapped_devices(nvml, args.gpu_e, args.gpu_pd)
        print(json.dumps({"gpu_mapping": mapping}), flush=True)
        output = Path(args.output_csv)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            writer.writeheader()
            handle.flush()
            sample_loop(nvml, mapping, handles, writer, handle,
                        args.interval_ms / 1000.0, lambda: stop_requested)
        return 0
    finally:
        try:
            if initialized:
                nvml.nvmlShutdown()
        finally:
            signal.signal(signal.SIGTERM, previous_term)
            signal.signal(signal.SIGINT, previous_int)


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[4]
DEEP_TRACE_PATH = ROOT / "vllm" / "v1" / "deep_trace.py"
QWEN_PATH = ROOT / "vllm" / "model_executor" / "models" / "qwen2_5_vl.py"
RUNNER_PATH = ROOT / "vllm" / "v1" / "worker" / "gpu_model_runner.py"
ENVS_PATH = ROOT / "vllm" / "envs.py"


def load_deep_trace(monkeypatch, module_name: str):
    vllm_module = ModuleType("vllm")
    vllm_module.__path__ = []  # type: ignore[attr-defined]
    logger_module = ModuleType("vllm.logger")
    logger_module.init_logger = logging.getLogger  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_module)

    spec = importlib.util.spec_from_file_location(module_name, DEEP_TRACE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_encoder_runtime_trace_is_disabled_by_default(monkeypatch, capsys):
    monkeypatch.delenv("VLLM_EPD_TRACE_ENCODER_RUNTIME", raising=False)
    trace = load_deep_trace(monkeypatch, "deep_trace_runtime_disabled")
    token = trace.set_encoder_runtime_trace_context(
        {"request_id": "req-image", "request_ids": ["req-image"]}
    )
    try:
        trace.emit_encoder_runtime_trace(
            modality="image",
            encoder_output_token_count=144,
            encoder_runtime_ms=1.25,
        )
    finally:
        trace.reset_encoder_runtime_trace_context(token)
    assert capsys.readouterr().out == ""


def test_encoder_runtime_trace_emits_structured_chunk_record(monkeypatch, capsys):
    monkeypatch.setenv("VLLM_EPD_TRACE_ENCODER_RUNTIME", "1")
    trace = load_deep_trace(monkeypatch, "deep_trace_runtime_enabled")
    trace.emit_encoder_runtime_trace(
        modality="image",
        encoder_output_token_count=144,
        encoder_runtime_ms=1.0,
    )
    assert capsys.readouterr().out == ""

    token = trace.set_encoder_runtime_trace_context(
        {
            "request_id": "req-video",
            "request_ids": ["req-video"],
            "modalities": ["video"],
            "invocation_batch_size": 1,
            "expected_size": 7904,
            "expected_sizes": [7904],
        }
    )
    try:
        trace.emit_encoder_runtime_trace(
            modality="video",
            encoder_output_token_count=1976,
            encoder_runtime_ms=12.5,
            input_patch_count=7904,
            chunk_idx=2,
            num_chunks=4,
            chunk_size_t=4,
            chunk_expected_size=1976,
            expected_size=7904,
        )
    finally:
        trace.reset_encoder_runtime_trace_context(token)

    line = capsys.readouterr().out.strip()
    prefix = "VLLM_EPD_ENCODER_RUNTIME "
    assert line.startswith(prefix)
    payload = json.loads(line[len(prefix) :])
    assert payload["event"] == "visual_encoder_runtime"
    assert payload["request_id"] == "req-video"
    assert payload["modality"] == "video"
    assert payload["visual_token_count"] == 1976
    assert payload["encoder_output_token_count"] == 1976
    assert payload["encoder_runtime_ms"] == 12.5
    assert payload["chunk_idx"] == 2
    assert payload["num_chunks"] == 4
    assert payload["chunk_size_t"] == 4
    assert payload["expected_size"] == 7904


def test_runtime_trace_is_opt_in_and_event_timed_at_visual_tower():
    envs_text = ENVS_PATH.read_text(encoding="utf-8")
    qwen_text = QWEN_PATH.read_text(encoding="utf-8")
    runner_text = RUNNER_PATH.read_text(encoding="utf-8")

    assert 'os.getenv("VLLM_EPD_TRACE_ENCODER_RUNTIME", "0")' in envs_text
    assert "torch.cuda.Event(enable_timing=True)" in qwen_text
    helper = qwen_text.split("def _trace_visual_encoder_call", maxsplit=1)[1].split(
        "def run_video_encoder_chunk", maxsplit=1
    )[0]
    assert "start_event.record()" in helper
    assert "end_event.record()" in helper
    assert "end_event.synchronize()" in helper
    assert "torch.cuda.synchronize" not in helper
    assert "encoder_output_token_count = int(output.shape[0])" in helper
    assert "torch.cat(chunk_outputs, dim=0)" in qwen_text
    assert "set_encoder_runtime_trace_context" in runner_text

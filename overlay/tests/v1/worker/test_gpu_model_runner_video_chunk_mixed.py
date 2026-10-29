# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core.sched.output import VideoChunkSchedule
from vllm.v1.worker import gpu_model_runner as runner_module
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


class FakeModel:
    def __init__(self):
        self.chunk_calls = 0
        self.ordinary_calls = []

    def run_video_encoder_chunk(self, *args, **kwargs):
        self.chunk_calls += 1
        return torch.ones((1, 2))

    def embed_multimodal(self, *, batch):
        self.ordinary_calls.extend(item["name"] for item in batch)
        return [torch.tensor([[float(item["value"]), 0.0]]) for item in batch]


class FakeRunner:
    _video_chunk_encoder_input_keys = GPUModelRunner._video_chunk_encoder_input_keys
    _execute_video_chunk_yield_encoder = (
        GPUModelRunner._execute_video_chunk_yield_encoder
    )
    _batch_mm_inputs_from_scheduler = GPUModelRunner._batch_mm_inputs_from_scheduler

    def __init__(self, tmp_path, ordinary):
        self.model = FakeModel()
        self.requests = {
            "chunk": SimpleNamespace(
                mm_features=[SimpleNamespace(
                    identifier="chunk-key", modality="video", data={"name": "chunk"},
                    mm_position=None,
                )]
            )
        }
        for name, modality in ordinary:
            self.requests[name] = SimpleNamespace(
                mm_features=[SimpleNamespace(
                    identifier=f"{name}-key", modality=modality,
                    data={"name": name, "value": len(self.requests)},
                    mm_position=None,
                )]
            )
        self.video_chunk_states = {}
        self.encoder_cache = {}
        self.saved = []
        self.root = tmp_path
        self.vllm_config = SimpleNamespace()
        self.observability_config = None
        self.lora_config = None
        self.is_multimodal_pruning_enabled = False
        self.device = "cpu"
        self.pin_memory = False

    def _video_chunk_yield_gate_check(self, scheduler_output):
        return True

    def _execute_video_chunk_bootstrap(self, scheduler_output):
        return None

    def _write_video_pre_encoder_ready_marker(self, **kwargs):
        pass

    def timed_encoder_operation(self, *args):
        return nullcontext()

    def maybe_save_ec_to_connector(self, encoder_cache, key, **kwargs):
        assert key in encoder_cache
        self.saved.append(key)
        path = self.root / key / "encoder_cache.safetensors"
        path.parent.mkdir()
        path.write_bytes(b"saved")


@pytest.fixture(autouse=True)
def stub_ordinary_encoder_context(monkeypatch):
    monkeypatch.setattr(runner_module, "ENCODER_RUNTIME_TRACE_ENABLED", False)
    monkeypatch.setattr(runner_module, "set_forward_context", lambda *a: nullcontext())
    monkeypatch.setattr(
        runner_module,
        "group_mm_kwargs_by_modality",
        lambda items, **kwargs: (
            (modality, 1, {"batch": [data]}) for modality, data in items
        ),
    )
    monkeypatch.setattr(
        runner_module,
        "get_deep_trace_worker_role_from_config",
        lambda config: "encoder",
    )
    monkeypatch.setattr(
        runner_module, "get_deep_trace_event_prefix_from_role", lambda role: "e"
    )
    monkeypatch.setattr(runner_module, "active_phase_start", lambda **kwargs: None)
    monkeypatch.setattr(runner_module, "active_phase_end", lambda **kwargs: None)
    monkeypatch.setattr(runner_module, "deep_trace", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner_module, "_deep_trace_tensor_shapes", lambda value: None)


def run_step(tmp_path, ordinary, *, chunk_kind):
    runner = FakeRunner(tmp_path, ordinary)
    chunk_schedules = {}
    scheduled_inputs = {name: [0] for name, _ in ordinary}
    if chunk_kind:
        chunk_idx = 0 if chunk_kind == "partial" else 1
        chunk_schedules["chunk"] = [VideoChunkSchedule("chunk", 0, chunk_idx, 2)]
        scheduled_inputs = {"chunk": [0], **scheduled_inputs}
        runner.video_chunk_states[("chunk", 0)] = SimpleNamespace(
            chunk_outputs=[] if chunk_kind == "partial" else [torch.ones((1, 2))],
            chunk_bounds=[(0, 1), (1, 2)],
            pixel_values_videos=torch.ones((2, 2)),
            video_grid_thw=torch.ones((1, 3)),
            expected_size=2,
            modality="video",
            cache_key="chunk-key",
        )
    output = SimpleNamespace(
        scheduled_video_chunks=chunk_schedules,
        scheduled_encoder_inputs=scheduled_inputs,
    )
    encoder_outputs, chunk_outputs = GPUModelRunner._execute_mm_encoder(runner, output)
    return runner, encoder_outputs, chunk_outputs


@pytest.mark.parametrize("modality", ["video", "image"])
def test_final_chunk_and_ordinary_item_both_publish_once(tmp_path, modality):
    runner, outputs, chunks = run_step(
        tmp_path, [("ordinary", modality)], chunk_kind="final"
    )
    assert runner.model.chunk_calls == 1
    assert runner.model.ordinary_calls == ["ordinary"]
    assert len(outputs) == 1 and len(chunks) == 1 and chunks[0].is_final
    assert runner.saved == ["chunk-key", "ordinary-key"]
    assert (tmp_path / "chunk-key" / "encoder_cache.safetensors").is_file()
    assert (tmp_path / "ordinary-key" / "encoder_cache.safetensors").is_file()
    assert set(runner.encoder_cache) == {"chunk-key", "ordinary-key"}
    assert runner.video_chunk_states == {}


def test_partial_chunk_and_admitted_image_preserve_continuation(tmp_path):
    runner, outputs, chunks = run_step(
        tmp_path, [("image", "image")], chunk_kind="partial"
    )
    assert runner.model.chunk_calls == 1
    assert runner.model.ordinary_calls == ["image"]
    assert len(outputs) == 1 and len(chunks) == 1 and not chunks[0].is_final
    assert runner.saved == ["image-key"]
    assert len(runner.video_chunk_states[("chunk", 0)].chunk_outputs) == 1
    assert "chunk-key" not in runner.encoder_cache


def test_chunk_only_baseline(tmp_path):
    runner, outputs, chunks = run_step(tmp_path, [], chunk_kind="final")
    assert outputs == [] and len(chunks) == 1
    assert runner.model.chunk_calls == 1
    assert runner.model.ordinary_calls == []
    assert runner.saved == ["chunk-key"]


def test_ordinary_only_baseline(tmp_path):
    runner, outputs, chunks = run_step(
        tmp_path, [("video", "video")], chunk_kind=None
    )
    assert len(outputs) == 1 and chunks == []
    assert runner.model.chunk_calls == 0
    assert runner.model.ordinary_calls == ["video"]
    assert runner.saved == ["video-key"]


def test_final_chunk_with_multiple_ordinary_inputs(tmp_path):
    runner, outputs, chunks = run_step(
        tmp_path, [("image", "image"), ("video", "video")], chunk_kind="final"
    )
    assert len(outputs) == 2 and len(chunks) == 1
    assert runner.model.chunk_calls == 1
    assert runner.model.ordinary_calls == ["image", "video"]
    assert runner.saved == ["chunk-key", "image-key", "video-key"]


def test_partition_uses_input_id_not_only_request_id(tmp_path):
    runner = FakeRunner(tmp_path, [])
    runner.requests["chunk"].mm_features.append(SimpleNamespace(
        identifier="same-request-image-key", modality="image",
        data={"name": "same-request-image", "value": 3}, mm_position=None,
    ))
    runner.video_chunk_states[("chunk", 0)] = SimpleNamespace(
        chunk_outputs=[torch.ones((1, 2))],
        chunk_bounds=[(0, 1), (1, 2)],
        pixel_values_videos=torch.ones((2, 2)),
        video_grid_thw=torch.ones((1, 3)),
        expected_size=2,
        modality="video",
        cache_key="chunk-key",
    )
    output = SimpleNamespace(
        scheduled_video_chunks={"chunk": [VideoChunkSchedule("chunk", 0, 1, 2)]},
        scheduled_encoder_inputs={"chunk": [0, 1]},
    )

    outputs, chunks = GPUModelRunner._execute_mm_encoder(runner, output)

    assert len(outputs) == len(chunks) == 1
    assert runner.model.chunk_calls == 1
    assert runner.model.ordinary_calls == ["same-request-image"]
    assert runner.saved == ["chunk-key", "same-request-image-key"]


def test_fresh_video_ec_save_failure_does_not_return_success(tmp_path):
    runner = FakeRunner(tmp_path, [("video", "video")])
    runner.video_chunk_states[("chunk", 0)] = SimpleNamespace(
        chunk_outputs=[torch.ones((1, 2))],
        chunk_bounds=[(0, 1), (1, 2)],
        pixel_values_videos=torch.ones((2, 2)),
        video_grid_thw=torch.ones((1, 3)),
        expected_size=2,
        modality="video",
        cache_key="chunk-key",
    )
    original_save = runner.maybe_save_ec_to_connector

    def fail_ordinary_save(cache, key, **kwargs):
        if key == "video-key":
            raise RuntimeError("EC publication failed")
        original_save(cache, key, **kwargs)

    runner.maybe_save_ec_to_connector = fail_ordinary_save
    output = SimpleNamespace(
        scheduled_video_chunks={"chunk": [VideoChunkSchedule("chunk", 0, 1, 2)]},
        scheduled_encoder_inputs={"chunk": [0], "video": [0]},
    )

    with pytest.raises(RuntimeError, match="EC publication failed"):
        GPUModelRunner._execute_mm_encoder(runner, output)

    assert runner.model.ordinary_calls == ["video"]
    assert not (tmp_path / "video-key" / "encoder_cache.safetensors").exists()

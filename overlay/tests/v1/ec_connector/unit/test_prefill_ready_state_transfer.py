# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import vllm.envs as envs
from vllm.v1 import prefill_state


ROOT = Path(__file__).resolve().parents[4]
SCRIPT_DIR = ROOT / "examples" / "online_serving" / "disaggregated_encoder"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


proxy = load_module("disagg_epd_proxy", SCRIPT_DIR / "disagg_epd_proxy.py")
configs = load_module("ablation_configs_for_prefill_state", SCRIPT_DIR / "ablation_configs.py")


class DummyPosition:
    offset = 0
    length = 1

    def get_num_embeds(self):
        return 1

    def extract_embeds_range(self):
        return [(0, 1)]


def video_feature(mm_hash: str = "video_hash"):
    return SimpleNamespace(
        modality="video",
        mm_hash=mm_hash,
        identifier=mm_hash,
        mm_position=DummyPosition(),
        data={},
    )


def image_feature():
    return SimpleNamespace(modality="image")


def producer_config(storage_path=None):
    class ECConfig:
        is_ec_producer = True
        is_ec_consumer = False

        def get_from_extra_config(self, key, default=None):
            if key == "shared_storage_path":
                return storage_path
            return default

    return SimpleNamespace(ec_transfer_config=ECConfig())


def request_with_videos(count: int):
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {"url": f"file:///video_{idx}.mp4"},
                    }
                    for idx in range(count)
                ],
            }
        ]
    }


def write_state_map(
    tmp_path: Path, child_req_id: str, state_id: str,
    identifier: str | None = None,
):
    identifier = identifier or state_id
    state_path = tmp_path / f"{state_id}.mmstate.pt"
    state_path.write_bytes(b"placeholder")
    map_path = Path(proxy.state_map_path_for_request(str(tmp_path), child_req_id))
    map_path.write_text(
        json.dumps(
            {
                "request_id": child_req_id,
                "mm_hash": state_id,
                "identifier": identifier,
                "state_path": str(state_path),
            }
        ),
        encoding="utf-8",
    )
    return state_path, map_path


def write_example_ec_artifact(tmp_path: Path, identifier: str):
    path = tmp_path / identifier / "encoder_cache.safetensors"
    path.parent.mkdir()
    path.write_bytes(b"safetensors-placeholder")
    return path


@pytest.fixture(autouse=True)
def reset_env_cache():
    envs.disable_envs_cache()
    yield
    envs.disable_envs_cache()


@pytest.mark.parametrize(
    ("use_value", "compare_value", "export_expected", "compare_expected"),
    [
        ("0", "0", False, False),
        ("1", "0", True, False),
        ("1", "1", True, True),
        ("0", "1", True, True),
    ],
)
def test_prefill_ready_flag_decisions(
    monkeypatch,
    use_value,
    compare_value,
    export_expected,
    compare_expected,
):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", use_value)
    monkeypatch.setenv("VLLM_PREFILL_READY_STATE_COMPARE", compare_value)

    assert prefill_state.prefill_ready_mmstate_enabled() is (use_value == "1")
    assert prefill_state.prefill_ready_state_compare_enabled() is compare_expected
    assert prefill_state.prefill_ready_state_export_required() is export_expected


@pytest.mark.parametrize(
    ("use_value", "compare_value", "save_expected", "compare_expected"),
    [
        ("0", "0", False, False),
        ("1", "0", True, False),
        ("1", "1", True, False),
        ("0", "1", True, False),
    ],
)
def test_encoder_worker_export_is_not_gated_by_compare(
    monkeypatch,
    use_value,
    compare_value,
    save_expected,
    compare_expected,
):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", use_value)
    monkeypatch.setenv("VLLM_PREFILL_READY_STATE_COMPARE", compare_value)
    calls = {"save": 0, "compare": 0}

    monkeypatch.setattr(
        prefill_state,
        "_save_video_media_states",
        lambda *args, **kwargs: calls.__setitem__("save", calls["save"] + 1),
    )
    monkeypatch.setattr(
        prefill_state,
        "_compare_video_media_states",
        lambda *args, **kwargs: calls.__setitem__("compare", calls["compare"] + 1),
    )

    config = SimpleNamespace(
        ec_transfer_config=SimpleNamespace(is_ec_producer=True, is_ec_consumer=False)
    )
    prefill_state.maybe_dump_or_compare_video_media_state(
        config,
        request_id="formal-request",
        mm_features=[video_feature()],
        prompt_token_ids=[1, 2, 3],
    )

    assert bool(calls["save"]) is save_expected
    assert bool(calls["compare"]) is compare_expected


def test_pd_worker_comparison_is_gated_only_by_compare(monkeypatch):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_STATE_COMPARE", "1")
    calls = {"save": 0, "compare": 0}

    monkeypatch.setattr(
        prefill_state,
        "_save_video_media_states",
        lambda *args, **kwargs: calls.__setitem__("save", calls["save"] + 1),
    )
    monkeypatch.setattr(
        prefill_state,
        "_compare_video_media_states",
        lambda *args, **kwargs: calls.__setitem__("compare", calls["compare"] + 1),
    )

    config = SimpleNamespace(
        ec_transfer_config=SimpleNamespace(is_ec_producer=False, is_ec_consumer=True)
    )
    prefill_state.maybe_dump_or_compare_video_media_state(
        config,
        request_id="formal-request",
        mm_features=[video_feature()],
        prompt_token_ids=[1, 2, 3],
    )

    assert calls == {"save": 0, "compare": 1}


def test_boolean_env_registration_parses_zero_and_one(monkeypatch):
    assert "VLLM_PREFILL_READY_STATE_COMPARE" in envs.environment_variables
    assert "VLLM_PREFILL_READY_MMSTATE_STRICT" in envs.environment_variables

    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "0")
    monkeypatch.setenv("VLLM_PREFILL_READY_STATE_COMPARE", "0")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "0")
    assert envs.VLLM_USE_PREFILL_READY_MMSTATE is False
    assert envs.VLLM_PREFILL_READY_STATE_COMPARE is False
    assert envs.VLLM_PREFILL_READY_MMSTATE_STRICT is False

    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_STATE_COMPARE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    assert envs.VLLM_USE_PREFILL_READY_MMSTATE is True
    assert envs.VLLM_PREFILL_READY_STATE_COMPARE is True
    assert envs.VLLM_PREFILL_READY_MMSTATE_STRICT is True


def test_non_strict_state_save_exception_warns_without_reraising(
    monkeypatch,
    caplog,
):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "0")
    monkeypatch.setattr(
        prefill_state,
        "_save_video_media_states",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with caplog.at_level(logging.WARNING):
        prefill_state.maybe_dump_or_compare_video_media_state(
            producer_config("/tmp"),
            request_id="formal-request",
            mm_features=[video_feature()],
            prompt_token_ids=[1],
        )

    assert "prefill_state_error" in caplog.text


def test_strict_state_save_exception_is_reraised(monkeypatch):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    monkeypatch.setattr(
        prefill_state,
        "_save_video_media_states",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        prefill_state.maybe_dump_or_compare_video_media_state(
            producer_config("/tmp"),
            request_id="formal-request",
            mm_features=[video_feature()],
            prompt_token_ids=[1],
        )


def test_compare_only_strict_does_not_make_export_failure_fatal(monkeypatch):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "0")
    monkeypatch.setenv("VLLM_PREFILL_READY_STATE_COMPARE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    monkeypatch.setattr(
        prefill_state,
        "_save_video_media_states",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("diagnostic")),
    )

    prefill_state.maybe_dump_or_compare_video_media_state(
        producer_config("/tmp"),
        request_id="diagnostic-request",
        mm_features=[video_feature()],
        prompt_token_ids=[1],
    )


def test_missing_shared_storage_path_is_fatal_only_in_strict_transfer(monkeypatch):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "0")
    prefill_state.maybe_dump_or_compare_video_media_state(
        producer_config(None),
        request_id="formal-request",
        mm_features=[video_feature()],
        prompt_token_ids=[1],
    )

    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    with pytest.raises(RuntimeError, match="shared_storage_path"):
        prefill_state.maybe_dump_or_compare_video_media_state(
            producer_config(None),
            request_id="formal-request",
            mm_features=[video_feature()],
            prompt_token_ids=[1],
        )


def test_strict_transfer_does_not_fail_image_only_request(monkeypatch):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    prefill_state.maybe_dump_or_compare_video_media_state(
        producer_config(None),
        request_id="image-request",
        mm_features=[image_feature()],
        prompt_token_ids=[1],
    )


def test_proxy_rewrites_formal_video_url_to_video_state(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "0")
    monkeypatch.setattr(proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path))
    child_req_id = "formal-request-video"
    write_state_map(tmp_path, child_req_id, "formal_hash")

    rewrite = proxy._load_mmstate_rewrite("formal-request", child_req_id, 0)
    assert rewrite is not None
    assert rewrite["state_id"] == "formal_hash"

    request_data = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "video_url", "video_url": {"url": "file:///formal.mp4"}},
                ],
            }
        ]
    }
    assert proxy.rewrite_video_urls_to_mmstate(request_data, [rewrite], "formal-request")
    video_item = request_data["messages"][0]["content"][1]
    assert video_item["type"] == "video_state"
    assert video_item["video_state"]["state_id"] == "formal_hash"
    assert "video_url" not in video_item


def test_proxy_does_not_select_warmup_state_for_formal_request(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "0")
    monkeypatch.setattr(proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path))
    warmup_child_req_id = "suite-warmup-video"
    write_state_map(tmp_path, warmup_child_req_id, "warmup_hash")

    rewrite = proxy._load_mmstate_rewrite("suite-run01-video", "suite-run01-video", 0)
    assert rewrite is None


def test_proxy_reports_missing_state_map_when_transfer_enabled(
    monkeypatch,
    tmp_path,
    caplog,
):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "0")
    monkeypatch.setattr(proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path))

    with caplog.at_level(logging.WARNING, logger="proxy"):
        rewrite = proxy._load_mmstate_rewrite("formal-request", "formal-child", 0)

    assert rewrite is None
    assert "reason=state_map_missing" in caplog.text


def test_proxy_missing_state_map_strict_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    monkeypatch.setattr(proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path))

    with pytest.raises(HTTPException) as exc_info:
        proxy._load_mmstate_rewrite("formal-request", "formal-child", 0)

    assert exc_info.value.status_code == 502
    assert "state_map_missing" in str(exc_info.value.detail)


def test_proxy_malformed_state_map_strict_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    monkeypatch.setattr(proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path))
    map_path = Path(proxy.state_map_path_for_request(str(tmp_path), "formal-child"))
    map_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(HTTPException) as exc_info:
        proxy._load_mmstate_rewrite("formal-request", "formal-child", 0)

    assert exc_info.value.status_code == 502
    assert "state_map_parse_failed" in str(exc_info.value.detail)


def test_proxy_missing_state_file_strict_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    monkeypatch.setattr(proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path))
    map_path = Path(proxy.state_map_path_for_request(str(tmp_path), "formal-child"))
    map_path.write_text(
        json.dumps(
            {
                "request_id": "formal-child",
                "mm_hash": "missing_hash",
                "state_path": str(tmp_path / "missing_hash.mmstate.pt"),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(HTTPException) as exc_info:
        proxy._load_mmstate_rewrite("formal-request", "formal-child", 0)

    assert exc_info.value.status_code == 502
    assert "state_file_missing" in str(exc_info.value.detail)


def test_proxy_strict_rejects_state_without_example_ec_artifact(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    monkeypatch.setattr(
        proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path)
    )
    write_state_map(tmp_path, "formal-child", "state-hash", "ec-identifier")

    with pytest.raises(HTTPException) as exc_info:
        proxy._load_mmstate_rewrite("formal-request", "formal-child", 0)

    assert exc_info.value.status_code == 502
    assert "ec_cache_missing" in str(exc_info.value.detail)


def test_proxy_strict_rewrites_with_example_ec_artifact_by_identifier(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    monkeypatch.setattr(
        proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path)
    )
    write_state_map(tmp_path, "formal-child", "state-hash", "ec-identifier")
    write_example_ec_artifact(tmp_path, "ec-identifier")

    rewrite = proxy._load_mmstate_rewrite("formal-request", "formal-child", 0)
    assert rewrite is not None
    assert rewrite["state_id"] == "state-hash"
    request_data = request_with_videos(1)
    assert proxy.rewrite_video_urls_to_mmstate(
        request_data, [rewrite], "formal-request"
    )
    assert request_data["messages"][0]["content"][0]["type"] == "video_state"


def test_proxy_strict_does_not_use_mm_hash_as_example_ec_key(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    monkeypatch.setattr(
        proxy, "prefill_ready_mmstate_storage_path", lambda: str(tmp_path)
    )
    write_state_map(tmp_path, "formal-child", "state-hash", "ec-identifier")
    write_example_ec_artifact(tmp_path, "state-hash")

    with pytest.raises(HTTPException) as exc_info:
        proxy._load_mmstate_rewrite("formal-request", "formal-child", 0)

    assert "ec_cache_missing" in str(exc_info.value.detail)


def test_two_video_strict_rewrite_succeeds_when_both_states_exist(monkeypatch):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    request_data = request_with_videos(2)
    rewrites = [
        {"item_index": 0, "state_id": "state0", "state_path": "/tmp/state0"},
        {"item_index": 1, "state_id": "state1", "state_path": "/tmp/state1"},
    ]

    assert proxy.rewrite_video_urls_to_mmstate(request_data, rewrites, "formal-request")
    content = request_data["messages"][0]["content"]
    assert [item["type"] for item in content] == ["video_state", "video_state"]


def test_two_video_strict_rewrite_fails_when_one_state_is_missing(monkeypatch):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")
    request_data = request_with_videos(2)
    rewrites = [{"item_index": 0, "state_id": "state0", "state_path": "/tmp/state0"}]

    with pytest.raises(HTTPException) as exc_info:
        proxy.rewrite_video_urls_to_mmstate(request_data, rewrites, "formal-request")

    assert exc_info.value.status_code == 502
    assert [item["type"] for item in request_data["messages"][0]["content"]] == [
        "video_url",
        "video_url",
    ]


def test_two_video_non_strict_missing_state_preserves_original_urls(monkeypatch):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "0")
    request_data = request_with_videos(2)
    rewrites = [{"item_index": 0, "state_id": "state0", "state_path": "/tmp/state0"}]

    assert not proxy.rewrite_video_urls_to_mmstate(request_data, rewrites, "formal-request")
    assert [item["type"] for item in request_data["messages"][0]["content"]] == [
        "video_url",
        "video_url",
    ]


@pytest.mark.asyncio
async def test_forward_path_does_not_reach_pd_after_strict_rewrite_failure(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_USE_PREFILL_READY_MMSTATE", "1")
    monkeypatch.setenv("VLLM_PREFILL_READY_MMSTATE_STRICT", "1")

    async def fake_fanout(*args, **kwargs):
        return []

    async def fail_maybe_prefill(*args, **kwargs):
        raise AssertionError("PD path should not be reached")

    monkeypatch.setattr(proxy, "fanout_encoder_primer", fake_fanout)
    monkeypatch.setattr(proxy, "maybe_prefill", fail_maybe_prefill)

    with pytest.raises(HTTPException) as exc_info:
        await proxy.forward_non_stream(
            request_with_videos(1),
            "formal-request",
            ["http://encoder"],
            None,
            "http://pd",
        )

    assert exc_info.value.status_code == 502


def test_performance_ablation_configs_keep_compare_disabled():
    assert configs.mode_env(correctness_mode=False)["VLLM_DEEP_TRACE"] == "0"
    assert configs.mode_env(correctness_mode=False)["VLLM_PREFILL_READY_STATE_COMPARE"] == "0"
    cfgs = configs.ablation_configs()
    assert cfgs["A0"].env["VLLM_USE_PREFILL_READY_MMSTATE"] == "0"
    assert cfgs["A0"].env["VLLM_PREFILL_READY_MMSTATE_STRICT"] == "0"
    for config_id in ("A1", "A2", "A3", "A4", "A5"):
        assert cfgs[config_id].env["VLLM_USE_PREFILL_READY_MMSTATE"] == "1"
        assert cfgs[config_id].env["VLLM_PREFILL_READY_MMSTATE_STRICT"] == "1"
    assert "VLLM_PREFILL_READY_MMSTATE_STRICT" in configs.CONTROLLED_ENV_VARS

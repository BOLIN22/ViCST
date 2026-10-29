# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from vllm import envs
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsReader,
)
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
    VideoChunkSchedule,
)
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.deep_trace import (
    deep_trace,
    get_active_phase_snapshot,
    get_deep_trace_event_prefix_from_role,
    get_deep_trace_worker_role_from_config,
)
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)


@dataclass
class VideoChunkContinuation:
    req_id: str
    mm_input_id: int
    next_chunk_idx: int
    num_chunks: int
    is_final: bool = False
    images_admitted_at_current_yield: int = 0
    max_images_per_yield: int = 0
    last_yield_chunk_idx: int = -1
    continuation_ready_ts: float | None = None
    image_tokens_admitted_at_current_yield: int = 0
    image_token_budget_closed: bool = False


class Scheduler(SchedulerInterface):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.deep_trace_worker_role = get_deep_trace_worker_role_from_config(
            vllm_config, "encoder"
        )
        self.deep_trace_event_prefix = get_deep_trace_event_prefix_from_role(
            self.deep_trace_worker_role
        )
        self.deep_trace_scheduler_queue_start_ts: dict[str, float] = {}
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self.observability_config = vllm_config.observability_config
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )
        self.prev_step_scheduled_req_ids: set[str] = set()

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens
            else self.scheduler_config.max_num_batched_tokens
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        if self.vllm_config.kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.log_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = (
                self.vllm_config.kv_transfer_config.kv_load_failure_policy
            )
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Encoder-related.
        # Calculate encoder cache size if applicable
        self.supports_mm_inputs = mm_registry.supports_multimodal_inputs(
            vllm_config.model_config
        )
        self.mm_budget = mm_budget = (
            MultiModalBudget(vllm_config, mm_registry)
            if self.supports_mm_inputs
            else None
        )

        # NOTE: Text-only encoder-decoder models are implemented as
        # multi-modal models for convenience
        # Example: https://github.com/vllm-project/bart-plugin
        if self.is_encoder_decoder:
            assert mm_budget and len(mm_budget.mm_max_toks_per_item) <= 1, (
                "Encoder-decoder models are expected to implement the "
                "multimodal interface with at most one modality."
            )

        self.max_num_encoder_input_tokens = (
            mm_budget.encoder_compute_budget if mm_budget else 0
        )
        encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
        self.encoder_cache_manager = (
            EncoderDecoderCacheManager(cache_size=encoder_cache_size)
            if self.is_encoder_decoder
            else EncoderCacheManager(cache_size=encoder_cache_size)
        )
        self.video_chunk_continuations: dict[
            tuple[str, int], VideoChunkContinuation
        ] = {}
        self._video_chunk_image_first_policy_logged = False
        self._video_chunk_token_budget_policy_logged = False

        speculative_config = vllm_config.speculative_config
        self.use_eagle = False
        self.num_spec_tokens = self.num_lookahead_tokens = 0
        if speculative_config:
            self.num_spec_tokens = speculative_config.num_speculative_tokens
            if speculative_config.use_eagle():
                self.use_eagle = True
                self.num_lookahead_tokens = self.num_spec_tokens
            if speculative_config.uses_draft_model():
                self.num_lookahead_tokens = self.num_spec_tokens

        # Create the KV cache manager.
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=self.use_eagle,
            log_stats=self.log_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
            hash_block_size=self.block_size,
            metrics_collector=self.kv_metrics_collector,
        )
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.use_v2_model_runner = envs.VLLM_USE_V2_MODEL_RUNNER

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )
        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        if self.vllm_config.model_config.enable_return_routed_experts:
            assert self.dcp_world_size == 1 and self.pcp_world_size == 1, (
                "enable_return_routed_experts does not support context parallelism "
                "(dcp_world_size > 1 or pcp_world_size > 1)"
            )

            self.routed_experts_reader = RoutedExpertsReader.create()

            assert len(kv_cache_config.kv_cache_groups) > 0, (
                "enable_return_routed_experts requires at least one kv cache group"
            )
            self.max_num_kv_tokens = (
                kv_cache_config.num_blocks // len(kv_cache_config.kv_cache_groups) + 1
            ) * self.block_size

            self.routed_experts_reader.attach_buffer(
                max_num_kv_tokens=self.max_num_kv_tokens,
                vllm_config=self.vllm_config,
            )

        self._pause_state: PauseState = PauseState.UNPAUSED

    def _video_chunk_yield_enabled(self) -> bool:
        ec_config = self.vllm_config.ec_transfer_config
        policy = envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY
        max_images_per_yield = envs.VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD
        policy_enabled = (policy == "none" and max_images_per_yield == 0) or (
            policy == "image_first" and max_images_per_yield > 0
        ) or policy == "image_token_budget"
        return (
            ec_config is not None
            and ec_config.is_ec_producer
            and envs.VLLM_EPD_VIDEO_CHUNK_ENABLE
            and envs.VLLM_EPD_VIDEO_CHUNK_MODE == "post_processor_visual_encoder"
            and envs.VLLM_EPD_VIDEO_CHUNK_YIELD
            and policy_enabled
        )

    def _video_chunk_image_first_enabled(self) -> bool:
        enabled = (
            self._video_chunk_yield_enabled()
            and envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY == "image_first"
            and envs.VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD > 0
        )
        if enabled and not self._video_chunk_image_first_policy_logged:
            logger.info(
                "video_chunk_image_first_policy_enabled "
                "max_images_per_yield=%s",
                envs.VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD,
            )
            self._video_chunk_image_first_policy_logged = True
        return enabled

    def _video_chunk_token_budget_enabled(self) -> bool:
        enabled = (
            self._video_chunk_yield_enabled()
            and envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY == "image_token_budget"
        )
        if enabled and not self._video_chunk_token_budget_policy_logged:
            logger.info(
                "video_chunk_token_budget_policy_enabled "
                "budget_tokens=%s video_continuation_max_wait_ms=%s",
                envs.VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET,
                envs.VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS,
            )
            self._video_chunk_token_budget_policy_logged = True
        return enabled

    def _video_chunk_no_admission_enabled(self) -> bool:
        return (
            self._video_chunk_yield_enabled()
            and envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY == "none"
            and envs.VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD == 0
        )

    @staticmethod
    def _trace_image_admission_enabled() -> bool:
        return (
            envs.VLLM_EPD_TRACE_IMAGE_ADMISSION
            or envs.VLLM_EPD_TRACE_PHASE_MARKER
        )

    @staticmethod
    def _is_image_only_encoder_request_any_status(request: Request) -> bool:
        if not request.has_encoder_inputs or not request.mm_features:
            return False
        modalities = {feature.modality for feature in request.mm_features}
        return bool(modalities) and modalities <= {"image"}

    @classmethod
    def _is_image_only_encoder_request(cls, request: Request) -> bool:
        if request.status != RequestStatus.WAITING:
            return False
        return cls._is_image_only_encoder_request_any_status(request)

    def _a5_pending_encoder_input_ids(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> list[int]:
        """Inspect encoder work without changing cache references or allocation.

        A video feature on an already-encoded request is not fresh video work.
        Match the scheduler's encoder-placeholder overlap, including EAGLE's
        one-token shift, before applying A5's singleton bootstrap fence.
        """
        if num_new_tokens <= 0 or not request.has_encoder_inputs:
            return []
        cached_ids = self.encoder_cache_manager.get_cached_input_ids(request)
        scheduled_end = num_computed_tokens + num_new_tokens + int(self.use_eagle)
        pending: list[int] = []
        for i, feature in enumerate(request.mm_features):
            position = feature.mm_position
            if position.offset >= scheduled_end:
                break
            if position.offset + position.length <= num_computed_tokens:
                continue
            if (request.request_id, i) in self.video_chunk_continuations:
                continue
            if i in cached_ids:
                continue
            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                feature.identifier
            ):
                continue
            pending.append(i)
        return pending

    def _a5_fresh_video_defer_reason(
        self,
        request: Request,
        pending_input_ids: list[int],
        active_continuation: bool,
        bootstrap_slot_selected: bool,
        other_encoder_input_selected: bool,
    ) -> str | None:
        fresh_video = any(
            request.mm_features[i].modality == "video" for i in pending_input_ids
        )
        if fresh_video:
            if active_continuation:
                return "active_continuation"
            if bootstrap_slot_selected:
                return "bootstrap_slot_already_selected"
            if other_encoder_input_selected:
                return "other_encoder_input_already_selected"
        elif bootstrap_slot_selected and pending_input_ids:
            return "bootstrap_slot_already_selected"
        return None

    @staticmethod
    def _a5_singleton_encoder_token_limit(
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        pending_input_ids: list[int],
        shift_computed_tokens: int,
    ) -> int:
        """Stop before the next input when a video shares one request with media.

        This lets earlier ordinary items progress without admitting a video in
        the same encoder batch, or isolates a first video for bootstrap.
        """
        if len(pending_input_ids) < 2 or not any(
            request.mm_features[i].modality == "video" for i in pending_input_ids
        ):
            return num_new_tokens
        first = request.mm_features[pending_input_ids[0]]
        if first.modality == "video":
            next_input = request.mm_features[pending_input_ids[1]]
        else:
            next_input = next(
                request.mm_features[i]
                for i in pending_input_ids[1:]
                if request.mm_features[i].modality == "video"
            )
        if next_input.mm_position.offset < (
            first.mm_position.offset + first.mm_position.length
        ):
            raise ValueError(
                "A5 singleton video bootstrap cannot isolate overlapping "
                "encoder inputs in one request"
            )
        return min(
            num_new_tokens,
            max(
                0,
                next_input.mm_position.offset
                - num_computed_tokens
                - shift_computed_tokens,
            ),
        )

    def _a5_limit_own_continuation_before_fresh_video(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        pending_input_ids: list[int],
    ) -> int:
        """Keep a request's current chunk runnable ahead of its next video."""
        own_continuations = [
            request.mm_features[i].mm_position
            for req_id, i in self.video_chunk_continuations
            if req_id == request.request_id
        ]
        fresh_video_ids = [
            i for i in pending_input_ids
            if request.mm_features[i].modality == "video"
        ]
        if not own_continuations or not fresh_video_ids:
            return num_new_tokens
        first_fresh_start = min(
            request.mm_features[i].mm_position.offset for i in fresh_video_ids
        )
        if any(
            position.offset + position.length > first_fresh_start
            for position in own_continuations
        ):
            raise ValueError(
                "A5 cannot isolate a video continuation from an overlapping "
                "fresh video in the same request"
            )
        return min(
            num_new_tokens,
            max(0, first_fresh_start - num_computed_tokens - int(self.use_eagle)),
        )

    @staticmethod
    def _log_a5_fresh_video_defer(request_id: str, reason: str) -> None:
        logger.info(
            "video_chunk_fresh_video_defer request_id=%s reason=%s",
            request_id,
            reason,
        )

    def _waiting_image_request_ids(self, excluded_req_ids: set[str]) -> list[str]:
        return [
            request.request_id
            for request in self.waiting
            if request.request_id not in excluded_req_ids
            and self._is_image_only_encoder_request(request)
        ]

    def _find_waiting_image_request(self) -> Request | None:
        candidate = None
        for request in self.waiting:
            if self._is_image_only_encoder_request(request):
                candidate = request
                break
        logger.info(
            "video_chunk_waiting_image_scan num_waiting=%s "
            "image_candidate_found=%s candidate_req_id=%s",
            len(self.waiting),
            candidate is not None,
            candidate.request_id if candidate is not None else None,
        )
        return candidate

    def _maybe_defer_video_continuation_for_image(
        self, request: Request
    ) -> tuple[Request | None, VideoChunkContinuation | None]:
        if not self.video_chunk_continuations:
            return None, None
        if envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY != "image_first":
            return None, None
        if not self._video_chunk_image_first_enabled():
            logger.info("video_chunk_image_admit_skip reason=policy_disabled")
            return None, None
        if len(self.running) >= self.max_num_running_reqs:
            logger.info("video_chunk_image_admit_skip reason=max_running_reached")
            return None, None

        for key, continuation in self.video_chunk_continuations.items():
            if key[0] != request.request_id or continuation.next_chunk_idx == 0:
                continue
            if continuation.is_final:
                continue
            if (
                continuation.images_admitted_at_current_yield
                >= continuation.max_images_per_yield
            ):
                logger.info("video_chunk_image_admit_skip reason=max_images_reached")
                return None, None

            image_request = self._find_waiting_image_request()
            if image_request is None:
                reason = "no_waiting_image" if len(self.waiting) == 0 else "not_image"
                logger.info("video_chunk_image_admit_skip reason=%s", reason)
                return None, None

            if self.policy != SchedulingPolicy.FCFS:
                logger.info(
                    "video_chunk_image_admit_skip reason=policy_disabled "
                    "scheduler_policy=%s",
                    self.policy.value,
                )
                return None, None

            if self.waiting.peek_request() is not image_request:
                self.waiting.remove_request(image_request)
                self.waiting.prepend_request(image_request)

            return image_request, continuation

        return None, None

    def _image_request_visual_token_cost(self, request: Request) -> int | None:
        if not self._is_image_only_encoder_request(request):
            return None
        cost = 0
        for input_id, feature in enumerate(request.mm_features):
            if feature.modality != "image":
                return None
            try:
                cost += request.get_num_encoder_embeds(input_id)
            except (AssertionError, IndexError, TypeError, AttributeError):
                return None
        return cost

    def _image_request_modality(self, request: Request | None) -> str:
        if request is None or not request.mm_features:
            return "none"
        modalities = sorted({feature.modality for feature in request.mm_features})
        if len(modalities) == 1:
            return modalities[0]
        return "+".join(modalities)

    def _log_image_token_budget_candidate(
        self,
        *,
        request: Request | None,
        estimated_visual_tokens: int | None,
        token_budget: int,
        remaining_before: int,
        remaining_after: int,
        admitted: bool,
        reason: str,
        continuation: VideoChunkContinuation | None,
    ) -> None:
        logger.info(
            "image_token_budget_admission_candidate request_id=%s "
            "modality=%s image_only=%s estimated_visual_tokens=%s "
            "token_budget=%s remaining_before=%s admitted=%s "
            "remaining_after=%s reason=%s video_req_id=%s "
            "chunk_idx=%s next_chunk_idx=%s num_chunks=%s "
            "continuation_boundary=%s continuation_closed=%s",
            request.request_id if request is not None else None,
            self._image_request_modality(request),
            (
                self._is_image_only_encoder_request_any_status(request)
                if request is not None
                else False
            ),
            estimated_visual_tokens,
            token_budget,
            remaining_before,
            str(admitted).lower(),
            remaining_after,
            reason,
            continuation.req_id if continuation is not None else None,
            (
                continuation.last_yield_chunk_idx
                if continuation is not None
                else None
            ),
            continuation.next_chunk_idx if continuation is not None else None,
            continuation.num_chunks if continuation is not None else None,
            str(continuation is not None).lower(),
            (
                str(continuation.image_token_budget_closed).lower()
                if continuation is not None
                else None
            ),
        )

    @staticmethod
    def _log_image_token_budget_summary(
        *,
        token_budget: int,
        considered_count: int,
        admitted_count: int,
        rejected_count: int,
        admitted_visual_tokens: int,
        remaining_budget: int,
        continuation: VideoChunkContinuation | None,
    ) -> None:
        logger.info(
            "image_token_budget_admission_summary policy=%s token_budget=%s "
            "considered_count=%s admitted_count=%s rejected_count=%s "
            "admitted_visual_tokens=%s remaining_budget=%s "
            "video_req_id=%s chunk_idx=%s next_chunk_idx=%s num_chunks=%s "
            "continuation_boundary=%s continuation_closed=%s",
            envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY,
            token_budget,
            considered_count,
            admitted_count,
            rejected_count,
            admitted_visual_tokens,
            remaining_budget,
            continuation.req_id if continuation is not None else None,
            (
                continuation.last_yield_chunk_idx
                if continuation is not None
                else None
            ),
            continuation.next_chunk_idx if continuation is not None else None,
            continuation.num_chunks if continuation is not None else None,
            str(continuation is not None).lower(),
            (
                str(continuation.image_token_budget_closed).lower()
                if continuation is not None
                else None
            ),
        )

    def _maybe_defer_video_continuation_for_image_token_budget(
        self, request: Request
    ) -> tuple[list[tuple[Request, int]], VideoChunkContinuation | None, list[str]]:
        if not self.video_chunk_continuations:
            return [], None, []
        if envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY != "image_token_budget":
            return [], None, []
        if not self._video_chunk_token_budget_enabled():
            logger.info("video_chunk_image_budget_skip reason=policy_disabled")
            return [], None, []
        if len(self.running) >= self.max_num_running_reqs:
            logger.info("video_chunk_image_budget_skip reason=max_running_reached")
            return [], None, []

        for key, continuation in self.video_chunk_continuations.items():
            if key[0] != request.request_id or continuation.next_chunk_idx == 0:
                continue
            if continuation.is_final:
                continue
            if continuation.image_token_budget_closed:
                return [], continuation, self._waiting_image_request_ids(set())

            threshold_ms = envs.VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS
            if threshold_ms > 0 and continuation.continuation_ready_ts is not None:
                wait_ms = (
                    time.perf_counter() - continuation.continuation_ready_ts
                ) * 1000
                if wait_ms > threshold_ms:
                    continuation.image_token_budget_closed = True
                    logger.info(
                        "video_chunk_video_wait_guard video_req_id=%s wait_ms=%s "
                        "threshold_ms=%s",
                        continuation.req_id,
                        wait_ms,
                        threshold_ms,
                    )
                    logger.info(
                        "video_chunk_image_budget_skip reason=video_wait_guard"
                    )
                    return [], continuation, self._waiting_image_request_ids(set())

            if self.policy != SchedulingPolicy.FCFS:
                logger.info(
                    "video_chunk_image_budget_skip reason=policy_disabled "
                    "scheduler_policy=%s",
                    self.policy.value,
                )
                return [], None, []

            budget_tokens = envs.VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET
            used_tokens = continuation.image_tokens_admitted_at_current_yield
            selected: list[tuple[Request, int]] = []
            found_image = False
            max_to_select = self.max_num_running_reqs - len(self.running)
            defer_log_reason: str | None = None
            trace_image_admission = self._trace_image_admission_enabled()
            admission_considered_count = 0
            admission_admitted_count = 0
            admission_rejected_count = 0
            admission_admitted_visual_tokens = 0

            for image_request in self.waiting:
                if not self._is_image_only_encoder_request(image_request):
                    if trace_image_admission:
                        admission_considered_count += 1
                        admission_rejected_count += 1
                        remaining_budget = budget_tokens - used_tokens
                        self._log_image_token_budget_candidate(
                            request=image_request,
                            estimated_visual_tokens=None,
                            token_budget=budget_tokens,
                            remaining_before=remaining_budget,
                            remaining_after=remaining_budget,
                            admitted=False,
                            reason="not_image",
                            continuation=continuation,
                        )
                    continue
                found_image = True
                candidate_cost = self._image_request_visual_token_cost(
                    image_request
                )
                logger.info(
                    "video_chunk_image_budget_scan num_waiting=%s "
                    "budget_tokens=%s used_tokens=%s candidate_req_id=%s "
                    "candidate_cost=%s",
                    len(self.waiting),
                    budget_tokens,
                    used_tokens,
                    image_request.request_id,
                    candidate_cost,
                )
                if trace_image_admission:
                    admission_considered_count += 1
                    remaining_before = budget_tokens - used_tokens
                if candidate_cost is None:
                    continuation.image_token_budget_closed = True
                    if trace_image_admission:
                        admission_rejected_count += 1
                        self._log_image_token_budget_candidate(
                            request=image_request,
                            estimated_visual_tokens=None,
                            token_budget=budget_tokens,
                            remaining_before=remaining_before,
                            remaining_after=remaining_before,
                            admitted=False,
                            reason="unsupported_cost",
                            continuation=continuation,
                        )
                        self._log_image_token_budget_summary(
                            token_budget=budget_tokens,
                            considered_count=admission_considered_count,
                            admitted_count=admission_admitted_count,
                            rejected_count=admission_rejected_count,
                            admitted_visual_tokens=admission_admitted_visual_tokens,
                            remaining_budget=budget_tokens - used_tokens,
                            continuation=continuation,
                        )
                    logger.info(
                        "video_chunk_image_budget_skip reason=unsupported_cost"
                    )
                    return [], continuation, self._waiting_image_request_ids(set())

                if used_tokens + candidate_cost <= budget_tokens:
                    selected.append((image_request, candidate_cost))
                    used_tokens += candidate_cost
                    if trace_image_admission:
                        admission_admitted_count += 1
                        admission_admitted_visual_tokens += candidate_cost
                        self._log_image_token_budget_candidate(
                            request=image_request,
                            estimated_visual_tokens=candidate_cost,
                            token_budget=budget_tokens,
                            remaining_before=remaining_before,
                            remaining_after=budget_tokens - used_tokens,
                            admitted=True,
                            reason="admitted",
                            continuation=continuation,
                        )
                elif not selected and used_tokens == 0:
                    selected.append((image_request, candidate_cost))
                    used_tokens += candidate_cost
                    continuation.image_token_budget_closed = True
                    defer_log_reason = "budget_exhausted"
                    if trace_image_admission:
                        admission_admitted_count += 1
                        admission_admitted_visual_tokens += candidate_cost
                        self._log_image_token_budget_candidate(
                            request=image_request,
                            estimated_visual_tokens=candidate_cost,
                            token_budget=budget_tokens,
                            remaining_before=remaining_before,
                            remaining_after=budget_tokens - used_tokens,
                            admitted=True,
                            reason="first_image_exceeds_budget",
                            continuation=continuation,
                        )
                    logger.info(
                        "video_chunk_image_budget_skip "
                        "reason=first_image_exceeds_budget"
                    )
                    break
                else:
                    continuation.image_token_budget_closed = True
                    defer_log_reason = "budget_exhausted"
                    if trace_image_admission:
                        admission_rejected_count += 1
                        self._log_image_token_budget_candidate(
                            request=image_request,
                            estimated_visual_tokens=candidate_cost,
                            token_budget=budget_tokens,
                            remaining_before=remaining_before,
                            remaining_after=remaining_before,
                            admitted=False,
                            reason="over_budget",
                            continuation=continuation,
                        )
                    logger.info(
                        "video_chunk_image_budget_skip reason=budget_exhausted"
                    )
                    break

                if len(selected) >= max_to_select:
                    break

            if not found_image:
                continuation.image_token_budget_closed = True
                if trace_image_admission:
                    if len(self.waiting) == 0:
                        self._log_image_token_budget_candidate(
                            request=None,
                            estimated_visual_tokens=None,
                            token_budget=budget_tokens,
                            remaining_before=budget_tokens - used_tokens,
                            remaining_after=budget_tokens - used_tokens,
                            admitted=False,
                            reason="queue_empty",
                            continuation=continuation,
                        )
                    self._log_image_token_budget_summary(
                        token_budget=budget_tokens,
                        considered_count=admission_considered_count,
                        admitted_count=admission_admitted_count,
                        rejected_count=admission_rejected_count,
                        admitted_visual_tokens=admission_admitted_visual_tokens,
                        remaining_budget=budget_tokens - used_tokens,
                        continuation=continuation,
                    )
                logger.info("video_chunk_image_budget_skip reason=no_waiting_image")
                return [], continuation, []

            if not selected:
                deferred_req_ids = self._waiting_image_request_ids(set())
                if defer_log_reason is not None:
                    for deferred_req_id in deferred_req_ids:
                        logger.info(
                            "video_chunk_image_budget_defer "
                            "reason=%s video_req_id=%s image_req_id=%s "
                            "chunk_idx=%s used_tokens=%s budget_tokens=%s",
                            defer_log_reason,
                            continuation.req_id,
                            deferred_req_id,
                            continuation.last_yield_chunk_idx,
                            used_tokens,
                            budget_tokens,
                        )
                if trace_image_admission:
                    self._log_image_token_budget_summary(
                        token_budget=budget_tokens,
                        considered_count=admission_considered_count,
                        admitted_count=admission_admitted_count,
                        rejected_count=admission_rejected_count,
                        admitted_visual_tokens=admission_admitted_visual_tokens,
                        remaining_budget=budget_tokens - used_tokens,
                        continuation=continuation,
                    )
                return [], continuation, deferred_req_ids

            selected_req_ids = {req.request_id for req, _ in selected}
            deferred_req_ids = self._waiting_image_request_ids(selected_req_ids)
            if defer_log_reason is not None:
                for deferred_req_id in deferred_req_ids:
                    logger.info(
                        "video_chunk_image_budget_defer "
                        "reason=%s video_req_id=%s image_req_id=%s "
                        "chunk_idx=%s used_tokens=%s "
                        "budget_tokens=%s",
                        defer_log_reason,
                        continuation.req_id,
                        deferred_req_id,
                        continuation.last_yield_chunk_idx,
                        used_tokens,
                        budget_tokens,
                    )
            if trace_image_admission:
                self._log_image_token_budget_summary(
                    token_budget=budget_tokens,
                    considered_count=admission_considered_count,
                    admitted_count=admission_admitted_count,
                    rejected_count=admission_rejected_count,
                    admitted_visual_tokens=admission_admitted_visual_tokens,
                    remaining_budget=budget_tokens - used_tokens,
                    continuation=continuation,
                )
            selected_requests = [req for req, _ in selected]
            for image_request in selected_requests:
                self.waiting.remove_request(image_request)
            for image_request in reversed(selected_requests):
                self.waiting.prepend_request(image_request)
            return selected, continuation, deferred_req_ids

        return [], None, []

    @staticmethod
    def _feature_tensor(feature: Any, key: str) -> Any:
        data = getattr(feature, "data", None)
        if data is None or key not in data:
            return None
        elem = data[key]
        return getattr(elem, "data", elem)

    def _maybe_init_video_chunk_continuation(
        self, request: Request, mm_input_id: int
    ) -> VideoChunkContinuation | None:
        if not self._video_chunk_yield_enabled():
            return None
        key = (request.request_id, mm_input_id)
        if key in self.video_chunk_continuations:
            return self.video_chunk_continuations[key]

        feature = request.mm_features[mm_input_id]
        if (
            feature.modality != "video"
            or feature.data is None
            or request.lora_request is not None
        ):
            return None
        if (
            "pixel_values_videos" not in feature.data
            or "video_grid_thw" not in feature.data
            or "video_embeds" in feature.data
        ):
            return None
        video_grid_thw = self._feature_tensor(feature, "video_grid_thw")
        if (
            video_grid_thw is None
            or getattr(video_grid_thw, "ndim", None) != 2
            or video_grid_thw.shape[0] != 1
            or video_grid_thw.shape[-1] != 3
        ):
            return None
        t = int(video_grid_thw.tolist()[0][0])
        expected_size = getattr(getattr(feature, "mm_position", None), "length", None)
        size_decision = envs.get_epd_video_chunk_size_decision(
            t,
            expected_size,
        )
        if size_decision.fallback_reason is not None:
            logger.warning(
                "video_chunk_dynamic_size_fallback req_id=%s mm_input_id=%s "
                "policy=%s fixed_size_t=%s target_visual_tokens=%s T=%s "
                "expected_size=%s reason=%s",
                request.request_id,
                mm_input_id,
                size_decision.policy,
                size_decision.fixed_size_t,
                size_decision.target_visual_tokens,
                size_decision.T,
                size_decision.expected_size,
                size_decision.fallback_reason,
            )
        if size_decision.computed_chunk_size_t <= 0:
            return None
        num_chunks = size_decision.num_chunks
        if num_chunks <= 1:
            logger.info(
                "video_chunk_dynamic_size_no_split request_id=%s "
                "mm_input_id=%s policy=%s fixed_size_t=%s "
                "target_visual_tokens=%s computed_chunk_size_t=%s T=%s "
                "expected_size=%s tokens_per_t=%s num_chunks=%s "
                "reason=whole_video_within_target",
                request.request_id,
                mm_input_id,
                size_decision.policy,
                size_decision.fixed_size_t,
                size_decision.target_visual_tokens,
                size_decision.computed_chunk_size_t,
                size_decision.T,
                size_decision.expected_size,
                size_decision.tokens_per_t,
                size_decision.num_chunks,
            )
            return None

        continuation = VideoChunkContinuation(
            req_id=request.request_id,
            mm_input_id=mm_input_id,
            next_chunk_idx=0,
            num_chunks=num_chunks,
            max_images_per_yield=envs.VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD,
        )
        self.video_chunk_continuations[key] = continuation
        logger.info(
            "video_chunk_dynamic_size_decision req_id=%s mm_input_id=%s "
            "policy=%s fixed_size_t=%s target_visual_tokens=%s "
            "computed_chunk_size_t=%s T=%s expected_size=%s "
            "tokens_per_t=%s num_chunks=%s",
            request.request_id,
            mm_input_id,
            size_decision.policy,
            size_decision.fixed_size_t,
            size_decision.target_visual_tokens,
            size_decision.computed_chunk_size_t,
            size_decision.T,
            size_decision.expected_size,
            size_decision.tokens_per_t,
            size_decision.num_chunks,
        )
        logger.info(
            "video_chunk_yield_enabled request_id=%s mm_input_id=%s "
            "num_chunks=%s policy=%s",
            request.request_id,
            mm_input_id,
            num_chunks,
            envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY,
        )
        return continuation

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        assert num_external_computed_tokens == 0, (
            "External KV connector is not verified yet"
        )
        num_computed_tokens = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # Perform block-aligned splitting at prefill phase, including:
        # * non-resumed requests: num_computed_tokens < num_prompt_tokens + 0
        # * resumed requests: num_computed_tokens < (
        #                       num_prompt_tokens + num_output_tokens
        #                     )
        # NOTE: Use `request.num_tokens - 1` to bypass normal decoding.
        if num_computed_tokens < max(request.num_prompt_tokens, request.num_tokens - 1):
            # To enable block-aligned caching of the Mamba state, `num_new_tokens`
            # must be a multiple of `block_size`.
            # As an exception, if `num_new_tokens` is less than `block_size`, the
            # state is simply not cached, requiring no special handling.
            # Additionally, when Eagle mode is enabled, FullAttn prunes the last
            # matching block. To prevent this from causing a Mamba cache miss, the
            # last chunk must be not smaller than `block_size`.
            block_size = self.cache_config.block_size
            last_cache_position = request.num_tokens - request.num_tokens % block_size
            # eagle prune
            if self.use_eagle:
                last_cache_position = max(last_cache_position - block_size, 0)
            num_computed_tokens_after_sched = num_computed_tokens + num_new_tokens
            if num_computed_tokens_after_sched < last_cache_position:
                # align to block_size
                num_new_tokens = num_new_tokens // block_size * block_size
            elif (
                num_computed_tokens
                < last_cache_position
                < num_computed_tokens_after_sched
            ):
                # force to cache the last chunk
                num_new_tokens = last_cache_position - num_computed_tokens
            else:
                # prefill the last few tokens
                pass
        return num_new_tokens

    def schedule(self) -> SchedulerOutput:
        scheduler_step_start_ts = time.perf_counter()
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        scheduled_video_chunks: dict[str, list[VideoChunkSchedule]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        deep_trace(
            "scheduler_step_begin",
            waiting_queue_size=len(self.waiting),
            running_queue_size=len(self.running),
            token_budget=token_budget,
            encoder_budget=encoder_compute_budget,
        )
        deep_trace(
            f"{self.deep_trace_event_prefix}_scheduler_step_start",
            worker_role=self.deep_trace_worker_role,
            phase="scheduler_step",
            waiting_request_ids=[req.request_id for req in self.waiting],
            running_request_ids=[req.request_id for req in self.running],
            waiting_queue_size=len(self.waiting),
            running_queue_size=len(self.running),
            token_budget=token_budget,
            encoder_budget=encoder_compute_budget,
            elapsed_ms=None,
        )
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # First, schedule the RUNNING requests.
        image_first_admit_req_id: str | None = None
        image_first_video_continuation: VideoChunkContinuation | None = None
        image_first_admitted_this_step = False
        image_token_budget_admit_costs: dict[str, int] = {}
        image_token_budget_remaining_req_ids: set[str] = set()
        image_token_budget_video_continuation: VideoChunkContinuation | None = None
        image_token_budget_boundary_active = False
        image_token_budget_admitted_image_req_ids: set[str] = set()
        image_token_budget_deferred_image_req_ids: set[str] = set()
        image_token_budget_admitted_this_step = False
        video_chunk_no_admission_boundary_active = False
        a5_singleton_bootstrap = self._video_chunk_token_budget_enabled()
        a5_existing_continuation_keys = (
            set(self.video_chunk_continuations) if a5_singleton_bootstrap else set()
        )
        a5_active_continuation = a5_singleton_bootstrap and any(
            not continuation.is_final
            for continuation in self.video_chunk_continuations.values()
        )
        a5_bootstrap_slot_selected = False
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if image_first_admit_req_id is None:
                (
                    image_request,
                    video_continuation,
                ) = self._maybe_defer_video_continuation_for_image(request)
                if image_request is not None and video_continuation is not None:
                    image_first_admit_req_id = image_request.request_id
                    image_first_video_continuation = video_continuation
                    req_index += 1
                    continue

            if not image_token_budget_admit_costs:
                (
                    image_requests,
                    video_continuation,
                    deferred_req_ids,
                ) = self._maybe_defer_video_continuation_for_image_token_budget(
                    request
                )
                if video_continuation is not None:
                    image_token_budget_boundary_active = True
                    image_token_budget_deferred_image_req_ids.update(
                        deferred_req_ids
                    )
                    image_token_budget_video_continuation = video_continuation
                if image_requests and video_continuation is not None:
                    image_token_budget_admit_costs = {
                        image_request.request_id: image_cost
                        for image_request, image_cost in image_requests
                    }
                    image_token_budget_remaining_req_ids = set(
                        image_token_budget_admit_costs
                    )
                    image_token_budget_video_continuation = video_continuation
                    req_index += 1
                    continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = self.scheduler_config.long_prefill_token_threshold
            num_new_tokens = min(num_new_tokens, token_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
            )

            a5_pending_inputs: list[int] = []
            if a5_singleton_bootstrap:
                original_num_new_tokens = num_new_tokens
                a5_pending_inputs = self._a5_pending_encoder_input_ids(
                    request, request.num_computed_tokens, num_new_tokens
                )
                if a5_active_continuation:
                    limited_tokens = self._a5_limit_own_continuation_before_fresh_video(
                        request,
                        request.num_computed_tokens,
                        num_new_tokens,
                        a5_pending_inputs,
                    )
                    if limited_tokens < num_new_tokens:
                        num_new_tokens = limited_tokens
                        a5_pending_inputs = self._a5_pending_encoder_input_ids(
                            request, request.num_computed_tokens, num_new_tokens
                        )
                limited_tokens = self._a5_singleton_encoder_token_limit(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    a5_pending_inputs,
                    int(self.use_eagle),
                )
                if limited_tokens < num_new_tokens:
                    num_new_tokens = limited_tokens
                    a5_pending_inputs = self._a5_pending_encoder_input_ids(
                        request, request.num_computed_tokens, num_new_tokens
                    )
                defer_reason = self._a5_fresh_video_defer_reason(
                    request,
                    a5_pending_inputs,
                    a5_active_continuation,
                    a5_bootstrap_slot_selected,
                    bool(scheduled_encoder_inputs),
                )
                if defer_reason is not None or (
                    original_num_new_tokens > 0 and num_new_tokens == 0
                ):
                    self._log_a5_fresh_video_defer(
                        request.request_id,
                        defer_reason or "singleton_input_boundary",
                    )
                    req_index += 1
                    continue

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            video_chunks_to_schedule: list[VideoChunkSchedule] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                    video_chunks_to_schedule,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=1 if self.use_eagle else 0,
                )

            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )

            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                        self.running.remove(preempted_req)
                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            token_budget += num_scheduled_tokens.pop(preempted_req_id)
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                            req_index -= 1
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                if a5_singleton_bootstrap and any(
                    i in encoder_inputs_to_schedule
                    and request.mm_features[i].modality == "video"
                    for i in a5_pending_inputs
                ):
                    a5_bootstrap_slot_selected = True
                if video_chunks_to_schedule:
                    scheduled_video_chunks[request_id] = video_chunks_to_schedule
                    if self._video_chunk_no_admission_enabled():
                        video_chunk_no_admission_boundary_active = True
                # Allocate the encoder cache.
                for i in encoder_inputs_to_schedule:
                    key = (request_id, i)
                    continuation = self.video_chunk_continuations.get(key)
                    if continuation is None or continuation.next_chunk_idx == 0:
                        self.encoder_cache_manager.allocate(request, i)
                encoder_compute_budget = new_encoder_compute_budget
            if external_load_encoder_input:
                for i in external_load_encoder_input:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)

        # Record the LoRAs in scheduled_running_reqs
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Next, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:
            # Use a temporary RequestQueue to collect requests that need to be
            # skipped and put back at the head of the waiting queue later
            skipped_waiting_requests = create_request_queue(self.policy)

            while self.waiting and token_budget > 0:
                if len(self.running) == self.max_num_running_reqs:
                    break

                request = self.waiting.peek_request()
                request_id = request.request_id

                if (
                    video_chunk_no_admission_boundary_active
                    and self._is_image_only_encoder_request(request)
                ):
                    self.waiting.pop_request()
                    skipped_waiting_requests.prepend_request(request)
                    logger.info(
                        "video_chunk_no_admission_defer image_req_id=%s",
                        request_id,
                    )
                    continue

                if (
                    image_token_budget_boundary_active
                    and self._is_image_only_encoder_request(request)
                    and request_id not in image_token_budget_admit_costs
                ):
                    self.waiting.pop_request()
                    skipped_waiting_requests.prepend_request(request)
                    image_token_budget_deferred_image_req_ids.add(request_id)
                    if image_token_budget_video_continuation is not None:
                        logger.info(
                            "video_chunk_image_budget_defer "
                            "reason=boundary_fence_defer video_req_id=%s "
                            "image_req_id=%s chunk_idx=%s",
                            image_token_budget_video_continuation.req_id,
                            request_id,
                            image_token_budget_video_continuation.last_yield_chunk_idx,
                        )
                    continue

                # KVTransfer: skip request if still waiting for remote kvs.
                if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    is_ready = self._update_waiting_for_remote_kv(request)
                    if is_ready:
                        if request.num_preemptions:
                            # We must be loading for a resumed preemption
                            # rather than a new request.
                            request.status = RequestStatus.PREEMPTED
                        else:
                            request.status = RequestStatus.WAITING
                    else:
                        logger.debug(
                            "%s is still in WAITING_FOR_REMOTE_KVS state.",
                            request_id,
                        )
                        self.waiting.pop_request()
                        skipped_waiting_requests.prepend_request(request)
                        continue

                # Skip request if the structured output request is still waiting
                # for FSM compilation.
                if request.status == RequestStatus.WAITING_FOR_FSM:
                    structured_output_req = request.structured_output_request
                    if structured_output_req and structured_output_req.grammar:
                        request.status = RequestStatus.WAITING
                    else:
                        self.waiting.pop_request()
                        skipped_waiting_requests.prepend_request(request)
                        continue

                # Streaming: skip request if still waiting for next streaming req.
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    assert not request.streaming_queue
                    self.waiting.pop_request()
                    skipped_waiting_requests.prepend_request(request)
                    continue

                # Check that adding the request still respects the max_loras
                # constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    self.waiting.pop_request()
                    skipped_waiting_requests.prepend_request(request)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    # Get locally-cached tokens.
                    new_computed_blocks, num_new_local_computed_tokens = (
                        self.kv_cache_manager.get_computed_blocks(request)
                    )

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, num_new_local_computed_tokens
                            )
                        )

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            self.waiting.pop_request()
                            skipped_waiting_requests.prepend_request(request)
                            continue

                        request.num_external_computed_tokens = ext_tokens
                        num_external_computed_tokens = ext_tokens

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                video_chunks_to_schedule = []
                new_encoder_compute_budget = encoder_compute_budget

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                else:
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, token_budget)
                    assert num_new_tokens > 0

                    a5_pending_inputs: list[int] = []
                    if a5_singleton_bootstrap:
                        a5_pending_inputs = self._a5_pending_encoder_input_ids(
                            request, num_computed_tokens, num_new_tokens
                        )
                        if a5_active_continuation:
                            limited_tokens = (
                                self._a5_limit_own_continuation_before_fresh_video(
                                    request,
                                    num_computed_tokens,
                                    num_new_tokens,
                                    a5_pending_inputs,
                                )
                            )
                            if limited_tokens < num_new_tokens:
                                num_new_tokens = limited_tokens
                                a5_pending_inputs = self._a5_pending_encoder_input_ids(
                                    request, num_computed_tokens, num_new_tokens
                                )
                        limited_tokens = self._a5_singleton_encoder_token_limit(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            a5_pending_inputs,
                            int(self.use_eagle),
                        )
                        if limited_tokens < num_new_tokens:
                            num_new_tokens = limited_tokens
                            a5_pending_inputs = self._a5_pending_encoder_input_ids(
                                request, num_computed_tokens, num_new_tokens
                            )
                        defer_reason = self._a5_fresh_video_defer_reason(
                            request,
                            a5_pending_inputs,
                            a5_active_continuation,
                            a5_bootstrap_slot_selected,
                            bool(scheduled_encoder_inputs),
                        )
                        if defer_reason is not None or num_new_tokens == 0:
                            self._log_a5_fresh_video_defer(
                                request_id,
                                defer_reason or "singleton_input_boundary",
                            )
                            self.waiting.pop_request()
                            skipped_waiting_requests.prepend_request(request)
                            continue

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                            video_chunks_to_schedule,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=1 if self.use_eagle else 0,
                        )
                        if num_new_tokens == 0:
                            # The request cannot be scheduled.
                            break

                if self.need_mamba_block_aligned_split:
                    num_new_tokens = self._mamba_block_aligned_split(
                        request,
                        num_new_tokens,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                    )
                    if num_new_tokens == 0:
                        break

                # Handles an edge case when P/D Disaggregation
                # is used with Spec Decoding where an
                # extra block gets allocated which
                # creates a mismatch between the number
                # of local and remote blocks.
                effective_lookahead_tokens = (
                    0 if request.num_computed_tokens == 0 else self.num_lookahead_tokens
                )

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    num_encoder_tokens=num_encoder_tokens,
                )

                if new_blocks is None:
                    # The request cannot be scheduled.

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request_id),
                        num_external_computed_tokens,
                    )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                    ):
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=request.num_preemptions > 0,
                        )

                # Request was already popped from self.waiting
                # unless it was re-added above due to new_blocks being None.
                request = self.waiting.pop_request()
                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    skipped_waiting_requests.prepend_request(request)
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    continue

                self.running.append(request)
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                if (
                    image_first_admit_req_id == request_id
                    and image_first_video_continuation is not None
                ):
                    image_first_admitted_this_step = True
                    image_first_video_continuation.images_admitted_at_current_yield += (
                        1
                    )
                    logger.info(
                        "video_chunk_image_admit video_req_id=%s image_req_id=%s "
                        "chunk_idx=%s admitted_count=%s max_images_per_yield=%s",
                        image_first_video_continuation.req_id,
                        request_id,
                        image_first_video_continuation.last_yield_chunk_idx,
                        image_first_video_continuation.images_admitted_at_current_yield,
                        image_first_video_continuation.max_images_per_yield,
                    )
                if (
                    request_id in image_token_budget_admit_costs
                    and image_token_budget_video_continuation is not None
                ):
                    image_token_budget_admitted_this_step = True
                    image_token_budget_admitted_image_req_ids.add(request_id)
                    image_cost = image_token_budget_admit_costs[request_id]
                    continuation = image_token_budget_video_continuation
                    continuation.image_tokens_admitted_at_current_yield += image_cost
                    image_token_budget_remaining_req_ids.discard(request_id)
                    logger.info(
                        "video_chunk_image_budget_admit video_req_id=%s "
                        "image_req_id=%s chunk_idx=%s image_cost=%s "
                        "used_tokens=%s budget_tokens=%s",
                        continuation.req_id,
                        request_id,
                        continuation.last_yield_chunk_idx,
                        image_cost,
                        continuation.image_tokens_admitted_at_current_yield,
                        envs.VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET,
                    )
                # Count the number of prefix cached tokens.
                if request.num_cached_tokens < 0:
                    request.num_cached_tokens = num_computed_tokens
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    if a5_singleton_bootstrap and any(
                        i in encoder_inputs_to_schedule
                        and request.mm_features[i].modality == "video"
                        for i in a5_pending_inputs
                    ):
                        a5_bootstrap_slot_selected = True
                    if video_chunks_to_schedule:
                        scheduled_video_chunks[request_id] = video_chunks_to_schedule
                        if self._video_chunk_no_admission_enabled():
                            video_chunk_no_admission_boundary_active = True
                    # Allocate the encoder cache.
                    for i in encoder_inputs_to_schedule:
                        key = (request_id, i)
                        continuation = self.video_chunk_continuations.get(key)
                        if continuation is None or continuation.next_chunk_idx == 0:
                            self.encoder_cache_manager.allocate(request, i)
                    encoder_compute_budget = new_encoder_compute_budget
                # Allocate for external load encoder cache
                if external_load_encoder_input:
                    for i in external_load_encoder_input:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)
                if image_first_admitted_this_step:
                    break
                if (
                    image_token_budget_admitted_this_step
                    and not image_token_budget_remaining_req_ids
                ):
                    break

            # Put back any skipped requests at the head of the waiting queue
            if skipped_waiting_requests:
                self.waiting.prepend_requests(skipped_waiting_requests)

        if a5_singleton_bootstrap:
            fresh_video_inputs = [
                (req_id, i)
                for req_id, input_ids in scheduled_encoder_inputs.items()
                for i in input_ids
                if self.requests[req_id].mm_features[i].modality == "video"
                and (req_id, i) not in a5_existing_continuation_keys
            ]
            assert len(fresh_video_inputs) <= 1, (
                "A5 cannot schedule multiple fresh video encoder inputs"
            )
            assert not fresh_video_inputs or not a5_active_continuation, (
                "A5 cannot schedule fresh video with an active continuation"
            )
            if a5_bootstrap_slot_selected or fresh_video_inputs:
                assert sum(
                    len(input_ids) for input_ids in scheduled_encoder_inputs.values()
                ) == 1, "A5 fresh-video bootstrap requires one encoder input"

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Get the longest common prefix among all requests in the running queue.
        # This can be potentially used for cascade attention.
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        with record_function_or_nullcontext("schedule: get_num_common_prefix_blocks"):
            if self.running:
                any_request_id = self.running[0].request_id
                num_common_prefix_blocks = (
                    self.kv_cache_manager.get_num_common_prefix_blocks(any_request_id)
                )

        # Construct the scheduler output.
        if self.use_v2_model_runner:
            scheduled_new_reqs = scheduled_new_reqs + scheduled_resumed_reqs
            scheduled_resumed_reqs = []
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req._all_token_ids,
                )
                for req in scheduled_new_reqs
            ]
        else:
            new_reqs_data = [
                NewRequestData.from_request(
                    req, req_to_new_blocks[req.request_id].get_block_ids()
                )
                for req in scheduled_new_reqs
            ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                scheduled_resumed_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Record the request ids that were scheduled in this step.
        self.prev_step_scheduled_req_ids.clear()
        self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None)
            if self.needs_kv_cache_zeroing
            else None
        )

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            scheduled_video_chunks=scheduled_video_chunks,
            num_common_prefix_blocks=num_common_prefix_blocks,
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            new_block_ids_to_zero=new_block_ids_to_zero,
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta: KVConnectorMetadata = self.connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.kv_connector_metadata = meta

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        if image_token_budget_boundary_active:
            image_token_budget_final_scheduled_req_ids: set[str] = set()
            for req_id in scheduled_encoder_inputs:
                request = self.requests.get(req_id)
                if (
                    request is not None
                    and self._is_image_only_encoder_request_any_status(request)
                ):
                    image_token_budget_final_scheduled_req_ids.add(req_id)
            logger.info(
                "video_chunk_budget_admitted_ids video_req_id=%s chunk_idx=%s "
                "admitted_image_req_ids=%s",
                image_token_budget_video_continuation.req_id
                if image_token_budget_video_continuation is not None
                else None,
                image_token_budget_video_continuation.last_yield_chunk_idx
                if image_token_budget_video_continuation is not None
                else None,
                sorted(image_token_budget_admitted_image_req_ids),
            )
            logger.info(
                "video_chunk_budget_deferred_ids video_req_id=%s chunk_idx=%s "
                "deferred_image_req_ids=%s",
                image_token_budget_video_continuation.req_id
                if image_token_budget_video_continuation is not None
                else None,
                image_token_budget_video_continuation.last_yield_chunk_idx
                if image_token_budget_video_continuation is not None
                else None,
                sorted(image_token_budget_deferred_image_req_ids),
            )
            logger.info(
                "video_chunk_budget_final_scheduled_ids video_req_id=%s "
                "chunk_idx=%s final_scheduled_image_req_ids=%s",
                image_token_budget_video_continuation.req_id
                if image_token_budget_video_continuation is not None
                else None,
                image_token_budget_video_continuation.last_yield_chunk_idx
                if image_token_budget_video_continuation is not None
                else None,
                sorted(image_token_budget_final_scheduled_req_ids),
            )
            violating_req_ids = (
                image_token_budget_final_scheduled_req_ids
                - image_token_budget_admitted_image_req_ids
            )
            if violating_req_ids:
                logger.warning(
                    "video_chunk_budget_policy_violation video_req_id=%s "
                    "chunk_idx=%s violation_image_req_ids=%s "
                    "admitted_image_req_ids=%s final_scheduled_image_req_ids=%s "
                    "scheduled_encoder_inputs=%s",
                    image_token_budget_video_continuation.req_id
                    if image_token_budget_video_continuation is not None
                    else None,
                    image_token_budget_video_continuation.last_yield_chunk_idx
                    if image_token_budget_video_continuation is not None
                    else None,
                    sorted(violating_req_ids),
                    sorted(image_token_budget_admitted_image_req_ids),
                    sorted(image_token_budget_final_scheduled_req_ids),
                    scheduled_encoder_inputs,
                )

        deep_trace(
            "scheduler_step_end",
            waiting_queue_size=len(self.waiting),
            running_queue_size=len(self.running),
            token_budget=token_budget,
            encoder_budget=encoder_compute_budget,
            selected_request_ids=list(num_scheduled_tokens.keys()),
            num_scheduled_tokens=num_scheduled_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
        )
        for req_id, chunk_schedules in scheduled_video_chunks.items():
            for chunk_schedule in chunk_schedules:
                logger.info(
                    "video_chunk_schedule req_id=%s mm_input_id=%s "
                    "chunk_idx=%s num_chunks=%s",
                    req_id,
                    chunk_schedule.mm_input_id,
                    chunk_schedule.chunk_idx,
                    chunk_schedule.num_chunks,
                )
        deep_trace(
            f"{self.deep_trace_event_prefix}_scheduler_step_end",
            worker_role=self.deep_trace_worker_role,
            phase="scheduler_step",
            scheduled_request_ids=list(num_scheduled_tokens.keys()),
            waiting_request_ids=[req.request_id for req in self.waiting],
            running_request_ids=[req.request_id for req in self.running],
            num_scheduled_encoder_inputs=sum(
                len(indices) for indices in scheduled_encoder_inputs.values()
            ),
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            elapsed_ms=(time.perf_counter() - scheduler_step_start_ts) * 1000,
        )
        scheduled_ts = time.perf_counter()
        for req_id in num_scheduled_tokens:
            waiting_start_ts = self.deep_trace_scheduler_queue_start_ts.pop(
                req_id, None
            )
            if waiting_start_ts is None:
                continue
            request = self.requests.get(req_id)
            modality = (
                request.mm_features[0].modality
                if request is not None
                and request.mm_features
                and len(request.mm_features) == 1
                else "unknown"
            )
            deep_trace(
                f"{self.deep_trace_event_prefix}_request_scheduled_after_scheduler_queue_wait",
                worker_role=self.deep_trace_worker_role,
                request_id=req_id,
                parent_request_id=request.deep_trace_parent_request_id
                if request is not None
                else None,
                child_request_id=request.deep_trace_child_request_id
                if request is not None
                else None,
                modality=modality,
                phase="scheduler_queue_wait",
                scheduler_queue_start_ts=waiting_start_ts,
                scheduled_ts=scheduled_ts,
                scheduler_queue_wait_ms=(scheduled_ts - waiting_start_ts) * 1000,
                queue_len=len(self.waiting),
                **get_active_phase_snapshot(),
            )

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        return scheduler_output

    def _preempt_request(self, request: Request, timestamp: float) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        self.kv_cache_manager.free(request)
        self.encoder_cache_manager.free(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        request.num_preemptions += 1
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk
            )

            # NOTE: _free_encoder_inputs relies on num_computed_tokens, which
            # may be updated again in _update_from_output for speculative
            # decoding. However, it is safe to call the method here because
            # encoder inputs are always part of the prompt, not the output,
            # and thus are unaffected by speculative decoding.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

        # Clear the finished request IDs.
        # NOTE: We shouldn't do self.finished_req_ids.clear() here because
        # it will also affect the scheduler output.
        self.finished_req_ids = set()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> None:
        """
        Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        """

        # Current streaming input behaviour: Keep only computed output tokens
        # (discard final sampled output token).
        num_computed_tokens = session.num_computed_tokens
        kept_output_tokens = session._all_token_ids[
            session.num_prompt_tokens : num_computed_tokens
        ]
        del session._all_token_ids[num_computed_tokens:]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        session.prompt_token_ids.extend(kept_output_tokens)

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens.
        session.update_block_hashes()
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING

        if self.log_stats:
            session.record_event(EngineCoreEventType.QUEUED)

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        resumed_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        all_token_ids: dict[str, list[int]] = {}
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        resumed_req_ids = set()

        num_running_reqs = len(running_reqs)
        for idx, req in enumerate(itertools.chain(running_reqs, resumed_reqs)):
            req_id = req.request_id
            req_ids.append(req_id)
            # NOTE: In PP+async scheduling, we consume token ids via a direct GPU
            # broadcast path (`input_batch.prev_sampled_token_ids`), so we can
            # omit this payload.
            if self.use_pp and not self.scheduler_config.async_scheduling:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            scheduled_in_prev_step = req_id in self.prev_step_scheduled_req_ids
            if idx >= num_running_reqs:
                assert not scheduled_in_prev_step
                resumed_req_ids.add(req_id)
            if not scheduled_in_prev_step:
                all_token_ids[req_id] = req.all_token_ids.copy()
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )

        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=resumed_req_ids,
            new_token_ids=new_token_ids,
            all_token_ids=all_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int], list[VideoChunkSchedule]]:
        """
        Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        try_schedule_start_ts = time.perf_counter()
        deep_trace(
            f"{self.deep_trace_event_prefix}_try_schedule_encoder_inputs_start",
            worker_role=self.deep_trace_worker_role,
            request_id=request.request_id,
            parent_request_id=None,
            child_request_id=None,
            modality=(
                request.mm_features[0].modality
                if request.mm_features and len(request.mm_features) == 1
                else "unknown"
            ),
            phase="try_schedule_encoder_inputs",
            waiting_request_ids=[req.request_id for req in self.waiting],
            running_request_ids=[req.request_id for req in self.running],
            num_scheduled_encoder_inputs=0,
            elapsed_ms=None,
        )
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            deep_trace(
                f"{self.deep_trace_event_prefix}_try_schedule_encoder_inputs_end",
                worker_role=self.deep_trace_worker_role,
                request_id=request.request_id,
                parent_request_id=None,
                child_request_id=None,
                modality="unknown",
                phase="try_schedule_encoder_inputs",
                scheduled_request_ids=[],
                num_scheduled_encoder_inputs=0,
                elapsed_ms=(time.perf_counter() - try_schedule_start_ts) * 1000,
            )
            return [], num_new_tokens, encoder_compute_budget, [], []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []
        video_chunks_to_schedule: list[VideoChunkSchedule] = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule = set()
        num_embeds_to_schedule = 0
        for i, mm_feature in enumerate(mm_features):
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
            item_identifier = mm_feature.identifier
            modality = getattr(mm_feature, "modality", None)
            continuation_key = (request.request_id, i)
            continuation = self.video_chunk_continuations.get(continuation_key)

            def trace_encoder_input(
                *,
                scheduled: bool,
                skip_reason: str | None,
                cache_hit: bool | None,
                remaining_budget: int,
            ) -> None:
                deep_trace(
                    "_try_schedule_encoder_inputs",
                    request_id=request.request_id,
                    encoder_input_index=i,
                    modality=modality,
                    required_budget=num_encoder_embeds,
                    remaining_budget=remaining_budget,
                    cache_hit=cache_hit,
                    scheduled=scheduled,
                    skip_reason=skip_reason,
                )

            # The encoder output is needed if the two ranges overlap:
            # [num_computed_tokens, num_computed_tokens + num_new_tokens) and
            # [start_pos, start_pos + num_encoder_tokens)
            if (
                start_pos
                >= num_computed_tokens + num_new_tokens + shift_computed_tokens
            ):
                # The encoder input is not needed in this step.
                trace_encoder_input(
                    scheduled=False,
                    skip_reason="not_needed_this_step",
                    cache_hit=None,
                    remaining_budget=encoder_compute_budget,
                )
                break

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                trace_encoder_input(
                    scheduled=False,
                    skip_reason="already_computed_encoder_decoder",
                    cache_hit=True,
                    remaining_budget=encoder_compute_budget,
                )
                continue
            elif start_pos + num_encoder_tokens <= num_computed_tokens:
                # The encoder input is already computed and stored
                # in the decoder's KV cache.
                trace_encoder_input(
                    scheduled=False,
                    skip_reason="already_computed_decoder_kv",
                    cache_hit=True,
                    remaining_budget=encoder_compute_budget,
                )
                continue

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    # The same encoder input has already been scheduled in the
                    # current step.
                    trace_encoder_input(
                        scheduled=False,
                        skip_reason="duplicate_current_step",
                        cache_hit=True,
                        remaining_budget=encoder_compute_budget,
                    )
                    continue

                if continuation is not None:
                    if continuation.next_chunk_idx > 0:
                        if continuation.images_admitted_at_current_yield > 0:
                            logger.info(
                                "video_chunk_resume_after_image video_req_id=%s "
                                "chunk_idx=%s",
                                continuation.req_id,
                                continuation.next_chunk_idx,
                            )
                        if (
                            envs.VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY
                            == "image_token_budget"
                            and (
                                continuation.image_token_budget_closed
                                or continuation.image_tokens_admitted_at_current_yield
                                > 0
                            )
                        ):
                            logger.info(
                                "video_chunk_resume_after_budget video_req_id=%s "
                                "chunk_idx=%s used_tokens=%s budget_tokens=%s",
                                continuation.req_id,
                                continuation.next_chunk_idx,
                                continuation.image_tokens_admitted_at_current_yield,
                                envs.VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET,
                            )
                        logger.info(
                            "video_chunk_continuation_scheduled "
                            "req_id=%s mm_input_id=%s chunk_idx=%s "
                            "num_chunks=%s source=continuation",
                            request.request_id,
                            i,
                            continuation.next_chunk_idx,
                            continuation.num_chunks,
                        )
                    chunk_schedule = VideoChunkSchedule(
                        req_id=request.request_id,
                        mm_input_id=i,
                        chunk_idx=continuation.next_chunk_idx,
                        num_chunks=continuation.num_chunks,
                    )
                    video_chunks_to_schedule.append(chunk_schedule)
                    encoder_inputs_to_schedule.append(i)
                    mm_hashes_to_schedule.add(item_identifier)
                    trace_encoder_input(
                        scheduled=True,
                        skip_reason="video_chunk_continuation",
                        cache_hit=False,
                        remaining_budget=encoder_compute_budget,
                    )
                    continue

                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    # The encoder input is already computed and cached from a
                    # previous step.
                    deep_trace(
                        f"{self.deep_trace_event_prefix}_local_encoder_cache_hit",
                        worker_role=self.deep_trace_worker_role,
                        request_id=request.request_id,
                        parent_request_id=None,
                        child_request_id=None,
                        modality=modality,
                        phase="try_schedule_encoder_inputs",
                        cache_key=item_identifier,
                    )
                    trace_encoder_input(
                        scheduled=False,
                        skip_reason="local_encoder_cache_hit",
                        cache_hit=True,
                        remaining_budget=encoder_compute_budget,
                    )
                    continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and num_computed_tokens < start_pos
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                # Account for EAGLE shift when rolling back to avoid
                # encoder cache miss. This ensures the scheduled range
                # stops before start_pos even with the shift.
                num_new_tokens = max(
                    0, start_pos - (num_computed_tokens + shift_computed_tokens)
                )
                trace_encoder_input(
                    scheduled=False,
                    skip_reason="disable_chunked_mm_input_partial",
                    cache_hit=False,
                    remaining_budget=encoder_compute_budget,
                )
                break
            if not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens + shift_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input.
                    num_new_tokens = start_pos - (
                        num_computed_tokens + shift_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                trace_encoder_input(
                    scheduled=False,
                    skip_reason="insufficient_encoder_budget_or_cache",
                    cache_hit=False,
                    remaining_budget=encoder_compute_budget,
                )
                break

            # Calculate the number of embeddings to schedule in the current range
            # of scheduled encoder placeholder tokens.
            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(
                num_encoder_tokens, num_computed_tokens + num_new_tokens - start_pos
            )
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            # There's no embeddings in the current range of encoder placeholder tokens
            # so we can skip the encoder input.
            if curr_embeds_end - curr_embeds_start == 0:
                trace_encoder_input(
                    scheduled=False,
                    skip_reason="no_embeds_in_scheduled_range",
                    cache_hit=None,
                    remaining_budget=encoder_compute_budget,
                )
                continue

            ec_cache_hit = False
            if self.ec_connector is not None:
                cache_check_start_time = time.time()
                ec_cache_hit = self.ec_connector.has_cache_item(item_identifier)
                logger.info(
                    "epd_ec_cache_lookup worker_role=%s request_id=%s modality=%s "
                    "cache_key=%s cache_hit=%s",
                    self.deep_trace_worker_role, request.request_id,
                    modality, item_identifier, ec_cache_hit,
                )
                deep_trace(
                    "ec_connector_cache_check",
                    request_id=request.request_id,
                    cache_key=item_identifier,
                    cache_path=None,
                    cache_hit=ec_cache_hit,
                    elapsed_ms=(time.time() - cache_check_start_time) * 1000.0,
                )
            if ec_cache_hit:
                deep_trace(
                    f"{self.deep_trace_event_prefix}_external_encoder_cache_hit",
                    worker_role=self.deep_trace_worker_role,
                    request_id=request.request_id,
                    parent_request_id=None,
                    child_request_id=None,
                    modality=modality,
                    phase="try_schedule_encoder_inputs",
                    cache_key=item_identifier,
                )
                logger.info(
                    "external_encoder_cache_hit=true request_id=%s "
                    "cache_key=%s modality=%s",
                    request.request_id,
                    item_identifier,
                    mm_feature.modality,
                )
                mm_hashes_to_schedule.add(item_identifier)
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                trace_encoder_input(
                    scheduled=True,
                    skip_reason="external_encoder_cache_hit",
                    cache_hit=True,
                    remaining_budget=encoder_compute_budget,
                )
                continue

            continuation = self._maybe_init_video_chunk_continuation(request, i)
            if continuation is not None:
                video_chunks_to_schedule.append(
                    VideoChunkSchedule(
                        req_id=request.request_id,
                        mm_input_id=i,
                        chunk_idx=continuation.next_chunk_idx,
                        num_chunks=continuation.num_chunks,
                    )
                )

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule.add(item_identifier)
            encoder_inputs_to_schedule.append(i)
            trace_encoder_input(
                scheduled=True,
                skip_reason=None,
                cache_hit=False,
                remaining_budget=encoder_compute_budget,
            )

        deep_trace(
            f"{self.deep_trace_event_prefix}_try_schedule_encoder_inputs_end",
            worker_role=self.deep_trace_worker_role,
            request_id=request.request_id,
            parent_request_id=None,
            child_request_id=None,
            modality=(
                mm_features[0].modality if len(mm_features) == 1 else "unknown"
            ),
            phase="try_schedule_encoder_inputs",
            scheduled_request_ids=(
                [request.request_id] if encoder_inputs_to_schedule else []
            ),
            num_scheduled_encoder_inputs=len(encoder_inputs_to_schedule),
            external_load_encoder_inputs=external_load_encoder_input,
            elapsed_ms=(time.perf_counter() - try_schedule_start_ts) * 1000,
        )
        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
            video_chunks_to_schedule,
        )

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        spec_decoding_stats: SpecDecodingStats | None = None
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if kv_connector_stats and self.connector:
            kv_stats = self.connector.get_kv_connector_stats()
            if kv_stats:
                kv_connector_stats = kv_connector_stats.aggregate(kv_stats)

        partial_video_chunk_req_ids: set[str] = set()
        for chunk_result in model_runner_output.video_chunk_outputs or []:
            key = (chunk_result.req_id, chunk_result.mm_input_id)
            if not chunk_result.success:
                logger.error(
                    "video_chunk_error req_id=%s mm_input_id=%s chunk_idx=%s "
                    "reason=%s",
                    chunk_result.req_id,
                    chunk_result.mm_input_id,
                    chunk_result.chunk_idx,
                    chunk_result.error_reason,
                )
                self.video_chunk_continuations.pop(key, None)
                self.finish_requests(
                    chunk_result.req_id, RequestStatus.FINISHED_ERROR
                )
                continue
            if chunk_result.is_final:
                continuation = self.video_chunk_continuations.pop(key, None)
                if continuation is not None:
                    continuation.is_final = True
                logger.info(
                    "video_chunk_state_cleanup req_id=%s mm_input_id=%s "
                    "chunk_idx=%s num_chunks=%s",
                    chunk_result.req_id,
                    chunk_result.mm_input_id,
                    chunk_result.chunk_idx,
                    chunk_result.num_chunks,
                )
            else:
                continuation = self.video_chunk_continuations.get(key)
                if continuation is None:
                    continuation = VideoChunkContinuation(
                        req_id=chunk_result.req_id,
                        mm_input_id=chunk_result.mm_input_id,
                        next_chunk_idx=chunk_result.chunk_idx + 1,
                        num_chunks=chunk_result.num_chunks,
                        max_images_per_yield=(
                            envs.VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD
                        ),
                    )
                    self.video_chunk_continuations[key] = continuation
                else:
                    continuation.next_chunk_idx = chunk_result.chunk_idx + 1
                    continuation.max_images_per_yield = (
                        envs.VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD
                    )
                continuation.images_admitted_at_current_yield = 0
                continuation.image_tokens_admitted_at_current_yield = 0
                continuation.image_token_budget_closed = False
                continuation.last_yield_chunk_idx = chunk_result.chunk_idx
                continuation.continuation_ready_ts = time.perf_counter()
                partial_video_chunk_req_ids.add(chunk_result.req_id)
                logger.info(
                    "video_chunk_partial_done req_id=%s mm_input_id=%s "
                    "chunk_idx=%s next_chunk_idx=%s",
                    chunk_result.req_id,
                    chunk_result.mm_input_id,
                    chunk_result.chunk_idx,
                    continuation.next_chunk_idx,
                )
                logger.info(
                    "video_chunk_yield_boundary req_id=%s mm_input_id=%s "
                    "chunk_idx=%s next_chunk_idx=%s num_chunks=%s",
                    chunk_result.req_id,
                    chunk_result.mm_input_id,
                    chunk_result.chunk_idx,
                    continuation.next_chunk_idx,
                    chunk_result.num_chunks,
                )

        failed_kv_load_req_ids = None
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids = self._handle_invalid_blocks(
                kv_connector_output.invalid_block_ids
            )

        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or in async scheduling).
                # NOTE(Kuntai): When delay_free_blocks=True (for async KV
                # cache transfer in KV connector), the aborted request will not
                # be set to None (in order to finish async KV transfer).
                # In this case, we use is_finished() to check.
                continue

            if req_id in partial_video_chunk_req_ids:
                request.num_computed_tokens = max(
                    0, request.num_computed_tokens - num_tokens_scheduled
                )
                request.is_prefill_chunk = True
                logger.info(
                    "video_chunk_keep_request_alive req_id=%s "
                    "num_tokens_scheduled=%s restored_num_computed_tokens=%s",
                    req_id,
                    num_tokens_scheduled,
                    request.num_computed_tokens,
                )

            req_index = model_runner_output.req_id_to_index[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if scheduled_spec_token_ids and generated_token_ids:
                num_draft_tokens = len(scheduled_spec_token_ids)
                num_accepted = len(generated_token_ids) - 1
                num_rejected = num_draft_tokens - num_accepted
                # num_computed_tokens represents the number of tokens
                # processed in the current step, considering scheduled
                # tokens and rejections. If some tokens are rejected,
                # num_computed_tokens is decreased by the number of rejected
                # tokens.
                if request.num_computed_tokens > 0:
                    request.num_computed_tokens -= num_rejected
                # If async scheduling, num_output_placeholders also includes
                # the scheduled spec tokens count and so is similarly adjusted.
                if request.num_output_placeholders > 0:
                    request.num_output_placeholders -= num_rejected
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
                    request_id=req_id,
                )

            stopped = False
            new_logprobs = None
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            status_before_stop = request.status

            # Check for stop and update request status.
            if new_token_ids:
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids
                )
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            routed_experts = None
            finish_reason = None
            if stopped:
                routed_experts = self._get_routed_experts(request)

                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params = self._free_request(request)

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            # Extract sample logprobs if needed.
            if (
                request.sampling_params is not None
                and request.sampling_params.logprobs is not None
                and logprobs
            ):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            if new_token_ids and self.structured_output_manager.should_advance(request):
                struct_output_request = request.structured_output_request
                assert struct_output_request is not None
                assert struct_output_request.grammar is not None
                ok = struct_output_request.grammar.accept_tokens(req_id, new_token_ids)
                if not ok:
                    logger.warning(
                        "Unexpected: grammar rejected tokens %s for request %s.",
                        new_token_ids,
                        req_id,
                    )

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            if (
                new_token_ids
                or pooler_output is not None
                or kv_transfer_params
                or stopped
            ):
                # Add EngineCoreOutput for this Request.
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_logprobs=new_logprobs,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        kv_transfer_params=kv_transfer_params,
                        trace_headers=request.trace_headers,
                        num_cached_tokens=request.num_cached_tokens,
                        num_external_computed_tokens=request.num_external_computed_tokens,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors

        # Remove the stopped requests from the running and waiting queues.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            # This is a rare case and unlikely to impact performance.
            self.waiting.remove_requests(stopped_preempted_reqs)

        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            requests = [self.requests[req_id] for req_id in failed_kv_load_req_ids]
            self.finish_requests(failed_kv_load_req_ids, RequestStatus.FINISHED_ERROR)
            for request in requests:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                        num_cached_tokens=request.num_cached_tokens,
                    )
                )

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()

        if (
            stats := self.make_stats(
                spec_decoding_stats, kv_connector_stats, cudagraph_stats, perf_stats
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats

        return engine_core_outputs

    def _handle_stopped_request(self, request: Request) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        if request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            self._update_request_as_session(request, update)
        else:
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self.num_waiting_for_streaming_input += 1

        self.waiting.add_request(request)
        return False

    def _get_routed_experts(self, request: Request) -> np.ndarray | None:
        if not self.vllm_config.model_config.enable_return_routed_experts:
            return None

        kv_blocks = self.kv_cache_manager.get_blocks(request.request_id)
        block_ids = kv_blocks.get_block_ids()[0]
        num_tokens = request.num_tokens - 1

        # compute slot mapping
        block_ids_array = np.array(block_ids, dtype=np.int32)
        num_blocks = len(block_ids)
        block_size = self.block_size

        # generate block offsets
        block_offsets = np.arange(0, block_size)

        # compute slot mapping: slot = block_id * block_size + offset
        slot_mapping = (
            block_offsets.reshape((1, block_size))
            + block_ids_array.reshape((num_blocks, 1)) * block_size
        ).flatten()[:num_tokens]

        return self.routed_experts_reader.get_routed_experts(indices=slot_mapping)

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int]
    ) -> tuple[list[int], bool]:
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break
        return new_token_ids, stopped

    def _free_encoder_inputs(self, request: Request) -> None:
        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            if (request.request_id, input_id) in self.video_chunk_continuations:
                logger.info(
                    "video_chunk_keep_request_alive req_id=%s mm_input_id=%s",
                    request.request_id,
                    input_id,
                )
                continue
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self.encoder_cache_manager.free_encoder_input(request, input_id)
            elif start_pos + num_tokens <= request.num_computed_tokens:
                # The encoder output is already processed and stored
                # in the decoder's KV cache.
                self.encoder_cache_manager.free_encoder_input(request, input_id)

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            if request.is_prefill_chunk:
                # Ignore draft tokens for prefill chunks.
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            # Add newly generated spec token ids to the request.
            if self.structured_output_manager.should_advance(request):
                metadata = request.structured_output_request
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)  # type: ignore[union-attr]
            request.spec_token_ids = spec_token_ids

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        num_invalid_spec_tokens: dict[str, int] = {}

        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example).
            del spec_token_ids[orig_num_spec_tokens:]
            # Filter out spec tokens which do not adhere to the grammar.
            if self.structured_output_manager.should_advance(request):
                metadata = request.structured_output_request
                assert metadata is not None and metadata.grammar is not None
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)
            # Pad to original number of spec tokens.
            num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
            if num_invalid_tokens:
                spec_token_ids.extend([-1] * num_invalid_tokens)
                num_invalid_spec_tokens[req_id] = num_invalid_tokens

            sched_spec_tokens[req_id] = spec_token_ids

        scheduler_output.num_invalid_spec_tokens = num_invalid_spec_tokens

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), len(self.waiting)

    def add_request(self, request: Request) -> None:
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            self.waiting.add_request(request)
            self.requests[request.request_id] = request
            if self.log_stats:
                request.record_event(EngineCoreEventType.QUEUED)
        deep_trace(
            "scheduler_add_request",
            request_id=request.request_id,
            waiting_queue_size=len(self.waiting),
            running_queue_size=len(self.running),
            num_prompt_tokens=request.num_prompt_tokens,
            has_encoder_inputs=request.has_encoder_inputs,
        )
        scheduler_add_ts = time.perf_counter()
        self.deep_trace_scheduler_queue_start_ts[request.request_id] = scheduler_add_ts
        modality = (
            request.mm_features[0].modality
            if request.mm_features and len(request.mm_features) == 1
            else "unknown"
        )
        num_mm_items = None if request.mm_features is None else len(request.mm_features)
        ready_ts = request.deep_trace_ready_ts
        pre_scheduler_wait_ms = (
            None if ready_ts is None else (scheduler_add_ts - ready_ts) * 1000
        )
        parent_request_id = request.deep_trace_parent_request_id
        child_request_id = request.deep_trace_child_request_id
        deep_trace(
            f"{self.deep_trace_event_prefix}_request_enter_scheduler_after_ready",
            worker_role=self.deep_trace_worker_role,
            request_id=request.request_id,
            parent_request_id=parent_request_id,
            child_request_id=child_request_id,
            modality=modality,
            phase="request_enter_scheduler_after_ready",
            ready_ts=ready_ts,
            scheduler_add_ts=scheduler_add_ts,
            pre_scheduler_wait_ms=pre_scheduler_wait_ms,
            queue_len=len(self.waiting),
            running_queue_size=len(self.running),
            **get_active_phase_snapshot(),
        )
        deep_trace(
            f"{self.deep_trace_event_prefix}_scheduler_add_request",
            worker_role=self.deep_trace_worker_role,
            request_id=request.request_id,
            parent_request_id=parent_request_id,
            child_request_id=child_request_id,
            modality=modality,
            phase="scheduler_add_request",
            num_mm_items=num_mm_items,
            num_tokens=request.num_prompt_tokens,
            ready_ts=ready_ts,
            scheduler_add_ts=scheduler_add_ts,
            pre_scheduler_wait_ms=pre_scheduler_wait_ms,
            waiting_since=scheduler_add_ts,
            queue_len=len(self.waiting),
            running_queue_size=len(self.running),
        )
        deep_trace(
            f"{self.deep_trace_event_prefix}_request_waiting_in_scheduler_queue",
            worker_role=self.deep_trace_worker_role,
            request_id=request.request_id,
            parent_request_id=parent_request_id,
            child_request_id=child_request_id,
            modality=modality,
            phase="scheduler_queue_wait",
            scheduler_queue_start_ts=scheduler_add_ts,
            scheduler_add_ts=scheduler_add_ts,
            queue_len=len(self.waiting),
            **get_active_phase_snapshot(),
        )

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[tuple[str, int]]:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.

        If request_ids is None, all requests will be finished.

        Returns:
            Tuple of (req_id, client_index) for requests that were aborted. Will not
            include any that were already finished.
        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        elif request_ids is not None:
            request_ids = set(request_ids)
        else:
            request_ids = self.requests.keys()

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)

        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                delay_free_blocks = (
                    request.request_id not in self.finished_recving_kv_req_ids
                )
                self.finished_recving_kv_req_ids.discard(request.request_id)
                self.failed_recving_kv_req_ids.discard(request.request_id)

            request.status = finished_status
            self._free_request(request, delay_free_blocks=delay_free_blocks)

        return [(r.request_id, r.client_index) for r in valid_requests]

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> dict[str, Any] | None:
        assert request.is_finished()

        connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
        self.encoder_cache_manager.free(request)
        request_id = request.request_id
        for key in [
            key for key in self.video_chunk_continuations if key[0] == request_id
        ]:
            self.video_chunk_continuations.pop(key, None)
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self.kv_cache_manager.free(request)
        del self.requests[request.request_id]

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        self._pause_state = pause_state

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0
        if self._pause_state == PauseState.PAUSED_NEW:
            return len(self.running)
        num_waiting = len(self.waiting) - self.num_waiting_for_streaming_input
        return num_waiting + len(self.running)

    def has_finished_requests(self) -> bool:
        return len(self.finished_req_ids) > 0

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp)
                # NOTE(zhuohan): For async scheduling, we need to discard the latest
                # output token on the fly to avoid a redundant repetitive output token.
                request.num_output_placeholders = 0
                request.discard_latest_async_tokens = True

            # Clear scheduled request ids cache. Since we are forcing preemption
            # + resumption in the same step, we must act as if these requests were
            # not scheduled in the prior step. They will be flushed from the
            # persistent batch in the model runner.
            self.prev_step_scheduled_req_ids.clear()

        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_running_requests and not reset_successful:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        if reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            logger.warning("reset_connector called but no KV connector is configured.")
            return False

        if self.connector.reset_cache() is False:
            return False

        if self.log_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.data if kv_connector_stats else None
        )
        return SchedulerStats(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            kv_cache_usage=self.kv_cache_manager.usage,
            encoder_cache_usage=self._get_encoder_cache_usage(),
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
        )

    def _get_encoder_cache_usage(self) -> float:
        """Get encoder cache usage as a fraction (0.0 to 1.0)."""
        ecm = self.encoder_cache_manager
        if ecm.cache_size == 0:
            return 0.0
        used_slots = ecm.cache_size - ecm.num_free_slots
        return used_slots / ecm.cache_size

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request_id: str,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        if num_invalid_spec_tokens:
            num_draft_tokens -= num_invalid_spec_tokens.get(request_id, 0)
        spec_decoding_stats.observe_draft(
            num_draft_tokens=num_draft_tokens, num_accepted_tokens=num_accepted_tokens
        )
        return spec_decoding_stats

    def shutdown(self) -> None:
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.connector is not None:
            self.connector.shutdown()

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector.
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            total_computed_tokens=request.num_tokens,
        )

        block_ids = self.kv_cache_manager.get_block_ids(request.request_id)

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            return self.connector.request_finished(request, block_ids[0])

        return self.connector.request_finished_all_groups(request, block_ids)

    def _update_waiting_for_remote_kv(self, request: Request) -> bool:
        """
        KV Connector: check if the request_id is finished_recving.

        The finished_recving_kv_req_ids list is populated
        on the previous steps()'s update_from_output based
        on the worker side connector.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None
        if request.request_id not in self.finished_recving_kv_req_ids:
            return False

        if request.request_id in self.failed_recving_kv_req_ids:
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                self.kv_cache_manager.free(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            (block_ids,) = self.kv_cache_manager.get_block_ids(request.request_id)
            num_computed_tokens = len(block_ids) * self.block_size
            # Handle the case where num request tokens less than one block.
            num_computed_tokens = min(num_computed_tokens, request.num_tokens)
            if num_computed_tokens == request.num_tokens:
                num_computed_tokens -= 1
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, num_computed_tokens)

            # Update the request state for scheduling.
            request.num_computed_tokens = num_computed_tokens

        # Return that we are ready.
        self.finished_recving_kv_req_ids.remove(request.request_id)
        return True

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """
        KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """

        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
            else:
                assert RequestStatus.is_finished(req.status)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._free_blocks(self.requests[req_id])

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """
        Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.
        """
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            # TODO (davidb): add support for hybrid memory allocator
            (req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)
            # We iterate only over blocks that may contain externally computed
            # tokens
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                # Async loading. If num_computed_tokens is set it implies we
                # already processed some block failures for it in a prior step
                req_num_computed_tokens = (
                    request.num_computed_tokens
                    if req_id in self.failed_recving_kv_req_ids
                    else len(req_block_ids) * self.block_size
                )
            else:
                # Sync loading. num_computed_tokens includes new tokens
                req_num_computed_tokens = request.num_cached_tokens

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens
                request.num_external_computed_tokens -= num_affected_tokens
                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - request.num_cached_tokens
                    )
                    request.num_computed_tokens = request.num_cached_tokens

                affected_req_ids.add(request.request_id)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_invalid_blocks(self, invalid_block_ids: set[int]) -> set[str]:
        """
        Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.
        """
        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs, invalid_block_ids, evict_blocks=False
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids

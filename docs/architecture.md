# Architecture and source map

This document describes the implementation included in this repository. It does
not assert a paper title, numerical speedup, or support for models beyond the
implemented paths.

The sources are an overlay for vLLM **v0.17.1**, commit
`95c0f928cdeeaa21c4906e73cee6a156e1b3b995`. The source checkout was at
`5b12979556627fd5dfd6c1fdc9ec953c1a13f844` with additional uncommitted changes.
Consequently, the upstream commit and the per-file source hashes in
[`SOURCE_MANIFEST.json`](../SOURCE_MANIFEST.json) jointly identify this release;
the source checkout's HEAD alone does not reproduce it.

## Execution flow

The main deployment uses one encoder service (E) and one combined prefill/decode
service (PD). A proxy accepts OpenAI-compatible chat requests and coordinates the
two services. The example connector exchanges completed encoder tensors through
shared filesystem storage.

```mermaid
flowchart TD
    C[Chat request] --> P[EPD proxy]
    P --> E[Encoder: load media and run processor]
    E --> S[Export prefill-ready video metadata]
    E --> V[Run a temporal visual-encoder chunk]
    V --> Q{More chunks?}
    Q -->|yes| A[Scheduler boundary: admit eligible images]
    A --> V
    Q -->|no| F[Concatenate video embeddings and save EC cache]
    S --> R[Proxy rewrites video URL to video-state reference]
    F --> R
    R --> D[PD rebuilds placeholders and loads encoder cache]
    D --> L[Language-model prefill and decode]
    L --> C
```

The temporal chunks are portions of the **post-processor visual input**. Video
loading, frame decoding, and processor execution happen before chunk execution.
The implementation yields between visual-tower invocations; it does not interrupt
an executing GPU kernel. PD consumes the complete concatenated video embedding,
not a stream of individual chunks.

## Three core mechanisms

### Prefill-ready video state transfer

[`prefill_state.py`](../overlay/vllm/v1/prefill_state.py) exports video identity,
`video_grid_thw`, temporal metadata, visual-token counts, and placeholder metadata.
It also writes request-to-state maps used by the proxy. The encoder tensor is
transferred separately through the EC connector.

The proxy rewrites a completed encoder request's `video_url` content into a
`video_state` reference. The chat parser validates and loads that reference, and
the renderer reconstructs Qwen2.5-VL video placeholders and multimodal inputs.
This lets PD reuse the encoder's processed metadata without repeating video
decode and processor work. The metadata preserves the encoder-cache identifier
needed by PD; a content hash and an EC cache key are not interchangeable.

`VLLM_USE_PREFILL_READY_MMSTATE` enables the path. Strict mode fails on missing or
invalid required state; `VLLM_PREFILL_READY_STATE_COMPARE` independently controls
diagnostic state comparison. Export must remain enabled when comparison is off.

### Visual-token-based temporal chunk sizing

[`envs.py`](../overlay/vllm/envs.py), through
`get_epd_video_chunk_size_decision`, is the common sizing definition used by the
scheduler, GPU runner, and Qwen2.5-VL model.

For temporal grid size `T`, expected visual-token count `N`, and target `B`:

```text
tokens_per_t = N / T
chunk_size_t = floor(B / tokens_per_t)
chunk_size_t = clamp(chunk_size_t, minimum_t, optional_maximum_t, T)
number_of_chunks = ceil(T / chunk_size_t)
```

The implementation first enforces a minimum of one temporal grid unit. Here `T`
is the processor's temporal grid, not necessarily the number of raw video frames.
The target is a sizing heuristic: an indivisible temporal unit or a configured
minimum can exceed it. Fixed-`T` sizing is also available. A video that fits in one
chunk does not create a multi-step continuation.

`Qwen2_5_VLForConditionalGeneration.run_video_encoder_chunk` slices contiguous
patch rows by temporal bounds and invokes the visual tower with that chunk's
grid. The runner holds partial outputs, concatenates them in temporal order,
checks the final output-token count, and publishes the encoder cache once the
video is complete.

### Scheduler continuations and image admission

[`scheduler.py`](../overlay/vllm/v1/core/sched/scheduler.py) owns
`VideoChunkContinuation` state. A scheduler output carries `VideoChunkSchedule`
records to the runner, which returns `VideoChunkResult` records. These records
distinguish partial completion, final completion, and failures.

At a continuation boundary the scheduler can apply one of three policies:

- `none`: retain chunk bootstrap and continuation while fencing waiting images
  from those video boundaries.
- `image_first`: admit a configured number of waiting image requests.
- `image_token_budget`: scan eligible image-only requests in the FCFS waiting
  queue and account for their visual-token costs within the current yield window.

The token budget includes a **first-image progress exception**: when the window
has admitted no tokens, a first image larger than the budget may be admitted by
itself, after which the window closes. Thus the budget is not an absolute upper
bound. `VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD` does not constrain the
`image_token_budget` policy. An optional video-continuation wait guard can close
the admission window; the supplied A0-A5 configurations leave its threshold at
zero, which disables that guard.

The runner partitions inputs by `(request_id, multimodal_input_id)` so ordinary
images or other admitted work are encoded even when a video continuation shares
the scheduler step, without encoding chunk-covered inputs twice.

## Cumulative ablations

The authoritative definitions are in
[`ablation_configs.py`](../overlay/examples/online_serving/disaggregated_encoder/ablation_configs.py).
These are configuration descriptions, not performance results.

| Configuration | State transfer | Video chunk sizing | Image admission at chunk boundaries |
| --- | --- | --- | --- |
| A0 | Off | Off | Original EPD behavior |
| A1 | On, strict | Off | Original EPD behavior |
| A2 | On, strict | Fixed temporal grid size 4 | None; chunk continuations remain enabled |
| A3 | On, strict | Fixed temporal grid size 4 | Image-first, at most one image per boundary |
| A4 | On, strict | Fixed temporal grid size 4 | 1,000 visual-token budget with the progress exception |
| A5 | On, strict | Target 2,000 visual tokens; minimum one temporal grid unit | 1,000 visual-token budget with the progress exception |

The performance driver disables deep tracing and state comparison. Correctness
mode enables both and stores results separately. Encoder-runtime tracing uses
CUDA events with an end-event synchronization; enable it for instrumentation
runs, not when interpreting normal serving latency.

## Source map

All paths below are relative to `overlay/` and preserve their vLLM locations.
The support files are part of the implementation: copying only the scheduler
and model files would omit the request, rendering, and transport integration.

| Area | Files |
| --- | --- |
| Flags and shared chunk-size decision | `vllm/envs.py` |
| Qwen2.5-VL visual execution | `vllm/model_executor/models/qwen2_5_vl.py` |
| Scheduler and schedule records | `vllm/v1/core/sched/scheduler.py`, `output.py` |
| Runner, continuation output, EC publication | `vllm/v1/worker/gpu_model_runner.py`, `ec_connector_model_runner_mixin.py`, `vllm/v1/outputs.py` |
| State serialization and comparison | `vllm/v1/prefill_state.py` |
| Chat state references and request tracing | `vllm/entrypoints/chat_utils.py`, `vllm/entrypoints/openai/chat_completion/protocol.py`, `serving.py` |
| Reconstructing PD inputs and preserving identifiers | `vllm/renderers/base.py`, `vllm/multimodal/inputs.py`, `vllm/v1/engine/input_processor.py` |
| Request metadata propagation | `vllm/v1/engine/__init__.py`, `async_llm.py`, `vllm/v1/request.py` |
| Media timing and trace context | `vllm/multimodal/media/connector.py`, `video.py`, `vllm/v1/deep_trace.py` |
| Encoder cache loading diagnostics | `vllm/distributed/ec_transfer/ec_connector/example_connector.py` |
| Proxy and service launcher | `examples/online_serving/disaggregated_encoder/disagg_epd_proxy.py`, `disagg_1e1pd_no_bench.sh` |
| Experiments and analysis | The ablation, E1-E3, phase-marker, random-arrival, and sustained-load scripts in that example directory |

## Supported scope and validation limits

- The state-based PD renderer explicitly supports `qwen2_5_vl` and video-only
  multimodal prompts. A workload of separate video and image requests differs
  from one request containing both image and video content.
- The chunk path expects pixel inputs and a supported single-video grid per
  encoded item. Precomputed `video_embeds`, the model's DP/sharded visual path,
  and LoRA requests are not supported by the corresponding chunk paths. Treat
  the supplied single-encoder/single-PD setup as the reproduction target.
- The yielding path is enabled on the EC producer. Token-budget image admission
  requires FCFS scheduling and remains subject to native running-request, token,
  and cache limits.
- The shared-filesystem example connector requires E, PD, and the proxy to agree
  on storage paths and request identities. It is not a cross-host transport
  implementation by itself.
- The repository provides source and test/experiment harnesses, not model
  weights, workload media, or a complete standalone copy of vLLM. Apply the
  overlay to the pinned upstream checkout and verify which installed `vllm`
  package the launch environment actually imports.
- Lightweight orchestration and trace tests can run without GPU inference.
  Prefill-state and runner tests import the complete vLLM environment; runner
  unit fixtures use CPU tensors but importing that module still requires its
  runtime dependencies. Passing these tests does not establish generation
  equivalence or full GPU-serving correctness.
- The source snapshot's `tests/v1/core/test_scheduler.py` was empty and is
  intentionally omitted. Applying this overlay preserves the upstream file;
  no successful full upstream scheduler-suite run is implied.

The included Apache-2.0 license and upstream copyright/SPDX notices are retained.
The source map and manifest distinguish this modified vLLM snapshot from an
unmodified upstream distribution.

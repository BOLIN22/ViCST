# E2: Image TTFT Decomposition

Run from the prepared vLLM checkout on a Linux GPU host. Set an absolute local
work directory before running the commands below:

```bash
export VICST_WORKDIR="$PWD/vicst-workdir"
```

The default is `<vllm-checkout>/vicst-workdir`; media belongs in its `data/`
subdirectory and results in `experiments/`. Existing CLI and environment
path overrides remain available. Supply your own image/video files in the
layout described below. The launcher creates a temporary cache by default;
an explicit `EC_SHARED_STORAGE_PATH` must be empty and is never cleared by
the launcher.

E2 determines whether ViCST reduces image time-to-first-token primarily by
reducing encoder scheduler waiting and head-of-line blocking. It uses the
existing single-host EPD launcher and controlled phase-marker benchmark without
modifying either.

## Scientific comparisons

- **A0 -> A1:** contribution of prefill-ready multimodal state transfer.
- **A1 -> A5:** primary comparison; scheduling benefit of ViCST chunking and
  image admission with state transfer held enabled.
- **A0 -> A5:** complete system-level improvement.

The statistical unit is an independent run. Each run contains four correlated
image observations. Summary confidence intervals therefore resample the ten
paired blocks, not the 40 individual images.

## Recovered configurations

The runner checks the defining settings against `ablation_configs.py` before
starting and pins all remaining historical controls explicitly.

| Setting | A0 | A1 | A5 |
| --- | --- | --- | --- |
| `VLLM_USE_PREFILL_READY_MMSTATE` | `0` | `1` | `1` |
| `VLLM_PREFILL_READY_MMSTATE_STRICT` | `0` | `1` | `1` |
| `VLLM_PREFILL_READY_STATE_COMPARE` | `0` | `0` | `0` |
| `VLLM_EPD_VIDEO_CHUNK_ENABLE` | `0` | `0` | `1` |
| `VLLM_EPD_VIDEO_CHUNK_MODE` | `post_processor_visual_encoder` | same, inactive | `post_processor_visual_encoder` |
| `VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY` | `fixed_t`, inactive | `fixed_t`, inactive | `target_visual_tokens` |
| `VLLM_EPD_VIDEO_CHUNK_SIZE_T` | `0` | `0` | `0` |
| `VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS` | `0` | `0` | `2000` |
| `VLLM_EPD_VIDEO_CHUNK_MIN_SIZE_T` | `1` | `1` | `1` |
| `VLLM_EPD_VIDEO_CHUNK_MAX_SIZE_T` | `0` | `0` | `0` |
| `VLLM_EPD_VIDEO_CHUNK_STRICT` | `0` | `0` | `1` |
| `VLLM_EPD_VIDEO_CHUNK_YIELD` | `0` | `0` | `1` |
| `VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY` | `none` | `none` | `image_token_budget` |
| `VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD` | `0` | `0` | `0` |
| `VLLM_EPD_IMAGE_ADMISSION_TOKEN_BUDGET` | `0` | `0` | `1000` |
| `VLLM_EPD_VIDEO_CONTINUATION_MAX_WAIT_MS` | `0` | `0` | `0` |

All primary cells additionally use:

```text
VLLM_DEEP_TRACE=1
VLLM_EPD_TRACE_PHASE_MARKER=1
VLLM_EPD_TRACE_IMAGE_ADMISSION=1
VLLM_EPD_TRACE_ENCODER_RUNTIME=0
```

The encoder CUDA-runtime trace must remain disabled. It synchronizes the GPU
and can perturb TTFT and chunk scheduling; E1 already measures CUDA execution.

## Workload

- Model: `Qwen/Qwen2.5-VL-3B-Instruct`
- Video: `$VICST_WORKDIR/data/mixed/videos/resolution_sweep/test3_540p.mp4`
- Images: `$VICST_WORKDIR/data/mixed/images/test_0.jpg`
  through `test_3.jpg`
- Trigger: `video_pre_encoder_ready`
- Post-marker delay: 0 ms
- Image-send interval: 0 ms; all four images form one burst
- Maximum output: 32 tokens
- Temperature: 0 and seed: 0, supplied by the existing benchmark payload
- One distinct warmup image and video, followed by a one-second settle interval

## Balanced execution order

The runner executes one fresh EPD lifetime for every cell:

```text
Block 01: A0 A1 A5
Block 02: A1 A5 A0
Block 03: A5 A0 A1
Block 04: A0 A5 A1
Block 05: A5 A1 A0
Block 06: A1 A0 A5
Block 07: A0 A1 A5
Block 08: A1 A5 A0
Block 09: A5 A0 A1
Block 10: A0 A5 A1
```

Across the ten blocks, each configuration appears three or four times in each
early/middle/late position. `run_epd_trials.py --runs 1` owns each cell. It
checks the required ports before launch, creates an isolated EC cache and
artifact tree, launches a new process group, and verifies both process-group
termination and closed ports before the next cell.

## Running E2

Run from the vLLM repository root on the two-GPU experiment host.
The intended sequence is:

```text
dry-run
  -> pilot/preflight A0/A1/A5
  -> inspect pilot validation
  -> formal 10-block / 30-cell suite
```

First inspect the exact order and controlled environments without launching:

```bash
python examples/online_serving/disaggregated_encoder/run_e2_ttft_decomposition.py \
  --dry-run
```

Run one fresh pilot block. This uses the exact formal configuration and parses
all 12 image rows through the same request-ID, event, timestamp and duration
validation code as formal analysis:

```bash
python examples/online_serving/disaggregated_encoder/run_e2_ttft_decomposition.py \
  --pilot \
  --output-root "$VICST_WORKDIR/experiments/e2_ttft_decomposition" \
  --data-root "$VICST_WORKDIR/data" \
  --gpu-e 2 \
  --gpu-pd 3
```

Inspect the report in the pilot suite directory printed by the runner:

```bash
python -m json.tool \
  /path/to/e2_ttft_decomposition_pilot_YYYYmmdd_HHMMSS/analysis/e2_pilot_validation_report.json
```

The pilot report is validation-only. It contains no pairwise confidence
intervals or scientific result summaries. Proceed only after it reports
`status: passed` with three cells and four images for each of A0, A1 and A5.

Run the complete 30-cell experiment:

```bash
python examples/online_serving/disaggregated_encoder/run_e2_ttft_decomposition.py \
  --output-root "$VICST_WORKDIR/experiments/e2_ttft_decomposition" \
  --data-root "$VICST_WORKDIR/data" \
  --gpu-e 2 \
  --gpu-pd 3
```

The runner stops on the first failed or incompletely cleaned cell. It does not
silently continue after an infrastructure failure. If a suite completes but
analysis must be repeated:

```bash
python examples/online_serving/disaggregated_encoder/analyze_e2_ttft_decomposition.py \
  --suite-dir /path/to/e2_ttft_decomposition_YYYYmmdd_HHMMSS
```

To repeat validation of a completed pilot suite, add `--pilot`:

```bash
python examples/online_serving/disaggregated_encoder/analyze_e2_ttft_decomposition.py \
  --pilot \
  --suite-dir /path/to/e2_ttft_decomposition_pilot_YYYYmmdd_HHMMSS
```

Run parser and aggregation tests without GPUs:

```bash
python examples/online_serving/disaggregated_encoder/analyze_e2_ttft_decomposition.py \
  --self-test
```

## Metrics

The primary per-image metrics are:

- `content_ttft_ms`: benchmark content TTFT.
- `encoder_scheduler_wait_ms`: scheduler-local
  `e_request_scheduled_after_scheduler_queue_wait.scheduler_queue_wait_ms`.

Additional fields and their exact boundaries are:

| Field | Definition |
| --- | --- |
| `encoder_pre_scheduler_wait_ms` | scheduler-local `pre_scheduler_wait_ms` scalar |
| `encoder_visual_batch_wall_ms` | `e_mm_encoder_batch_end.elapsed_ms` for the containing visual batch |
| `state_publish_ms` | `image_ec_save_end.ts - e_mm_encoder_batch_end.ts` |
| `encoder_ec_ready_to_response_ms` | `encoder_response_time.ts - image_ec_save_end.ts` |
| `encoder_response_to_pd_submit_ms` | `pd_submit_time.ts - encoder_response_time.ts` |
| `encoder_to_pd_handoff_ms` | `pd_submit_time.ts - image_ec_save_end.ts` |
| `pd_scheduler_wait_ms` | PD scheduler-local `scheduler_queue_wait_ms` scalar |
| `pd_scheduled_to_first_content_residual_ms` | `first_content_time.ts - pd_request_scheduled_after_scheduler_queue_wait.scheduled_ts` |
| `client_to_proxy_ms` | `proxy_receive_time.ts - benchmark send_perf` |
| `encoder_frontend_ms` | encoder `scheduler_add_ts - encoder_submit_time.ts` |
| `pd_frontend_ms` | PD `scheduler_add_ts - pd_submit_time.ts` |

`pd_scheduled_to_first_content_residual_ms` is deliberately named a residual.
It includes EC loading, model/prefill work, token production, serialization and
transport. It is not true PD prefill execution time.

When several images share a visual batch, every associated image row receives
the same measured batch wall interval along with:

- `visual_batch_shared=true`
- `visual_batch_size`
- `visual_batch_request_ids`

The analyzer never divides this interval among images and never describes it
as per-image GPU execution.

## Clock and join rules

Same-process scalar durations are preferred. Cross-process `perf_counter`
timestamps are subtracted only within one run of the current single-host
launcher. EngineCore raw `time.monotonic`, deep-trace `perf_counter`, and CUDA
event timestamps are never mixed.

The analyzer joins IDs as follows:

```text
benchmark/proxy parent
  -> proxy encoder child
  -> chatcmpl encoder external ID
  -> encoder internal ID

benchmark/proxy parent
  -> chatcmpl PD external ID
  -> PD internal ID
```

`async_llm_add_request_end` is the authoritative external-to-internal mapping.

## Strict validation

Analysis fails closed on any of the following:

- suite not marked complete
- fewer or more than ten formal runs per configuration, or one pilot run per
  configuration
- block order mismatch
- incorrect controlled environment
- run/benchmark/shutdown failure
- wrong media, trigger, token count, or burst settings
- not exactly four unique formal image requests
- missing or ambiguous ID mappings
- missing encoder or PD scheduler-wait event
- missing TTFT, visual-batch event, EC-ready event, or proxy boundary
- negative/unsupported cross-process duration

No sample is silently dropped and no runtime or TTFT outlier is manually
filtered.

## Outputs

Each suite retains every cell's raw launcher output, worker/proxy logs,
benchmark JSON, phase markers, EC cache directory, metadata and Git provenance.
The analysis directory contains:

- `e2_per_image.csv`
- `e2_run_summary.csv`
- `e2_pairwise_summary.json`
- `e2_analysis_report.json`

A pilot suite instead contains only `e2_pilot_validation_report.json` in its
analysis directory; it never emits the formal CSVs, pairwise summary, or
scientific analysis report.

Pairwise summaries report A0/A1, A1/A5 and A0/A5 baseline-minus-treatment
reductions for every valid run-level decomposition metric, with 95% bootstrap
confidence intervals over the ten paired blocks. The A1/A5 wait-reduction
share is reported as descriptive accounting only, not formal causal mediation.

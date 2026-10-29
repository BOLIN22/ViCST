# E1 visual-token proxy validation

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

This experiment tests whether post-spatial-merge visual-token count is a useful
proxy for CUDA-event visual-tower execution time. It uses the existing EPD
proxy path and does not change serving semantics.

## Safety and timing scope

Set `VLLM_EPD_TRACE_ENCODER_RUNTIME=1` only for E1. The trace path records a
CUDA event immediately before `self.visual(...)`, records a second CUDA event
immediately after that call returns, synchronizes the end event, and reports
`start_event.elapsed_time(end_event)`. It therefore measures the visual tower
on the active CUDA stream. It does not include media loading, HF preprocessing,
scheduler delay, proxy time, EPD transfer, language-model prefill, or decode.

**Trace-enabled runs must not be used for TTFT or throughput comparisons.** The
end-event synchronization intentionally perturbs normal serving timing.

The four deployed instrumentation files are inputs to this experiment and must
not be edited:

- `vllm/envs.py`
- `vllm/v1/deep_trace.py`
- `vllm/model_executor/models/qwen2_5_vl.py`
- `vllm/v1/worker/gpu_model_runner.py`

## Definitions

`visual_token_count` is the number of merged embedding rows returned by the
Qwen2.5-VL visual tower. It is a post-spatial-merge count, not the raw patch
count.

For an image record, E1 requires:

```text
invocation_batch_size == 1
expected_size == visual_token_count == encoder_output_token_count
```

For an individual video-chunk record, E1 requires:

```text
chunk_expected_size == visual_token_count == encoder_output_token_count
```

`expected_size` on a video record is the scheduler-visible count for the full
video. It is retained in the raw CSV for auditing but is never used as the
video-chunk x value.

## Cache audit and cache busting

Repeated identical media can skip the visual tower within one server lifetime.
The decoded media and processor kwargs are hashed in
`vllm/multimodal/processing/inputs.py`; the resulting identifier keys the V1
encoder cache and the EPD connector cache. Changing only `request_id` does not
change that identifier.

The OpenAI chat media item supports a user-provided `uuid`. With no
`mm_processor_kwargs`, `ProcessorInputs.get_mm_hashes()` uses that UUID directly
as the item identifier. `disagg_epd_proxy.py` preserves the complete media item
when it constructs the encoder child request. E1 consequently attaches a
different media UUID to every warmup and formal request. The media bytes,
preprocessing arguments, and tensor shape remain unchanged, while every
request has a fresh processor/encoder/connector cache key.

The benchmark manifest records each UUID. The analyzer requires UUID uniqueness
and requires real runtime records for every manifest request. It fails on a
missing image invocation, a missing/duplicate video chunk, an unknown trace,
or an incomplete formal sample count. Thus a cache hit that bypasses
`self.visual()` is a hard analysis failure rather than a silently dropped
sample.

## Experiment matrix

Every configuration gets a separate directory, EPD server lifetime, cache
directory, encoder log, benchmark manifest, provenance files, and validation
output. Requests inside a configuration are strictly sequential with one
request in flight.

Before each server start, the runner verifies that the encoder, prefill/decode,
and proxy ports are all closed. It refuses to launch and identifies every
occupied port if any stale listener exists. After shutdown it waits for all
three ports—not only the proxy port—to close, and fails the sweep if they remain
open past `E1_SHUTDOWN_TIMEOUT_SECONDS` (default 60 seconds).

Port closure alone is not proof that vLLM released the GPUs: an EngineCore
multiprocessing descendant can outlive its API-server listener and retain a
CUDA context. The runner therefore starts each launcher in a dedicated Linux
session/process group using `setsid --fork --wait`, records the session leader
and process-group ID in both `launcher_session_leader.pid` and
`provenance.env`, and owns only that group. Cleanup sends SIGTERM to the whole
owned group, waits at most `E1_PROCESS_GROUP_TERM_TIMEOUT_SECONDS` (default 30),
then sends SIGKILL to the same group if needed. The `setsid` supervisor and
launcher are reaped with bounded checks; cleanup never uses broad `pkill` or
`killall` and never targets unrelated GPU processes.

The runner also overwrites the complete recovered ViCST chunk/admission control
set for every configuration. Deep tracing, phase markers, image-admission
tracing, state comparison, continuation waiting, and image-admission budgets
are disabled. Chunk mode, size policy and bounds, strictness, yield policy, and
prefill-ready-state controls are then set explicitly for the current image or
video configuration. `VLLM_EPD_TRACE_ENCODER_RUNTIME=1` is preserved.

Image configurations derive these eight exact pixel sizes from the same source
image using deterministic LANCZOS resizing and lossless PNG output:

```text
224x224  336x336  448x448  560x560
672x672  784x784  896x896  1008x1008
```

Each size runs two exact-shape warmups followed by ten formal requests. The
default source is:

```text
$VICST_WORKDIR/data/mixed/images/warmup.jpg
```

Override it with `E1_IMAGE_SOURCE` if the intended publication source differs.
The manifest records SHA-256 hashes of both the source and derived image.

Video configurations are the Cartesian product of:

```text
resolution: 360p, 540p
fixed T':   1, 2, 4, 8
```

The recovered inputs are:

```text
$VICST_WORKDIR/data/mixed/videos/resolution_sweep/test3_360p.mp4
$VICST_WORKDIR/data/mixed/videos/resolution_sweep/test3_540p.mp4
```

`T'` is the fixed processed temporal-grid chunk size used by the deployed
chunker. E1 explicitly sets `VLLM_EPD_VIDEO_CHUNK_SIZE_POLICY=fixed_t` and
`VLLM_EPD_VIDEO_CHUNK_TARGET_VISUAL_TOKENS=0`; target-token chunk sizing is not
used. Each `(resolution, T')` configuration runs two exact-shape warmups and ten
formal video requests.

All requests use the same prompt, `temperature=0`, `seed=0`, and four output
tokens. Warmup IDs contain `warmup`; formal IDs encode modality, resolution,
fixed `T'` when applicable, and repetition.

## Server-side commands

Run these commands on the prepared Linux GPU checkout.

```bash
cd /path/to/prepared-vllm
export GPU_E=<encoder-gpu-index>
export GPU_PD=<prefill-decode-gpu-index>
export E1_OUTPUT_ROOT=$VICST_WORKDIR/data/e1_results
```

`E1_OUTPUT_ROOT` must be inside `ALLOWED_LOCAL_MEDIA_PATH` (default
`$VICST_WORKDIR/data`) because the image sweep creates derived
files that the encoder opens through `file://` URLs.

Run one isolated image resolution:

```bash
E1_SWEEP_ID=e1_image_448x448 \
  bash examples/online_serving/disaggregated_encoder/run_e1_encoder_runtime_sweep.sh \
  image 448x448
```

Run one isolated video configuration:

```bash
E1_SWEEP_ID=e1_video_540p_t4 \
  bash examples/online_serving/disaggregated_encoder/run_e1_encoder_runtime_sweep.sh \
  video 540p 4
```

Run the complete eight-image plus eight-video configuration matrix:

```bash
E1_SWEEP_ID=e1_full_sweep \
  bash examples/online_serving/disaggregated_encoder/run_e1_encoder_runtime_sweep.sh \
  all
```

The runner uses `disagg_1e1pd_no_bench.sh` unchanged, waits for the proxy,
runs one configuration, shuts down the stack, and validates its trace before
continuing. It refuses to overwrite an existing configuration directory.

Re-run aggregate analysis without launching servers:

```bash
python examples/online_serving/disaggregated_encoder/analyze_e1_encoder_runtime.py \
  --input-root "$VICST_WORKDIR/data/e1_results/e1_full_sweep" \
  --output-dir "$VICST_WORKDIR/data/e1_results/e1_full_sweep/analysis"
```

Equivalent runner command:

```bash
bash examples/online_serving/disaggregated_encoder/run_e1_encoder_runtime_sweep.sh \
  analyze \
  $VICST_WORKDIR/data/e1_results/e1_full_sweep \
  $VICST_WORKDIR/data/e1_results/e1_full_sweep/analysis
```

## Outputs and acceptance checks

Each configuration contains `provenance.env`, Git revision/status snapshots,
isolated server logs, `benchmark_manifest.json`, and a strict validation
analysis. The sweep-level `analysis/` directory contains:

- `raw_observations.csv` (formal observations only; warmups are excluded)
- `summary_by_token_config.csv` (`n`, mean, median, sample standard deviation,
  P25, P75, minimum, and maximum)
- `image_statistics.json` (Pearson r, Spearman rho, affine OLS, R-squared,
  raw observation count, unique token-count level count, and grouped-median
  robustness statistics)
- `video_statistics.json` (the same statistics for video chunks only)
- `image_scatter.png`
- `video_chunk_scatter.png`
- `analysis_report.json`

Image and video-chunk correlations are deliberately separate. A pooled
image-plus-video correlation is not produced as a primary result.

Each modality JSON retains Pearson, Spearman, affine OLS, and R-squared over
all raw observations. It additionally groups rows by `(modality,
resolution_label, fixed_t, visual_token_count)`, takes the median runtime in
each group, and reports the same four statistics over those grouped-median
points. The JSON records `n_raw_observations`,
`n_unique_token_count_levels`, and `n_grouped_points`, plus the actual grouped
points. This is an important robustness view for video: a smaller fixed `T'`
produces more chunks per request, so raw-observation statistics give those
configurations more weight. One median point per configuration/token-count
group prevents chunk multiplicity from dominating the robustness result while
leaving the raw result unchanged.

The analyzer uses Python standard-library implementations for ranking,
correlation, quantiles, and OLS. Plotting uses the already available
`matplotlib`; it fails with an explicit message if that dependency is absent
and must not install anything automatically.

Before accepting a sweep, confirm that analysis succeeds, the image report has
approximately eight unique token-count levels, every requested video has a
complete `chunk_idx=0..num_chunks-1` sequence, and the raw CSV retains the first
formal sample for cold-shape-effect inspection.

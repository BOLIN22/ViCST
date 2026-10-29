# EPD Multimodal Ablation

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

Required default media layout (media is not distributed with the source):

```text
data/mixed/images/warmup.jpg
data/mixed/images/test_0.jpg ... test_3.jpg
data/mixed/videos/test0.mp4
data/mixed/videos/resolution_sweep/test3_540p.mp4
```

Use `--data-root` to select the `data/` directory and `--output-root` to select
results storage. GPU runs require Linux and Bash. The publication-path tests
use only Python's standard library; their cache cases require Bash and skip
when it is unavailable.

This directory contains a reproducible A0--A5 cumulative ablation driver for the
1E/1PD multimodal EPD serving setup. The driver delegates service startup,
shutdown, cleanup, port checks, and per-run metadata to `run_epd_trials.py`.

The formal performance mode uses:

```bash
VLLM_DEEP_TRACE=0
VLLM_PREFILL_READY_STATE_COMPARE=0
VLLM_EPD_TRACE_PHASE_MARKER=1
```

Correctness mode stores results in a separate suite and enables deep trace plus
prefill-ready state comparison. Correctness-mode latency should not be compared
directly with performance-mode latency.

Current code note: `image_token_budget` admission does not use
`VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD`; the visual-token budget is the
effective admission constraint. A2 uses `VLLM_EPD_VIDEO_CHUNK_YIELD=1`,
`VLLM_EPD_VIDEO_CHUNK_YIELD_POLICY=none`, and
`VLLM_EPD_VIDEO_CHUNK_MAX_IMAGES_PER_YIELD=0`: this keeps chunk bootstrap and
continuation enabled while the scheduler fences waiting image requests at
no-admission video chunk boundaries.

Before non-dry runs, the driver checks that scripts, media paths, and selected
ports are valid. Dry runs print these preflight findings as warnings so a local
development machine does not need to contain the server data tree.

Resume support is configuration-level only. With `--resume`, a fully complete
configuration is skipped. A partially complete configuration is rejected with a
nonzero exit code rather than rerunning `--runs N` and creating too many runs.
Use a fresh suite directory for recovery after partial failures.

## Dry Run

```bash
python examples/online_serving/disaggregated_encoder/run_epd_ablation.py \
  --runs 1 \
  --dry-run
```

## Smoke Test

```bash
python examples/online_serving/disaggregated_encoder/run_epd_ablation.py \
  --runs 1 \
  --experiment-prefix ablation_540p_1v4i_smoke \
  --fail-fast
```

## Formal Performance Ablation

```bash
python examples/online_serving/disaggregated_encoder/run_epd_ablation.py \
  --runs 5 \
  --experiment-prefix ablation_540p_1v4i \
  --output-root "$VICST_WORKDIR/experiments" \
  --fail-fast
```

## Correctness-Mode Validation

```bash
python examples/online_serving/disaggregated_encoder/run_epd_ablation.py \
  --runs 1 \
  --experiment-prefix ablation_540p_1v4i_correctness \
  --output-root "$VICST_WORKDIR/experiments" \
  --correctness-mode \
  --fail-fast
```

## Analyze Existing Results Only

```bash
python examples/online_serving/disaggregated_encoder/analyze_epd_ablation.py \
  --suite-dir <suite-directory>
```

## Resume A Suite

```bash
python examples/online_serving/disaggregated_encoder/run_epd_ablation.py \
  --suite-dir <suite-directory> \
  --runs 5 \
  --resume
```

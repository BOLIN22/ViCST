# ViCST

Core source code for ViCST: mixed video/image inference with video encoder
chunking and image admission scheduling on a disaggregated multimodal serving
pipeline.

本仓库整理了 ViCST 的核心实现、A0–A5 消融实验及 E1–E3 分析工具。
代码以固定版本 vLLM 的源码覆盖层发布，包含安装应用步骤、源码映射和来源校验；
不包含模型权重、实验媒体或历史性能数据。

## What is included

ViCST builds on a **1 Encoder / 1 Prefill+Decode** deployment. Its implementation
targets `Qwen/Qwen2.5-VL-3B-Instruct` and combines:

- **Prefill-ready multimodal state transfer:** reuse encoder-side processing
  state on the prefill/decode side.
- **Video visual encoder chunking:** split the processor's temporal grid into
  chunks and resume encoding across scheduler iterations.
- **Image admission at chunk boundaries:** admit waiting image work using a
  visual-token budget, with a first-image progress exception for oversized
  requests.

The default A5 configuration targets 2,000 visual tokens per video chunk and a
1,000-token image admission budget. These are experiment configuration values,
not universal optimal settings. See [architecture and code map](docs/architecture.md)
for the implementation details and A0–A5 definitions.

## Source layout

```text
overlay/
  vllm/                         modified vLLM runtime modules
    v1/prefill_state.py          multimodal state serialization and validation
    v1/core/sched/scheduler.py   chunk continuation and image admission
    v1/worker/                  chunk execution and EC transfer integration
    model_executor/models/      Qwen2.5-VL visual encoder integration
  examples/online_serving/disaggregated_encoder/
                                launcher, proxy, benchmarks, E1–E3 analysis
  tests/v1/                     targeted ViCST regression tests
  plot_epd_timeline.py           timeline plotting utility
tools/
  apply_overlay.py              apply to a clean, pinned upstream checkout
  check_package.py              checksum and Python syntax checks
docs/
  architecture.md               mechanisms, source map, scope and limitations
  VALIDATION.md                 checks run for this source distribution
SOURCE_MANIFEST.json            source and packaged SHA-256 hashes
LICENSE / NOTICE               upstream license and modification attribution
```

`overlay/` contains complete replacement/new files, **not an independently
installable vLLM package**. Unchanged upstream dependencies come from the pinned
vLLM checkout below. It preserves all 21 modified runtime files from the source
snapshot, including changes committed before the final working-tree edits.

## Installation

Use Linux with NVIDIA CUDA-capable GPUs and a CUDA build environment compatible
with vLLM. The 1E/1PD launcher uses two GPUs; adjust `--gpu-e` and `--gpu-pd` to
your available devices and choose a model that fits their memory.

The collected A100 environment reported Python **3.10.19**, vLLM **0.17.1**,
PyTorch **2.10.0**, Transformers **4.57.6**, and NumPy **2.2.6**. This is environment
provenance, not a complete dependency lock file. The upstream source supplies
its build and runtime requirements.

### 1. Fetch the source and apply the overlay

Run these commands from a directory where `ViCST` and `vllm-vicst` can be siblings.
Access to this repository is required while it is private.

```bash
git clone https://github.com/BOLIN22/ViCST.git
git clone --depth 1 --branch v0.17.1 https://github.com/vllm-project/vllm.git vllm-vicst

python ViCST/tools/check_package.py
python ViCST/tools/apply_overlay.py --vllm-dir ./vllm-vicst --check-only
python ViCST/tools/apply_overlay.py --vllm-dir ./vllm-vicst
```

The upstream commit must be
`95c0f928cdeeaa21c4906e73cee6a156e1b3b995`. The application tool checks the source
checksums and requires a clean checkout before copying files. It does not
overwrite a checkout with existing local changes. Use a fresh checkout if you
need to apply the package again.

### 2. Install the modified checkout

In your CUDA/Python environment:

```bash
cd vllm-vicst
python -m pip install -e .
python -m pip install pytest matplotlib nvidia-ml-py
python -c 'import vllm; print(vllm.__file__)'
```

The editable install may compile CUDA extensions. Follow the
[pinned upstream installation guide](https://github.com/vllm-project/vllm/blob/v0.17.1/docs/getting_started/installation/gpu.cuda.inc.md)
for your CUDA/toolchain setup. Check that the printed module path belongs to
this modified checkout; an old `site-packages/vllm` copy can otherwise hide the
ViCST changes. All commands below run from the **modified vLLM checkout**.

## Prepare a small workload

Set a workspace directory and provide your own image/video files:

```bash
export VICST_WORKDIR="$PWD/vicst-workdir"
export DATA_ROOT="$VICST_WORKDIR/data"
export OUTPUT_ROOT="$VICST_WORKDIR/experiments"
mkdir -p "$DATA_ROOT/mixed/images" "$DATA_ROOT/mixed/videos/resolution_sweep"
```

The default mixed workload expects:

```text
data/mixed/images/warmup.jpg
data/mixed/images/test_0.jpg
data/mixed/images/test_1.jpg
data/mixed/images/test_2.jpg
data/mixed/images/test_3.jpg
data/mixed/videos/test0.mp4
data/mixed/videos/resolution_sweep/test3_540p.mp4
```

E1's resolution sweep also uses `test3_360p.mp4`. Paths and workloads can be
changed through the relevant script's CLI/environment options. Media are not
downloaded or generated by this repository. The encoder and prefill/decode
processes must be able to read the selected media and shared EC storage.

## Run an ablation

Start by checking the generated commands and preflight findings:

```bash
python examples/online_serving/disaggregated_encoder/run_epd_ablation.py \
  --only A0,A1,A5 --runs 1 \
  --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
  --gpu-e 0 --gpu-pd 1 --dry-run
```

A dry run does not establish GPU correctness or reproduce performance. Once the
media, model and environment are ready, remove `--dry-run` for a smoke run:

```bash
python examples/online_serving/disaggregated_encoder/run_epd_ablation.py \
  --only A0,A1,A5 --runs 1 \
  --experiment-prefix vicst_smoke \
  --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
  --gpu-e 0 --gpu-pd 1
```

Omit `--only` to run all A0–A5 configurations. Use multiple runs for a measured
comparison. Add `--correctness-mode` to enable deep tracing and state comparison;
keep these runs separate from performance measurements. The orchestrator gives
each run its own logs, phase markers and EC cache.

```bash
python examples/online_serving/disaggregated_encoder/analyze_epd_ablation.py \
  --suite-dir /path/to/completed-suite
```

Additional entry points:

| Experiment | Purpose | Guide / entry point |
| --- | --- | --- |
| A0–A5 | Cumulative mechanism ablation | [README_ablation.md](overlay/examples/online_serving/disaggregated_encoder/README_ablation.md) |
| E1 | Visual-token count versus visual encoder CUDA time | [E1_RUNBOOK.md](overlay/examples/online_serving/disaggregated_encoder/E1_RUNBOOK.md) |
| E2 | Image TTFT decomposition | [E2_RUNBOOK.md](overlay/examples/online_serving/disaggregated_encoder/E2_RUNBOOK.md) |
| E3 | Sustained mixed arrival load and GPU telemetry | [run_e3_sustained_load.py](overlay/examples/online_serving/disaggregated_encoder/run_e3_sustained_load.py) (`--help`) |

E1 uses synchronized CUDA timing and is intended for mechanism analysis; its
instrumented latency should not be used as ordinary serving performance.

E3's formal execution path retains historical installed-runtime hash checks and
assumes a physical `site-packages/vllm` directory. It can reject a fresh editable
installation or exact source/runtime matches for the two historical exceptions.
It is included for inspection and analysis; the A0–A5 driver above is the
portable starting point. E3 formal reproduction requires reconciling that
historical environment contract first.

## Tests

From the ViCST repository, the checksum check needs only Python. The standalone
test suite uses the Python standard library plus Bash for launcher checks:

```bash
python tools/check_package.py
python -m unittest discover \
  -s overlay/examples/online_serving/disaggregated_encoder -p 'test_*.py' -v
```

After installing the modified vLLM checkout and its test dependencies, run the
runtime regression tests there:

```bash
python -m pytest \
  tests/v1/ec_connector/unit/test_prefill_ready_state_transfer.py \
  tests/v1/ec_connector/unit/test_encoder_runtime_trace.py \
  tests/v1/ec_connector/unit/test_epd_ablation.py \
  tests/v1/ec_connector/unit/test_epd_trials_orchestrator.py \
  tests/v1/worker/test_gpu_model_runner_video_chunk_mixed.py
```

See [VALIDATION.md](docs/VALIDATION.md) for checks actually run during packaging,
including which full-runtime/GPU checks remain unverified.

## Scope and provenance

- This is a curated source snapshot collected on **2026-10-29**. Its source
  checkout HEAD was `5b12979556627fd5dfd6c1fdc9ec953c1a13f844`, with additional
  uncommitted changes. `SOURCE_MANIFEST.json` records original and packaged
  hashes. Core runtime modules are byte-for-byte copies; experiment paths and
  cache handling were adjusted for portability.
- The fast state-transfer path supports Qwen2.5-VL **video-only prompt content**.
  The mixed workload consists of separate image and video requests; it does
  not imply arbitrary multimodal content in one prompt is supported by that path.
- Chunking operates **after video decoding and preprocessing**, on the temporal
  grid of the visual encoder. It is not raw frame streaming. Chunk embeddings
  are assembled before transfer to prefill/decode; the implementation does not
  provide chunk-by-chunk prefill/decode pipelining.
- Chunk execution is limited to the implemented single-video, non-data-parallel
  vision path. See the runtime guards and architecture document for details.
- The historical E3 driver records two source/deployed-runtime exceptions
  (`ec_connector_model_runner_mixin.py` and `example_connector.py`). This package
  preserves the current source, not a reconstructed historical installed
  environment. No historical performance figures or end-to-end reproduction
  claims are made here.
- Model weights, media, private machine configuration, raw logs/results,
  duplicate backups and machine-bound E4/E5 comparison scripts are excluded.
  The empty source copy of the upstream scheduler test was excluded, leaving
  that upstream test intact when the overlay is applied.

## License

The included vLLM-derived code retains the upstream **Apache-2.0** license and
source notices. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights and
datasets retain their respective licenses and must be obtained separately.

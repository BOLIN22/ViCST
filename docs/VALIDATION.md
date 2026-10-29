# Packaging validation

Validation date: **2026-10-29**. These checks validate the curated source package
and CPU-side tooling; they are not a rerun of paper performance experiments.

## Completed checks

| Check | Result |
| --- | --- |
| Core source completeness against the source checkout's cumulative diff from v0.17.1 | All 21 changed runtime modules included |
| Core file SHA-256 comparison with the collected source | All 21 identical |
| Final overlay manifest | 50 files, each with a packaged SHA-256 |
| Python syntax parsing | 47 Python files parsed |
| Application to an official clean vLLM v0.17.1 checkout | Passed; copied files matched package hashes |
| Upstream scheduler test preservation | Original non-empty upstream file retained unchanged |
| Repeat application to the now-modified checkout | Correctly refused |
| Launcher and E1 shell syntax (`bash -n`) | Passed |
| A0/A1/A5 dry-run command construction | Passed |
| E2 synthetic pilot/formal analysis and run discovery checks | Passed |
| Selected CPU regression suite on Linux | **73 passed, 7 subtests passed; no skips** |
| Personal machine paths/private-network addresses/common credential pattern scan | No matches in the prepared publication files |

The Linux tests ran from an isolated temporary copy, using the existing A100
machine's Python 3.10 environment with `CUDA_VISIBLE_DEVICES=''`. No inference
service was launched. The original source checkout and installed runtime were
not modified, and the temporary copy was removed after testing.

## CPU suite

From `overlay/`, with the test dependencies available:

```bash
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q -rs -p no:cacheprovider --noconftest \
  examples/online_serving/disaggregated_encoder/test_disagg_epd_proxy_keepalive.py \
  examples/online_serving/disaggregated_encoder/test_sample_gpu_metrics.py \
  examples/online_serving/disaggregated_encoder/test_publication_paths.py \
  tests/v1/ec_connector/unit/test_epd_ablation.py \
  tests/v1/ec_connector/unit/test_epd_trials_orchestrator.py \
  tests/v1/ec_connector/unit/test_encoder_runtime_trace.py
```

This selection covers proxy connection lifecycle configuration, fake-NVML GPU
sampling, cache ownership, relocated media roots, ablation/orchestration logic,
and encoder trace records. It deliberately avoids importing the full upstream
test configuration; it does not substitute for the complete vLLM test suite.

## Packaging adjustments

- Eleven experiment code/document files use portable workspace defaults or
  revised path/cache handling. The E2 analyzer validates media against the
  data root recorded in the suite manifest.
- A new `test_publication_paths.py` checks relocated E2 inputs and launcher cache
  ownership, including refusal to clear a non-empty caller-selected cache.
- `test_epd_ablation.py` fixes test isolation: six tests that mock subprocess
  execution use a fixed platform-metadata fixture. Without it, Python 3.10 on
  Linux may invoke `uname -p` inside `platform.platform()`, which the benchmark
  subprocess mock incorrectly intercepts. Application behavior and test
  assertions are unchanged.
- The original source and packaged hashes are recorded separately. A null
  `source_sha256` identifies the newly added packaging test.

An initial Windows run exposed a Linux-specific test filename containing `:`
and skipped a POSIX process-group case. Both passed in the final Linux run.
The runtime source also retains an existing Python 3.12 invalid-escape warning
in a protocol docstring and two existing trailing-space lines in
`multimodal/inputs.py`; these were preserved to keep the core snapshot exact.

## Not run

- Full GPU inference, generation equivalence, or end-to-end latency/throughput
  measurements.
- `test_prefill_ready_state_transfer.py`,
  `test_gpu_model_runner_video_chunk_mixed.py`, or the full upstream scheduler
  suite in a rebuilt vLLM runtime.
- CUDA extension compilation or a complete fresh-environment vLLM installation.
- Historical E3 formal-runtime reproduction. Its source/runtime hash exceptions
  and installed-package assumptions remain documented in the README.

Model weights, workload media and historical result files are not part of this
distribution. Obtain and configure them before running the GPU experiments.

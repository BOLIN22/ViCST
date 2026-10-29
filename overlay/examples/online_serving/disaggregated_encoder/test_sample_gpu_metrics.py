"""CPU-only tests for the E3 external GPU telemetry sampler."""

import importlib.util
import io
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SAMPLER_PATH = Path(__file__).with_name("sample_gpu_metrics.py")
spec = importlib.util.spec_from_file_location("sample_gpu_metrics_under_test",
                                              SAMPLER_PATH)
assert spec is not None and spec.loader is not None
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)


class FakeClock:

    def __init__(self, now=10.0):
        self.now = now
        self.sleeps = []

    def perf_counter(self):
        return self.now

    def time(self):
        return 1000.0 + self.now

    def sleep(self, duration):
        assert duration > 0
        self.sleeps.append(duration)
        self.now += duration


class FakeNVML:

    class NVMLError_NotSupported(Exception):
        pass

    def __init__(self, clock=None, first_query_stall_s=0.0):
        self.clock = clock
        self.first_query_stall_s = first_query_stall_s
        self.initialized = 0
        self.shutdown = 0
        self.queried_indices = []
        self.util_calls = []
        self.power_unsupported = False

    def nvmlInit(self):
        self.initialized += 1

    def nvmlShutdown(self):
        self.shutdown += 1

    def nvmlDeviceGetHandleByIndex(self, index):
        self.queried_indices.append(index)
        return index

    def nvmlDeviceGetUUID(self, handle):
        return (f"GPU-{handle}".encode("ascii") if handle == 2
                else f"GPU-{handle}")

    def nvmlDeviceGetUtilizationRates(self, handle):
        self.util_calls.append(handle)
        if self.clock and self.first_query_stall_s and len(self.util_calls) == 1:
            self.clock.now += self.first_query_stall_s
        return SimpleNamespace(gpu=handle * 10, memory=handle * 5)

    def nvmlDeviceGetMemoryInfo(self, handle):
        return SimpleNamespace(used=handle * 1024 ** 2)

    def nvmlDeviceGetPowerUsage(self, handle):
        if self.power_unsupported and handle == 3:
            raise self.NVMLError_NotSupported()
        return handle * 1000


class RecordingWriter:

    def __init__(self):
        self.rows = []

    def writerow(self, row):
        self.rows.append(dict(row))


class RecordingOutput:

    def __init__(self):
        self.flushes = 0

    def flush(self):
        self.flushes += 1


class SamplerTests(unittest.TestCase):

    def test_gpu_mapping_initializes_and_closes_nvml(self):
        nvml = FakeNVML()
        with patch.object(sampler, "load_nvml", return_value=nvml):
            mapping = sampler.gpu_mapping(2, 3)
        self.assertEqual(nvml.queried_indices, [2, 3])
        self.assertEqual(nvml.initialized, 1)
        self.assertEqual(nvml.shutdown, 1)
        self.assertEqual(mapping, {
            "encoder": {"physical_index": 2, "uuid": "GPU-2"},
            "pd": {"physical_index": 3, "uuid": "GPU-3"},
        })
        with self.assertRaisesRegex(ValueError, "distinct physical GPUs"):
            sampler.mapped_devices(nvml, 2, 2)

    def test_metrics_and_unsupported_power(self):
        nvml = FakeNVML()
        nvml.power_unsupported = True
        mapping, handles = sampler.mapped_devices(nvml, 2, 3)
        encoder = sampler.metric_row(nvml, "encoder", mapping["encoder"],
                                     handles["encoder"], 1000.0, 10.0)
        pd = sampler.metric_row(nvml, "pd", mapping["pd"], handles["pd"],
                                1000.0, 10.0)
        self.assertEqual(encoder["utilization_gpu_pct"], 20)
        self.assertEqual(encoder["utilization_memory_pct"], 10)
        self.assertEqual(encoder["memory_used_mib"], 2)
        self.assertEqual(encoder["power_draw_w"], 2)
        self.assertIsNone(pd["power_draw_w"])
        self.assertEqual(set(encoder), set(sampler.FIELDS))

    def test_non_power_metric_failure_is_not_hidden(self):
        nvml = FakeNVML()
        mapping, handles = sampler.mapped_devices(nvml, 2, 3)
        with patch.object(nvml, "nvmlDeviceGetMemoryInfo",
                          side_effect=RuntimeError("NVML memory failed")):
            with self.assertRaisesRegex(RuntimeError, "NVML memory failed"):
                sampler.metric_row(nvml, "encoder", mapping["encoder"],
                                   handles["encoder"], 1000.0, 10.0)
        with patch.object(nvml, "nvmlDeviceGetUUID",
                          side_effect=RuntimeError("NVML UUID failed")):
            with self.assertRaisesRegex(RuntimeError, "NVML UUID failed"):
                sampler.mapped_devices(nvml, 2, 3)

    def test_deadline_advancement_skips_missed_grid_points(self):
        self.assertAlmostEqual(sampler.advance_deadline(10.2, 0.2, 10.25),
                               10.4)
        self.assertAlmostEqual(sampler.advance_deadline(10.2, 0.2, 10.95),
                               11.0)
        self.assertGreater(sampler.advance_deadline(10.2, 0.2, 10.4), 10.4)

    def test_shared_timestamp_one_flush_per_tick_and_no_backfill(self):
        clock = FakeClock()
        nvml = FakeNVML(clock, first_query_stall_s=0.95)
        mapping, handles = sampler.mapped_devices(nvml, 2, 3)
        writer, output = RecordingWriter(), RecordingOutput()
        sampler.sample_loop(nvml, mapping, handles, writer, output, 0.2,
                            lambda: False, clock=clock, max_ticks=3)
        self.assertEqual(len(writer.rows), 6)
        self.assertEqual(output.flushes, 3)
        self.assertEqual(nvml.util_calls, [2, 3, 2, 3, 2, 3])
        times = [row["monotonic_timestamp"] for row in writer.rows]
        self.assertEqual(times[::2], [10.0, 11.0, 11.2])
        self.assertEqual(times[0::2], times[1::2])
        self.assertEqual([row["epoch_timestamp"] for row in writer.rows[::2]],
                         [1010.0, 1011.0, 1011.2])
        self.assertEqual(len(clock.sleeps), 2)

    def test_sigterm_stop_and_main_shutdown(self):
        nvml = FakeNVML()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "gpu.csv"

            def simulate_sigterm(_nvml, _mapping, _handles, _writer, _output,
                                 _interval, should_stop):
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                self.assertTrue(should_stop())

            argv = ["sample_gpu_metrics.py", "--interval-ms", "200",
                    "--gpu-e", "2", "--gpu-pd", "3", "--output-csv",
                    str(output)]
            with patch.object(sys, "argv", argv), \
                 patch.object(sampler, "load_nvml", return_value=nvml), \
                 patch.object(sampler, "sample_loop", simulate_sigterm), \
                 patch.object(sys, "stdout", io.StringIO()) as stdout:
                self.assertEqual(sampler.main(), 0)
                self.assertIn('"gpu_mapping"', stdout.getvalue())
            self.assertEqual(nvml.initialized, 1)
            self.assertEqual(nvml.shutdown, 1)
            self.assertEqual(output.read_text(encoding="utf-8").splitlines()[0],
                             ",".join(sampler.FIELDS))


if __name__ == "__main__":
    unittest.main()

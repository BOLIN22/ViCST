"""CPU-only checks for publication paths and launcher cache ownership."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import analyze_e2_ttft_decomposition as e2


class PublicationPathTests(unittest.TestCase):
    def test_e2_uses_recorded_media_root(self):
        with tempfile.TemporaryDirectory(prefix="vicst_e2_") as directory:
            suite = e2.build_synthetic_suite(Path(directory), mode="pilot")
            manifest_path = suite / "e2_suite_manifest.json"
            manifest = e2.read_json(manifest_path)
            custom_root = "/research/vicst/data"
            manifest["workload"] = {"data_root": custom_root}
            e2.write_json(manifest_path, manifest)
            for cell in manifest["cells"]:
                benchmark = Path(cell["run_dir"]) / "results/benchmark.json"
                benchmark.write_text(benchmark.read_text(encoding="utf-8").replace(
                    e2.EXPECTED_DATA_ROOT_TEXT, custom_root), encoding="utf-8")
            _, images, _ = e2.parse_suite_images(suite, expected_mode="pilot")
            self.assertEqual(len(images), 12)
            # A relocated root is supported; inconsistent provenance is rejected.
            manifest["workload"]["data_root"] = "/different/data"
            e2.write_json(manifest_path, manifest)
            with self.assertRaisesRegex(e2.AnalysisError, "image directory"):
                e2.parse_suite_images(suite, expected_mode="pilot")


class LauncherCacheTests(unittest.TestCase):
    def setUp(self):
        self.bash = os.environ.get("VICST_TEST_BASH") or shutil.which("bash")
        if not self.bash:
            self.skipTest("Bash is required for launcher cache tests")
        self.temp = tempfile.TemporaryDirectory(prefix="vicst_cache_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        launcher = Path(__file__).with_name("disagg_1e1pd_no_bench.sh")
        source = launcher.read_text(encoding="utf-8")
        # Execute the real setup/cleanup, stopping before any GPU services launch.
        prefix = source.split("# Encoder worker", 1)[0]
        self.probe = self.root / "cache_probe.sh"
        self.probe.write_text(prefix + '\nexit 0\n', encoding="utf-8", newline="\n")

    def run_probe(self, cache=None):
        env = dict(os.environ, VICST_WORKDIR=self.work.as_posix())
        env.pop("EC_SHARED_STORAGE_PATH", None)
        env.pop("LOG_PATH", None)
        if cache is not None:
            env["EC_SHARED_STORAGE_PATH"] = cache.as_posix()
        return subprocess.run([self.bash, self.probe.as_posix()], env=env,
                              capture_output=True, text=True, timeout=30)

    def test_default_cache_is_private_and_cleaned(self):
        result = self.run_probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Using EC cache folder:", result.stdout)
        self.assertEqual(list((self.work / "cache").iterdir()), [])

    def test_explicit_empty_cache_is_retained(self):
        cache = self.root / "explicit"
        cache.mkdir()
        result = self.run_probe(cache)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(cache.is_dir())

    def test_nonempty_cache_is_rejected_without_deleting_content(self):
        cache = self.root / "valuable"
        cache.mkdir()
        sentinel = cache / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        result = self.run_probe(cache)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be empty", result.stderr)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()

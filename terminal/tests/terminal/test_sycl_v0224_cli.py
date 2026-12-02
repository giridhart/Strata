"""CLI & v0.2.24 smoke tests for the native SYCL strata engine binary."""
from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def _find_sycl_strata() -> Path | None:
    env_bin = os.environ.get("STRATA_SYCL_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for rel in ("build-sycl-v0224/strata", "build-sycl-v0223/strata", "build_sycl/strata"):
        p = ROOT / rel
        if p.is_file():
            return p
    return None


class TestSyclV0224Cli(unittest.TestCase):
    def test_sycl_strata_version_families_and_deterministic_help(self):
        exe = _find_sycl_strata()
        if exe is None:
            self.skipTest("no native SYCL strata binary built in workspace")

        ver = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=15)
        self.assertEqual(ver.returncode, 0)
        self.assertIn("0.1.72", ver.stdout)

        fam = subprocess.run([str(exe), "--families"], capture_output=True, text=True, timeout=15)
        self.assertEqual(fam.returncode, 0)
        self.assertIn("qwen4exp", fam.stdout)

        hlp = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=15)
        self.assertEqual(hlp.returncode, 0)
        help_text = hlp.stdout + hlp.stderr
        self.assertIn("--deterministic", help_text)
        self.assertIn("--loop-adapter", help_text)

    def test_sycl_strata_deterministic_startup_message(self):
        exe = _find_sycl_strata()
        if exe is None:
            self.skipTest("no native SYCL strata binary built in workspace")

        res = subprocess.run(
            [str(exe), "--deterministic", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0)
        self.assertIn("deterministic mode ON", res.stderr)

        env = dict(os.environ)
        env["STRATA_DETERMINISTIC"] = "1"
        res_env = subprocess.run(
            [str(exe), "--help"],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
        )
        self.assertEqual(res_env.returncode, 0)
        self.assertIn("deterministic mode ON", res_env.stderr)


if __name__ == "__main__":
    unittest.main()

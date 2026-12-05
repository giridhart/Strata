"""CLI smoke tests for the native SYCL strata, strata-inkling, and strata-ling32 binaries."""
from __future__ import annotations

import os
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def _engine_version() -> str:
    txt = (ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"project\(strata VERSION ([0-9]+(?:\.[0-9]+)*)", txt)
    assert m, "could not read engine version from engine/CMakeLists.txt"
    return m.group(1)


def _find_bin(env_var: str, rel_candidates: tuple[str, ...]) -> Path | None:
    env_bin = os.environ.get(env_var)
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for rel in rel_candidates:
        p = ROOT / rel
        if p.is_file():
            return p
    return None


def _find_sycl_strata() -> Path | None:
    return _find_bin(
        "STRATA_SYCL_BIN",
        ("build_q4exp_sycl/strata", "build_sycl_test/strata", "build-sycl-v0225/strata", "build-sycl-v0224/strata", "build_sycl/strata"),
    )


def _find_sycl_q4lite() -> Path | None:
    return _find_bin(
        "STRATA_SYCL_Q4LITE_BIN",
        ("build_q4lite_sycl/strata-q4-lite", "build-q4lite-sycl/strata-q4-lite"),
    )


def _find_sycl_inkling() -> Path | None:
    return _find_bin(
        "STRATA_SYCL_INKLING_BIN",
        (
            "build_sycl_test/src/inkling2/strata-inkling",
            "build-sycl-v0225/src/inkling2/strata-inkling",
            "build_sycl/src/inkling2/strata-inkling",
        ),
    )


def _find_sycl_ling32() -> Path | None:
    return _find_bin(
        "STRATA_SYCL_LING32_BIN",
        ("build_ling32_test/strata-ling32", "build-ling32/strata-ling32"),
    )


def _sycl_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    oneapi_dirs = [
        Path("/opt/intel/oneapi/tcm/latest/lib"),
        Path("/opt/intel/oneapi/umf/latest/lib"),
        Path("/opt/intel/oneapi/compiler/latest/lib"),
        Path("/opt/intel/oneapi/compiler/latest/opt/compiler/lib"),
    ]
    existing = [str(d) for d in oneapi_dirs if d.is_dir()]
    if existing:
        cur = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in cur.split(os.pathsep) if p]
        add = [d for d in existing if d not in parts]
        if add:
            env["LD_LIBRARY_PATH"] = os.pathsep.join([*add, *parts]) if parts else os.pathsep.join(add)
    if extra:
        env.update(extra)
    return env


class TestSyclV0224Cli(unittest.TestCase):
    def test_sycl_strata_version_families_and_deterministic_help(self):
        exe = _find_sycl_strata()
        if exe is None:
            self.skipTest("no native SYCL strata binary built in workspace")

        env = _sycl_env()
        ver = subprocess.run([str(exe), "--version"], capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(ver.returncode, 0)
        self.assertIn(_engine_version(), ver.stdout)

        fam = subprocess.run([str(exe), "--families"], capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(fam.returncode, 0)
        self.assertIn("qwen4exp", fam.stdout)

        hlp = subprocess.run([str(exe), "--help"], capture_output=True, text=True, env=env, timeout=15)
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
            env=_sycl_env(),
            timeout=15,
        )
        self.assertEqual(res.returncode, 0)
        self.assertIn("deterministic mode ON", res.stderr)

        res_env = subprocess.run(
            [str(exe), "--help"],
            capture_output=True,
            text=True,
            env=_sycl_env({"STRATA_DETERMINISTIC": "1"}),
            timeout=15,
        )
        self.assertEqual(res_env.returncode, 0)
        self.assertIn("deterministic mode ON", res_env.stderr)

    def test_sycl_inkling_version_and_help(self):
        exe = _find_sycl_inkling()
        if exe is None:
            self.skipTest("no SYCL strata-inkling binary built in workspace")

        env = _sycl_env()
        ver = subprocess.run([str(exe), "--version"], capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(ver.returncode, 0)
        self.assertIn(_engine_version(), ver.stdout)

        hlp = subprocess.run([str(exe), "--help"], capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(hlp.returncode, 0)
        help_text = hlp.stdout + hlp.stderr
        self.assertIn("--turbo", help_text)

    def test_sycl_ling32_version_and_help(self):
        exe = _find_sycl_ling32()
        if exe is None:
            self.skipTest("no SYCL strata-ling32 binary built in workspace")

        env = _sycl_env()
        ver = subprocess.run([str(exe), "--version"], capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(ver.returncode, 0)
        self.assertIn(_engine_version(), ver.stdout)

        usage = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=15)
        self.assertIn("usage: strata-ling32", usage.stdout + usage.stderr)

    def test_sycl_q4lite_version_and_b580_cli(self):
        exe = _find_sycl_q4lite()
        if exe is None:
            self.skipTest("no SYCL strata-q4-lite binary built in workspace")

        env = _sycl_env()
        ver = subprocess.run([str(exe), "--version"], capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(ver.returncode, 0)
        self.assertIn("strata-q4-lite", ver.stdout)
        self.assertIn(_engine_version(), ver.stdout)

        # Verify B580 VRAM budgeting & serve flags parse without unknown-option errors
        res = subprocess.run(
            [str(exe), "--vram-budget", "10.5", "--vram-reserve", "1536", "--embed-host", "auto",
             "--expert-frac", "0.8", "--pack-trunk", "auto", "--serve", "--version"],
            capture_output=True, text=True, env=env, timeout=15,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("strata-q4-lite", res.stdout)


if __name__ == "__main__":
    unittest.main()

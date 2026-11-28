"""Run ctest and report every failing test as a GitHub Actions annotation.

    python scripts/ci_ctest.py <preset> [extra ctest arguments]

The full ctest output is printed as usual. For each failed test the
executable is run once more on its own with QtTest's `-o <file>,txt`
(QtTest does not always write to a captured stdout on Windows runners), and
the relevant lines (FAIL/assert locations, compared values, the end of the
output) are emitted as an `::error` workflow command, so the cause is
visible on the run's summary page without opening the log. Outside GitHub
Actions the annotations are plain lines. The exit code is ctest's.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

INTERESTING = re.compile(r"FAIL!|XPASS|Loc: |Actual|Expected|QFATAL|QWARN|  got |  want|error|Exception|Totals:")


def escape(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def summary(output: str, limit: int = 3500) -> str:
    lines = output.splitlines()
    picked = [line for line in lines if INTERESTING.search(line) and "propagateSizeHints" not in line]
    tail = lines[-12:]
    text = "\n".join(picked[:40] + ["..."] + tail)
    return text[-limit:]


def test_commands(preset: str) -> dict[str, dict]:
    """name -> {"command": [...], "env": {...}, "cwd": ...} from ctest's JSON."""
    proc = subprocess.run(["ctest", "--preset", preset, "--show-only=json-v1"], capture_output=True, text=True)
    out: dict[str, dict] = {}
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return out
    for test in data.get("tests", []):
        env = dict(os.environ)
        cwd = None
        for prop in test.get("properties", []):
            if prop.get("name") == "ENVIRONMENT":
                for item in prop.get("value", []):
                    key, _, value = item.partition("=")
                    env[key] = value
            elif prop.get("name") == "WORKING_DIRECTORY":
                cwd = prop.get("value")
        out[test.get("name", "")] = {"command": test.get("command", []), "env": env, "cwd": cwd}
    return out


def rerun(spec: dict) -> str:
    """Run a QtTest executable once more and return its txt log (plus stderr)."""
    if not spec.get("command"):
        return ""
    log = Path(tempfile.gettempdir()) / f"qtest-{os.getpid()}-{abs(hash(spec['command'][0]))}.txt"
    try:
        proc = subprocess.run([*spec["command"], "-o", f"{log},txt"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=spec["env"], cwd=spec["cwd"], timeout=900)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"rerun failed: {exc}"
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    return f"{text}\n{proc.stdout}\n{proc.stderr}\nexit code {proc.returncode}"


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: ci_ctest.py <preset> [ctest args]")
    preset, extra = sys.argv[1], sys.argv[2:]
    junit = Path(tempfile.gettempdir()) / f"ctest-{preset}-{os.getpid()}.xml"
    cmd = ["ctest", "--preset", preset, "--output-junit", str(junit), *extra]
    print("+", " ".join(cmd), flush=True)
    code = subprocess.call(cmd)
    if code == 0:
        return 0
    try:
        root = ET.parse(junit).getroot()
    except (OSError, ET.ParseError) as exc:
        print(f"::error title=ctest::ctest failed with {code}; no JUnit report ({exc})")
        return code
    commands = test_commands(preset)
    failed = 0
    for case in root.iter("testcase"):
        status = case.get("status", "")
        failure = case.find("failure")
        if failure is None and status in ("run", "pass", "passed", "notrun", "disabled", ""):
            continue
        failed += 1
        name = case.get("name", "?")
        out = case.findtext("system-out") or ""
        if not re.search(r"FAIL!|QFATAL", out):
            out = rerun(commands.get(name, {})) or out
            print(f"----- {name} (rerun) -----\n{out}", flush=True)
        print(f"::error title=ctest {name}::{escape(summary(out))}", flush=True)
    if not failed:
        print(f"::error title=ctest::ctest failed with exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())

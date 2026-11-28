"""Run ctest and report every failing test as a GitHub Actions annotation.

    python scripts/ci_ctest.py <preset> [extra ctest arguments]

The full ctest output is printed as usual. For each failed test the
relevant lines (QtTest FAIL/assert locations, compared values, the end of
the output) are additionally emitted as an `::error` workflow command, so
the cause is visible on the run's summary page without opening the log.
Outside GitHub Actions the annotations are plain lines. The exit code is
ctest's.
"""

from __future__ import annotations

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
    picked = [line for line in lines if INTERESTING.search(line)]
    tail = lines[-15:]
    text = "\n".join(picked[:40] + ["..."] + tail)
    return text[-limit:]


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
    failed = 0
    for case in root.iter("testcase"):
        status = case.get("status", "")
        failure = case.find("failure")
        if failure is None and status in ("run", "pass", "passed", "notrun", "disabled", ""):
            continue
        failed += 1
        name = case.get("name", "?")
        out = case.findtext("system-out") or ""
        if not INTERESTING.search(out):
            # Some ctest versions leave <system-out> empty: run the test again
            # on its own and take its output directly.
            rerun = subprocess.run(["ctest", "--preset", preset, "-R", f"^{re.escape(name)}$", "--output-on-failure", *extra],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
            out = rerun.stdout + "\n" + rerun.stderr
            print(out, flush=True)
        print(f"::error title=ctest {name}::{escape(summary(out))}", flush=True)
    if not failed:
        print(f"::error title=ctest::ctest failed with exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())

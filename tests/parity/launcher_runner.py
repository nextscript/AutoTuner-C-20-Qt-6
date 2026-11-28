"""Run the unmodified auto_tuner.main() with the native launcher's test hooks.

    python launcher_runner.py <args...>

Environment hooks (identical meaning for the native `autotuner-cli` binary):
  AUTOTUNER_SYSTEM_JSON=<file>  detect_system() returns this SystemInfo
  AUTOTUNER_TEST_STDIN_TTY=1    sys.stdin.isatty() reports True
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

REPO = python_repo()
sys.path.insert(0, str(REPO))

import auto_tuner  # noqa: E402
import hardware  # noqa: E402

system_file = os.environ.get("AUTOTUNER_SYSTEM_JSON")
if system_file:
    data = json.loads(Path(system_file).read_text(encoding="utf-8"))
    gpus = [hardware.GPUInfo(**g) for g in data.pop("gpus", [])]
    ignored = [hardware.GPUInfo(**g) for g in data.pop("ignored_gpus", [])]

    def _fixed_system(*_args, **_kwargs):
        return hardware.SystemInfo(**data, gpus=list(gpus), ignored_gpus=list(ignored))

    auto_tuner.detect_system = _fixed_system

if os.environ.get("AUTOTUNER_TEST_STDIN_TTY") == "1":
    sys.stdin.isatty = lambda: True  # type: ignore[method-assign]

try:
    code = auto_tuner.main(sys.argv[1:])
except SystemExit as exc:  # argparse --help/--version/errors
    code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
sys.stdout.flush()
sys.exit(code)

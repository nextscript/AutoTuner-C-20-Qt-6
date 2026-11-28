"""Locate the checkout of the Python project for the golden-trace generators.

Development-time helper (the native product never runs Python). The Python
project is the test oracle; it lives in its own repository. Order:
  1. environment variable AUTOTUNER_PYTHON_REPO
  2. ../Auto-Tuner next to this repository
"""

from __future__ import annotations

import os
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[2]


def python_repo() -> Path:
    env = os.environ.get("AUTOTUNER_PYTHON_REPO", "").strip()
    repo = Path(env) if env else NATIVE.parent / "Auto-Tuner"
    repo = repo.resolve()
    if not (repo / "tuner.py").is_file():
        raise SystemExit(f"error: {repo} is not a checkout of the Python project "
                         "(set AUTOTUNER_PYTHON_REPO)")
    # Child processes (launcher_runner.py) inherit the same checkout.
    os.environ["AUTOTUNER_PYTHON_REPO"] = str(repo)
    return repo

"""Copy the shared data files of the Python project into resources/.

Development-time tool (the native product never runs Python). The native
build is self-contained: model profiles, themes, languages, icons and the
product version live in this repository under resources/. They originate
from the Python project (https://github.com/DaWasteh/Auto-Tuner) and are
refreshed with this script whenever upstream changes them.

Copied:
  <python-repo>/settings/*.yaml           -> resources/settings/
  <python-repo>/assets/themes/*.json      -> resources/assets/themes/
  <python-repo>/assets/languages/*.json   -> resources/assets/languages/
  <python-repo>/assets/AutoTuner.{ico,png}-> resources/assets/
  <python-repo>/LICENSE                   -> resources/LICENSE-upstream.txt

The product version is NOT mirrored: the port has its own version line
(project(VERSION) in CMakeLists.txt).

Files that no longer exist upstream are removed from the target folders, so
resources/ is an exact mirror. Nothing in the Python repository is changed.

Usage: python scripts/sync_upstream_resources.py [--python-repo PATH] [--check]
  --python-repo  checkout of the Python project (default: ../Auto-Tuner)
  --check        only report differences, exit 1 if resources/ is out of date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

NATIVE = Path(__file__).resolve().parent.parent
TARGET = NATIVE / "resources"

# (source folder relative to the Python repo, glob, target folder relative to resources/)
MIRRORS = [
    ("settings", "*.yaml", "settings"),
    ("assets/themes", "*.json", "assets/themes"),
    ("assets/languages", "*.json", "assets/languages"),
]
SINGLE_FILES = [
    ("assets/AutoTuner.ico", "assets/AutoTuner.ico"),
    ("assets/AutoTuner.png", "assets/AutoTuner.png"),
    ("LICENSE", "LICENSE-upstream.txt"),
]


def plan(repo: Path) -> list[tuple[str, Path, bytes | None]]:
    """Return (action, target, content) for every needed change."""
    changes: list[tuple[str, Path, bytes | None]] = []

    def want(target: Path, content: bytes) -> None:
        if not target.exists() or target.read_bytes() != content:
            changes.append(("write", target, content))

    for src_rel, pattern, dst_rel in MIRRORS:
        src_dir = repo / src_rel
        if not src_dir.is_dir():
            raise SystemExit(f"error: {src_dir} not found")
        dst_dir = TARGET / dst_rel
        names = set()
        for src in sorted(src_dir.glob(pattern)):
            names.add(src.name)
            want(dst_dir / src.name, src.read_bytes())
        if dst_dir.is_dir():
            for old in sorted(dst_dir.glob(pattern)):
                if old.name not in names:
                    changes.append(("delete", old, None))
    for src_rel, dst_rel in SINGLE_FILES:
        src = repo / src_rel
        if not src.is_file():
            raise SystemExit(f"error: {src} not found")
        want(TARGET / dst_rel, src.read_bytes())
    return changes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python-repo", type=Path, default=NATIVE.parent / "Auto-Tuner")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    repo = args.python_repo.resolve()
    if not (repo / "autotuner_version.py").is_file():
        print(f"error: {repo} is not a checkout of the Python project", file=sys.stderr)
        return 2

    changes = plan(repo)
    for action, target, _ in changes:
        print(f"{action:6} {target.relative_to(NATIVE).as_posix()}")
    if args.check:
        print("resources/ is up to date" if not changes else f"{len(changes)} file(s) out of date")
        return 1 if changes else 0
    for action, target, content in changes:
        if action == "delete":
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content or b"")
    print(f"{len(changes)} change(s) from {repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

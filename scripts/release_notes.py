"""Print the changelog entry of one version from README.md (release notes).

    python scripts/release_notes.py 5.6.4 > notes.md

The changelog is the last section of README.md ("## Changelog"); every
release has a heading "### <version> - <date>". The text up to the next
version heading becomes the GitHub release description. Exits with status 1
when the version has no entry, so a release cannot go out without notes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def notes(version: str, text: str) -> str:
    try:
        changelog = text[text.index("\n## Changelog"):]
    except ValueError:
        raise SystemExit("README.md has no '## Changelog' section") from None
    heading = re.compile(r"^### \[?v?(\d+(?:\.\d+)*)\]?.*$", re.MULTILINE)
    matches = list(heading.finditer(changelog))
    for i, m in enumerate(matches):
        if m.group(1) == version:
            end = matches[i + 1].start() if i + 1 < len(matches) else len(changelog)
            body = changelog[m.end():end]
            # A following "## " section (if any) ends the changelog.
            body = re.split(r"^## ", body, maxsplit=1, flags=re.MULTILINE)[0]
            return body.strip() + "\n"
    raise SystemExit(f"README.md changelog has no entry for version {version}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: release_notes.py <version>")
    # Always UTF-8 (the Windows console code page cannot encode every character).
    sys.stdout.buffer.write(notes(sys.argv[1], README.read_text(encoding="utf-8")).encode("utf-8"))

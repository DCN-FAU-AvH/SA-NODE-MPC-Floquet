"""Fail if any figure script bypasses figstyle.panels (uniform axes geometry)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
FIG_DIR = CODE / "figures"

FORBIDDEN = [
    (r"plt\.subplots\(", "bare plt.subplots (use figstyle.panels)"),
    (r"plt\.figure\(", "bare plt.figure (use figstyle.panels)"),
    (r"figsize\s*=", "explicit figsize (geometry comes from figstyle)"),
]


def main() -> int:
    bad = []
    for py in sorted(FIG_DIR.glob("[!_]*.py")):
        text = py.read_text()
        for pat, what in FORBIDDEN:
            for m in re.finditer(pat, text):
                line = text[: m.start()].count("\n") + 1
                bad.append(f"{py.name}:{line}: {what}")
        if "figstyle" not in text:
            bad.append(f"{py.name}: does not import figstyle")
    if bad:
        print("check_aspect FAILED:")
        for b in bad:
            print("  " + b)
        return 1
    print(f"check_aspect OK ({len(list(FIG_DIR.glob('[!_]*.py')))} scripts scanned)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

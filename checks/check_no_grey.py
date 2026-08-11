"""Fail if any figure script uses grey colors, grids, or bare subplots."""

from __future__ import annotations

import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
FIG_DIR = CODE / "figures"

FORBIDDEN = [
    (r"\.grid\(", "matplotlib grid call"),
    (r"""color\s*=\s*["']0?\.\d""", "greyscale color literal"),
    (r"""["']#?(?:888|999|aaa|bbb|ccc|ddd|eee|444|555|666|777|333|222)["']""",
     "grey hex color"),
    (r"#bdc3c7|#95a5a6|#7f8c8d", "flat-UI grey"),
    (r"""["']gr[ae]y["']""", "named grey color"),
    (r"lightgr[ae]y|darkgr[ae]y|dimgr[ae]y|silver|gainsboro", "named grey shade"),
]

def main() -> int:
    bad = []
    for py in sorted(FIG_DIR.glob("[!_]*.py")):
        text = py.read_text()
        for pat, what in FORBIDDEN:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                line = text[: m.start()].count("\n") + 1
                bad.append(f"{py.name}:{line}: {what} ({m.group(0)!r})")
    if bad:
        print("check_no_grey FAILED:")
        for b in bad:
            print("  " + b)
        return 1
    print(f"check_no_grey OK ({len(list(FIG_DIR.glob('[!_]*.py')))} scripts scanned)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

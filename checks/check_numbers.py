"""Verify macro consistency: every \\Num... macro used in main.tex is
defined in paper/generated/numbers.tex, and report unused definitions."""

from __future__ import annotations

import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
PAPER = CODE.parent / "paper"


def main() -> int:
    tex_path = PAPER / "main.tex"
    if not tex_path.exists():
        print("check_numbers skipped: no manuscript next to this repository")
        return 0
    tex = tex_path.read_text()
    gen_path = PAPER / "generated" / "numbers.tex"
    if not gen_path.exists():
        print("check_numbers FAILED: generated/numbers.tex missing")
        return 1
    gen = gen_path.read_text()

    used = set(re.findall(r"\\(Num[A-Za-z]+)", tex))
    defined = set(re.findall(r"\\newcommand\{\\(Num[A-Za-z]+)\}", gen))

    missing = sorted(used - defined)
    unused = sorted(defined - used)

    ok = True
    if missing:
        ok = False
        print("check_numbers FAILED: macros used in main.tex but not defined:")
        for m in missing:
            print("  \\" + m)
    if unused:
        print("note: defined but unused macros (harmless):")
        for m in unused:
            print("  \\" + m)
    if ok:
        print(f"check_numbers OK ({len(used)} macros used, all defined)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

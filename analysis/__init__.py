"""Numerical summaries and reproducible, headless figures for Section 5."""

import os

# Use the bundled DejaVu Sans and STIX fonts on both workstations and clusters.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")

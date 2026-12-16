"""Compare LightGBM, the GRU and the Temporal Transformer on the validation split (FL-14).

A thin wrapper so the comparison can be run as a script; ``make compare`` calls the same
code through ``python -m fraudlens.training.compare``. See that module for the options.
"""

from __future__ import annotations

from fraudlens.training.compare import main

if __name__ == "__main__":
    raise SystemExit(main())

"""Write a synthetic Lending Club style CSV: ``python -m scripts.make_synthetic_csv out.csv [n_rows]``."""

from __future__ import annotations

import sys
from pathlib import Path

from src.synthetic import make_loans


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/synthetic_accepted.csv")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    out.parent.mkdir(parents=True, exist_ok=True)
    make_loans(n, seed=7).to_csv(out, index=False)
    print(f"wrote {n} synthetic loans to {out}")


if __name__ == "__main__":
    main()

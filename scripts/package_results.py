"""Zip the small result files: reports, figures, freeze file, access log, leakage audit, README and executed notebooks. No row-level data."""

from __future__ import annotations

import zipfile

from scripts._common import setup
from src.config import REPO_ROOT


def main() -> None:
    _, work = setup()
    out = work / "results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted((work / "reports").rglob("*")):
            if path.is_file() and path.suffix != ".parquet":
                z.write(path, path.relative_to(work))
        extras = [
            REPO_ROOT / "docs" / "leakage_audit.md",
            REPO_ROOT / "README.md",
            *sorted((REPO_ROOT / "notebooks").glob("0[1-4]_*.ipynb")),
        ]
        for path in extras:
            if path.is_file():
                z.write(path, path.relative_to(REPO_ROOT))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

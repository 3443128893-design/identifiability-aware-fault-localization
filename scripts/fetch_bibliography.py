"""Fetch BibTeX records for the verified DOI literature matrix."""

from __future__ import annotations

import csv
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "docs" / "literature_matrix.csv"
OUTPUT = ROOT / "docs" / "references.bib"


def doi_bibtex(doi: str) -> str:
    request = urllib.request.Request(
        f"https://doi.org/{doi}",
        headers={
            "Accept": "application/x-bibtex",
            "User-Agent": "gridfault-research/0.1 (academic reproducibility)",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read().decode("utf-8").strip()


def main() -> None:
    entries: list[str] = []
    with MATRIX.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            identifier = row["doi_or_id"]
            if not identifier.startswith("10."):
                continue
            entry = doi_bibtex(identifier)
            entries.append(f"% {row['id']}\n{entry}")
            print(f"Fetched {row['id']}: {identifier}")
            time.sleep(0.2)
    OUTPUT.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()

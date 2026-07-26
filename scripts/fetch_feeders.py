"""Download pinned public feeder inputs and write a SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "external" / "ieee123"
SOURCE_ROOT = (
    "https://sourceforge.net/p/electricdss/code/4166/tree/"
    "trunk/Version8/Distrib/IEEETestCases/123Bus"
)
FILES = (
    "BusCoords.dat",
    "IEEE123Loads.DSS",
    "IEEE123Master.dss",
    "IEEE123Regulators.DSS",
    "IEEE123Switches.dss",
    "IEEELineCodes.DSS",
    "Run_IEEE123Bus.DSS",
)


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "gridfault-research/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 200:
            raise RuntimeError(f"Download failed with HTTP {response.status}: {url}")
        return response.read()


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "source_revision": 4166,
        "source_root": SOURCE_ROOT,
        "files": {},
    }

    for filename in FILES:
        url = f"{SOURCE_ROOT}/{filename}?format=raw"
        payload = download(url)
        if b"<!DOCTYPE html" in payload[:500]:
            raise RuntimeError(f"Received HTML instead of feeder data: {url}")
        (DESTINATION / filename).write_bytes(payload)
        manifest["files"][filename] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "url": url,
        }
        print(f"Downloaded {filename}: {len(payload):,} bytes")

    manifest_path = DESTINATION / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()


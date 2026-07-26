"""Download the pinned official EPRI/OpenDSS IEEE 8500-node feeder inputs."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "external" / "ieee8500"
SOURCE_ROOT = (
    "https://sourceforge.net/p/electricdss/code/4166/tree/"
    "trunk/Version8/Distrib/IEEETestCases/8500-Node"
)
FILES = (
    "Master.dss",
    "LineCodes2.DSS",
    "Triplex_Linecodes.dss",
    "Lines.dss",
    "Transformers.dss",
    "LoadXfmrCodes.dss",
    "Triplex_Lines.DSS",
    "Loads.dss",
    "Capacitors.dss",
    "CapControls.DSS",
    "Regulators.dss",
    "Buscoords.dss",
)


def download(url: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "gridfault-research/0.1"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        if response.status != 200:
            raise RuntimeError(f"Download failed with HTTP {response.status}: {url}")
        payload = response.read()
    if b"<!DOCTYPE html" in payload[:500]:
        raise RuntimeError(f"Received HTML instead of feeder data: {url}")
    return payload


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "source_revision": 4166,
        "source_root": SOURCE_ROOT,
        "feeder": "IEEE 8500-node test feeder, balanced-load case",
        "files": {},
    }
    for filename in FILES:
        url = f"{SOURCE_ROOT}/{filename}?format=raw"
        payload = download(url)
        (DESTINATION / filename).write_bytes(payload)
        manifest["files"][filename] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "url": url,
        }
        print(f"Downloaded {filename}: {len(payload):,} bytes")
    path = DESTINATION / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

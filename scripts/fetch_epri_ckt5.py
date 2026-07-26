"""Download the pinned official EPRI Circuit 5 OpenDSS inputs."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "external" / "epri_ckt5"
SOURCE_ROOT = (
    "https://sourceforge.net/p/electricdss/code/4166/tree/"
    "trunk/Version8/Distrib/EPRITestCircuits/ckt5"
)
FILES = (
    "Buscoords_ckt5.dss",
    "Capacitors_ckt5.dss",
    "Generators_ckt5.dss",
    "LineCodes_ckt5.dss",
    "LineGeometry_ckt5.dss",
    "Lines_ckt5.dss",
    "Loads_ckt5.dss",
    "Loadshapes_ckt5.dss",
    "Master_ckt5.dss",
    "Monitors_ckt5.dss",
    "Regulators_ckt5.dss",
    "Transformers_ckt5.dss",
    "WireData_ckt5.dss",
    "XFR_Loads_ckt5.dss",
)


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "source_revision": 4166,
        "source_root": SOURCE_ROOT,
        "files": {},
    }
    for filename in FILES:
        url = f"{SOURCE_ROOT}/{filename}?format=raw"
        request = urllib.request.Request(
            url, headers={"User-Agent": "gridfault-research/0.1"}
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = response.read()
        if b"<!DOCTYPE html" in payload[:500]:
            raise RuntimeError(f"Received HTML for {filename}")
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

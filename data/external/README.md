# External feeder inputs

This directory contains public test-feeder inputs required to reproduce the
experiments. Each feeder directory must contain a machine-readable manifest with
the exact source URL, source revision, file size, and SHA-256 digest.

The IEEE 123-bus OpenDSS implementation is downloaded from the EPRI OpenDSS
SourceForge repository by `scripts/fetch_feeders.py`. The files must not be
silently edited. Project-specific modifications belong in generated scenario
files under `data/interim/` and must refer back to the original manifest.

The IEEE 33-bus feeder will be added only after its numerical data and original
literature source have been independently checked. It is not treated as an
official IEEE PES test feeder merely because it is commonly called “IEEE 33”.


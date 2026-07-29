# Identifiability-aware hierarchical fault localization

Reproducibility package for the manuscript:

> **Identifiability-aware hierarchical fault localization under sparse sensing: Topology-coverage placement and cross-feeder validation**

The repository contains the experiment configurations, frozen protocols, Python implementation, feeder source manifests, sensor placements, machine-readable result tables, and manuscript figures used in the study. The experiments cover the IEEE 123-node and 8500-node feeders and EPRI Circuits 5 and 7.

## Repository status

This repository is the author-approved reproducibility package for public archival. The version-specific Zenodo DOI is [10.5281/zenodo.21650673](https://doi.org/10.5281/zenodo.21650673).

## Contents

- `configs/`: development, external-test, and locked-test configurations.
- `scripts/`: data generation, placement, evaluation, and plotting entry points.
- `src/gridfault/`: reusable scenario-generation code.
- `results/`: machine-readable metrics, summaries, placements, and protocol freezes.
- `data/external/`: source manifests and download information for public feeder inputs.
- `docs/`: experimental protocol, theoretical notes, novelty positioning, and bibliography.
- `figures/`: PDF/SVG vector masters and publication-resolution previews of the seven manuscript figures.
- `tests/`: automated project and scenario checks.

## External feeder data

Third-party OpenDSS feeder files are not redistributed in this release candidate. Each feeder manifest records its source, revision, file size, and SHA-256 digest. The corresponding fetch scripts download the official public inputs. This separation avoids silently modifying or relicensing third-party files.

## Environment

Python 3.12 is required. From a clean virtual environment:

```powershell
python -m pip install -e ".[analysis,dev]"
pytest
```

The direct package versions used for the reported runs are recorded in `requirements-lock.txt`. Individual result files and protocol freezes should be treated as the primary record of the reported experiment settings.

## Reproduction outline

1. Fetch and verify the public feeder inputs with the relevant `scripts/fetch_*.py` entry points.
2. Generate the feeder-specific OpenDSS datasets using the matching `scripts/generate_*.py` script.
3. Recreate topology-only zones and sensor placements with the `scripts/build_*.py` entry points.
4. Run the development, preregistered external, and locked evaluations with the corresponding `scripts/evaluate_*.py` entry points.
5. Regenerate the core manuscript figures with `scripts/plot_manuscript_figures.py` and the engineering-distance/observability audit with `scripts/plot_phase10_engineering_ablation.py`.

The chronological protocol and the distinction between development and locked evaluations are described in `docs/experiment_protocol.md` and the frozen TOML/JSON records.

## Authors

- Weidong Xiang, Zhanjiang University of Science and Technology
- Yandi Zhang, Zhanjiang University of Science and Technology

Corresponding author: Weidong Xiang (`18963911774@163.com`).

## Citation and DOI

Citation metadata are provided in `CITATION.cff`. Cite the version-specific Zenodo DOI when reproducing the reported manuscript results.

Repository: <https://github.com/3443128893-design/identifiability-aware-fault-localization>

Version archive: <https://doi.org/10.5281/zenodo.21650673>

## License

Source code is released under the MIT License (`LICENSE`). The authors' original result tables, figures, documentation, and repository metadata are released under CC BY 4.0 (`LICENSE-DATA`). Third-party feeder inputs are not redistributed or relicensed.

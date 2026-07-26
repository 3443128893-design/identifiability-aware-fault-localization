# Journal figure verification

All seven figures were regenerated from frozen project artifacts at a final double-column width of approximately 183 mm. Each figure is available as an editable PDF/SVG vector master and a 600-dpi PNG manuscript preview.

## Scientific claims and source artifacts

1. **Method and leakage control.** Encodes the manuscript's five information-flow layers and the frozen development-to-test protocol; it contains no quantitative result.
2. **Circuit 7 topology-aware sensing.** Uses `results/epri_ckt7_topology_zones.json`, `results/epri_ckt7_final_placements.json`, and the pinned Circuit 7 coordinate/line files.
3. **Sensor-budget sensitivity.** Uses `results/phase5_classical_baselines.csv`; the locked topology is explicitly excluded.
4. **External resolution evidence.** Uses `results/epri_ckt7_final_results.csv` and the frozen cross-feeder summary values reported in the manuscript.
5. **Locked IEEE 123 repetitions.** Uses `results/phase9_ieee123_locked_metrics.csv`; all 15 paired repetitions are shown.
6. **Electrical distance and distinguishability.** Uses `results/phase10_electrical_distance_validation.csv` and `results/phase10_identifiability_pairwise.csv`; the plotted 35.9% and 4.1% fractions are calculated directly from the pairwise artifact at delta=2.
7. **Measurement corruption.** Uses `results/phase5_robust_training_summary.json`; error bars represent one standard deviation across five model seeds on the validation topology.

## Validation result

- `validate_figure.py` passed all 21 outputs (seven PNG, seven PDF, and seven SVG files).
- Every final-size PNG preview was visually inspected for clipping, overlap, font size, legend collision, and grayscale-safe redundant encoding.
- No pending PSCAD, RTDS, hardware-in-the-loop, or field result is depicted as completed evidence.

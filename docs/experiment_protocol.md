# Experiment protocol v0.1

Date fixed: 2026-07-13

## Unit of observation

One row represents one simulated network state associated with a feeder,
topology, operating point, sensor layout, and fault condition.

## Scenario identifiers

Every sample must store:

- `sample_id`
- `feeder_id`
- `topology_id`
- `operating_point_id`
- `sensor_layout_id`
- `fault_id`
- `random_seed`
- simulator and code versions

## Labels

- `is_fault`
- `fault_type`
- `faulted_element`
- `faulted_section`
- `fault_resistance_ohm`

## Candidate measurements

- Phase voltage magnitude and angle where available
- Positive-, negative-, and zero-sequence voltage
- Active and reactive power where available
- Current magnitude where available
- Sensor availability mask
- Switch status/topology encoding

## Split policy

Random row-wise splitting is prohibited. Scenario groups are split by topology
and operating-point identifiers. The final unseen-topology test topologies are
never used for model selection, normalization fitting, or sensor-score tuning.

## Statistical reporting

- Report mean and 95% confidence interval across independent seeds.
- Report class-balanced metrics because faulted sections will not be equally
  represented in all filtered datasets.
- Retain failed and non-converged simulations in a quality log; never silently
  discard them.
- Save one machine-readable run manifest for every table and figure.

## Phase-3 electrical assumptions

- The nominal source is parameterized by `MVAsc3=100 MVA`, `MVAsc1=70 MVA`,
  `X1R1=10`, and `X0R0=3`. Source-strength sensitivity cases use 50/35 MVA and
  200/140 MVA. These are explicit study parameters, not claimed utility data.
- Six feeder topologies are used: the base radial topology and five radial
  configurations produced by closing tie switch SW7 to bus 300 and opening one
  line on the resulting cycle.
- Virtual buses with names ending in `_OPEN` are excluded. All scenarios map to
  the same 274 physical phase nodes.
- Faults are applied at the original downstream terminal of active line elements.
  This is faulted-section classification, not continuous fault-distance
  estimation.
- Pre-fault controls are solved first and then disabled before the faulted
  snapshot, preventing regulator taps from moving instantaneously during a fault.
- PV nameplate penetration is defined relative to the 3490 kW feeder load and is
  distributed equally across buses 35, 60, 76, and 101. The snapshot PVSystem
  model represents operating-point variation only; it is not an EMT-accurate
  inverter fault-current model.
- The primary sampling balance is by active line within each topology. Fault-type
  counts are naturally unequal because many laterals contain only one phase.

## Locked topology split v1

- Train: base, tie7-open-L51, tie7-open-L45, tie7-open-L36.
- Validation: tie7-open-L68.
- Test: tie7-open-L105.
- Normalization and sensor scores are fitted on training scenarios only.
- The test topology is not used for placement, hyperparameter selection, or
  threshold tuning.

# Novelty positioning after the 2026 literature check

## Claims that are no longer defensible

The paper must not claim novelty merely from any of the following:

- Using a GCN, GAT, GraphSAGE, or spatio-temporal GNN for fault location.
- Testing partial observability or a measured-only graph.
- Evaluating different numbers of PMUs without optimizing their locations.
- Adding node-importance scores or attention as an explanation.
- Testing only load variation, noise, high fault resistance, or DER penetration.

Recent work already covers these elements individually, and some papers cover
several of them together.

## Defensible central question

> Under a fixed sensor budget that is deliberately below full network
> observability, can a task-oriented placement policy improve the
> cost-reliability Pareto frontier for faulted-section identification, including
> topologies and DER operating conditions not used during placement or training?

## Proposed distinction

1. **Task-oriented placement:** optimize locations for downstream
   faulted-section macro-F1 and worst-topology reliability, not generic full
   observability or state-estimation error.
2. **Budget sweep:** evaluate multiple hard sensor budgets rather than report one
   selected configuration.
3. **Placement/model separation:** compare fixed placement policies using the
   same classifiers, and compare classifiers using the same placements. This
   prevents attributing model gains to a favorable sensor layout.
4. **Held-out topology protocol:** keep entire switching configurations out of
   placement scoring, normalization, model selection, and training.
5. **Pareto and stability evidence:** report accuracy, worst-topology accuracy,
   calibration, latency, and variability across seeds versus sensor cost.

## Primary hypothesis

For equal sensor cost, a placement score combining multi-scenario electrical
sensitivity with topology coverage will produce higher macro-F1 and higher
worst-topology balanced accuracy than random, centrality-only, electrical-distance,
and full-observability-oriented placements.

This remains a hypothesis. If the proposed method does not improve a substantial
part of the Pareto frontier across both feeders, the central claim must be revised.

## Target-paper boundary

The initial paper targets post-fault phasor-like measurements and faulted-section
classification. It does not claim sub-cycle protection, relay replacement, or
exact continuous fault distance. Hardware-in-the-loop and field data are possible
future validation, not simulated claims.


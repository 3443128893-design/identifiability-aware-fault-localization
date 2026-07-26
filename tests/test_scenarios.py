from gridfault.scenarios import FaultCandidate, allowed_fault_specs, split_bus_spec


def test_split_bus_spec_uses_explicit_nodes() -> None:
    assert split_bus_spec("26.1.3", 2) == ("26", (1, 3))


def test_three_phase_candidate_has_ten_fault_types() -> None:
    candidate = FaultCandidate("l1", "2", (1, 2, 3))
    labels = {spec.label for spec in allowed_fault_specs(candidate)}
    assert labels == {"AG", "BG", "CG", "AB", "AC", "BC", "ABG", "ACG", "BCG", "ABCG"}


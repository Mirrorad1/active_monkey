from experiments.exp298_calibration_fault_diagnostics import (
    BASIS, GUARDED, RESERVE, TASKS, banks, select_queries, signature,
)


def test_fault_design_and_hidden_evaluation_tables_are_disjoint():
    design, windows, spikes = banks()
    assert windows and spikes
    assert not set(design) & set(windows + spikes + GUARDED)
    assert not set(RESERVE) & set(BASIS)


def test_risky_fault_veto_can_disagree_with_generic_veto():
    # At query 2 only the first two design faults are detectable; at 10
    # the third is the only detectable fault, and it is the only risky one.
    query = select_queries((0,), ((1 << 2), (1 << 2) | 1, (1 << 10)), ((1 << 10),))
    assert query["generic"] == 2
    assert query["task"] == 10


def test_spike_pool_can_match_a_guarded_truth_on_every_legal_read():
    _, _, spikes = banks()
    legal = BASIS + (2, 6, 10)
    assert all(any(signature(model, legal) == signature(truth, legal) for model in GUARDED) for truth in spikes)
    assert len(TASKS) == 11

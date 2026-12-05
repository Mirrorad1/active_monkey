from experiments.exp300_calibration_layout_frontier import banks, choose_penalty, query_by_cost


def test_penalty_can_switch_query_when_error_budget_changes():
    values = {2: (11, 2, 0), 6: (8, 0, 5)}
    assert query_by_cost(values, 0) == 2
    assert query_by_cost(values, 4) == 6


def test_calibration_selects_on_fixed_utility_and_breaks_ties():
    observed = {0: (11, 1, 0), 2: (7, 0, 5), 4: (7, 0, 5)}
    assert choose_penalty(observed) == 2


def test_truth_tables_are_disjoint_between_selection_stages():
    design, calibration, windows, spikes = banks()
    assert all((design, calibration, windows, spikes))
    assert not set(design) & set(calibration)
    assert not set(design + calibration) & set(windows + spikes)

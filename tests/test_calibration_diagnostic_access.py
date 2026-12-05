from experiments.exp299_calibration_diagnostic_access import (
    BASIS, EXISTING, PROSPECTIVE, RESERVE, banks, design_access, select_query,
)


def test_added_site_uses_only_design_faults_and_preserves_one_read():
    guarded = (0,)
    design = (1 << 3,)
    added, scores = design_access(guarded, design)
    assert added == 3
    assert scores == {3: 1, 7: 0, 11: 0, 15: 0}
    assert select_query(guarded, design, EXISTING) == 2
    assert select_query(guarded, design, (*EXISTING, added)) == 3


def test_all_calibration_sites_are_separate_from_deployment():
    assert not set(RESERVE) & set(BASIS + EXISTING + PROSPECTIVE)
    design, windows, spikes = banks()
    assert windows and spikes
    assert not set(design) & set(windows + spikes)

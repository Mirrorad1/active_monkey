from fractions import Fraction

from experiments.exp290_motor_anchor_transfer import cell_values, history, world_for


def test_delayed_probe_exposes_wait_fact_only_after_scan():
    world = world_for("delayed", (1, 1), 1)
    assert history(world, (1,)) == (0,)
    assert history(world, (0, 1)) == (1, 1)


def test_independent_delayed_single_probe_rewards_missing_fact():
    cell = cell_values("delayed", (2, 2, 2, 2), (1, 1, 1, 0), 1)
    assert cell["bits"] == (1, 1)
    assert cell["values"]["zero"] == Fraction(2, 3)
    assert cell["values"]["predictive"] == Fraction(2, 3)
    assert cell["values"]["candidate"] == Fraction(1)
    assert cell["values"]["oracle"] == 1


def test_two_probe_order_can_neutralize_all_anchor_gains():
    cell = cell_values("delayed", (5, 3, 3, 5), (1, 1, 1, 1), 2)
    assert set(cell["values"].values()) == {Fraction(1)}

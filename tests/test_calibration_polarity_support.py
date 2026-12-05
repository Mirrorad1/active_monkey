from active_loop.calibration import Certificate
from experiments import exp305_calibration_polarity_support as experiment


def test_same_input_conflict_abstains_and_uses_compatible_counts():
    # Both worlds share the anchor bit, and only the second world has target one.
    # Sensor zero is possible at both worlds, but sensor one is possible only at the second.
    decoder, count = experiment.best_decoder((0, 2), 2, anchors=(0,), reserve=(0, 1))
    assert decoder == Certificate(0, (None, 1, None, None))
    assert count == 1


def test_two_site_parity_can_hide_both_polarities_from_either_site_alone():
    pairs = experiment.make_pairs(((0, 0, 1, 1),))
    direct, parity = zip(*pairs, strict=True)
    assert len(pairs) == len(set(direct)) == len(set(parity)) == 512
    for left, right in pairs:
        assert left ^ right == ((right >> 11) & 1) << 7
        assert (left >> 7) & 1 == ((right >> 7) ^ (right >> 11)) & 1

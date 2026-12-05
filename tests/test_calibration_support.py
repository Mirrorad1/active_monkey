from active_loop.calibration import Certificate
from active_loop.calibration_support import restrict_answers


def test_original_observations_can_mix_safe_and_unsafe_positions():
    # Positions 0 and 1 share an anchor bit. Only position 1 requires label one.
    original = Certificate(0, (0, 0, 1, 1))
    position, observable = restrict_answers(original, anchor=0b100, target=0b110, low=0b111, high=0b111)
    assert position == 0b010
    assert observable == Certificate(0, (None, None, 1, 1))


def test_unreachable_and_sensor_specific_entries_do_not_taint_other_answers():
    original = Certificate(1, (0, 1, 0, 0))
    position, observable = restrict_answers(original, anchor=0b100, target=0b110, low=0b101, high=0b010)
    assert position == 0b100
    assert observable == Certificate(1, (0, 1, None, None))


def test_missing_decoder_remains_abstention():
    assert restrict_answers(None, anchor=1, target=1, low=1, high=1) == (0, None)

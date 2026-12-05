from active_loop.calibration import Certificate
from experiments import exp306_calibration_unknown_polarity as experiment


def test_adaptive_skips_second_site_when_laws_disagree():
    basis = (0, 1, 1, 1)
    cert = Certificate(0, (None, None, None, None))
    tables = {(11,): {basis + (1,): (cert, 0)}}
    calls = []

    def observe(site):
        calls.append(site)
        assert site == 11
        return 1

    assert experiment.adaptive_certificate(basis, tables, observe) == cert
    assert calls == [11]


def test_adaptive_queries_in_order_and_uses_fixed_pair_decoder():
    basis = (0, 1, 1, 1)
    cert = Certificate(0, (0, 1, 0, 1))
    tables = {(7, 11): {basis + (1, 0): (cert, 4)}}
    calls = []

    def observe(site):
        calls.append(site)
        return int(site == 7)

    assert experiment.adaptive_certificate(basis, tables, observe) == cert
    assert calls == [11, 7]

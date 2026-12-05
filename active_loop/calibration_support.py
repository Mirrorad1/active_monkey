"""Restrict an existing decoder to answers supported by a sensor envelope."""

from dataclasses import replace

from active_loop.calibration import Certificate


def restrict_answers(
    certificate: Certificate | None, *, anchor: int, target: int, low: int, high: int,
) -> tuple[int, Certificate | None]:
    """Return unsafe positions and the safe decoder on its existing inputs.

    Integers are world bitmasks. Low and high mark worlds where a zero or
    one sensor reading is possible, respectively. Project them onto the
    deployment worlds before calling. Anchor marks worlds where the chosen
    anchor is one. The first result needs known position at deployment.
    The second uses only the chosen anchor value and sensor reading.
    """
    if certificate is None:
        return 0, None

    unsafe = 0
    answers = list(certificate.decoder)
    for index, answer in enumerate(answers):
        if answer is None:
            continue
        position = anchor if index >= 2 else ~anchor
        possible = high if index % 2 else low
        states = position & possible
        wrong = states & (~target if answer else target)
        unsafe |= wrong
        if wrong or not states:
            answers[index] = None
    return unsafe, replace(certificate, decoder=tuple(answers))

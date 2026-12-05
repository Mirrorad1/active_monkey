# Selective deployment under declared sensor faults

A full-task certificate abstains whenever one possible observation branch has incompatible answers. A selective certificate keeps the safe branches. Given a supplied anchor and one sensor read, enumerate the compatible model and world pairs in each of the four observation branches. Return the common task answer when all pairs agree, and abstain on conflicting or unreachable branches. Selection among anchors and calibration actions affects coverage. The unanimity check supplies correctness within the declared model class. [On the Foundations of Noise-free Selective Classification](https://jmlr.org/papers/volume11/el-yaniv10a/el-yaniv10a.pdf)

| Approach | Answers out of 3960 | Errors inside the fault envelope | Calibration reads over 198 cells |
| --- | ---: | ---: | ---: |
| Nominal full task, fixed reads | 1372 | 58 | 594 |
| Guarded full task, fixed reads | 1080 | 0 | 594 |
| Guarded selective, prior only | 2160 | 0 | 198 |
| Guarded selective, fixed reads | 2346 | 0 | 594 |
| Guarded selective, adaptive reads | 2392 | 0 | 444 |

The full-policy decoder also leaves unreachable branches empty. A deployment shift into such a branch counts as abstention. The selective arm reports its chosen anchor even when every branch requires abstention.

The adaptive rule scores the expected number of answerable worlds over compatible sensor hypotheses. It searches all legal query outcomes to the two-query limit and includes stopping as an action. Equal coverage goes to the lower-read policy. It uses all worlds for planning and keeps the odd positions out of calibration.

The early and late faults do not change the allowed even-position readings. The guard therefore protects against them by keeping their sensor tables in the hypothesis class. The separately scored flip at reserve position five is outside that class in 77 base-model/task cells. Adaptive selective answers 250 of the resulting reserve opportunities and makes 12 errors. Fixed selective answers 231 and makes two errors. The stronger guarantee inside the specified envelope and the weaker performance outside it belong in the same report.

[Runner](../../experiments/exp297_calibration_selective_guard.py) · [Raw masks and decoders](../../experiments/outputs/exp297.txt)

The [finite calibration command](finite-calibration.md) now provides this behavior with `--selective`. Its compatibility test reproduces all three selective arms against the frozen receipt.

# A layout frontier measures the exchange between coverage and errors

Exp 300 matches the one-read budget across layouts. A design bank of adjacent flips chooses the candidate layout. A separate bank of distance-two flips chooses the read policy's error penalty. The final window and spike tables are held out from both selection stages, and the final deployment worlds differ from the even positions used to score design and tuning policies.

The design frontier favored adding position 7 at the fixed design penalty. The tuning bank selected the unit training penalty for both the existing and expanded layouts. Full legal access with the new site reduced the number of ambiguous window sensor tables from 40 to 16. The one-read result trades extra correct answers for extra wrong ones.

| Policy on window faults | Correct | Wrong | Abstained |
| --- | ---: | ---: | ---: |
| Tuned existing layout | 4464 | 188 | 2644 |
| Tuned expanded layout | 4522 | 200 | 2574 |
| Generic veto reference | 2876 | 20 | 4400 |

The added site contributes 58 correct and 12 wrong answers in aggregate. If a wrong answer costs four correct answers, the expanded policy gains ten utility units on this held-out comparison. At costs above 29/6 it loses utility relative to the existing layout. The preregistered gate requires a reduction in errors, so the result is negative regardless of the descriptive utility at four. The generic veto reference gives a separate, lower-coverage operating point.

The raw file retains all five menus and six training penalties with their design and tuning counts. They form the tested penalty-grid frontier. The support for a particular tradeoff depends on the fault families, score worlds, and available measurements.

[Runner](../../experiments/exp300_calibration_layout_frontier.py) · [Raw frontier](../../experiments/outputs/exp300.txt)

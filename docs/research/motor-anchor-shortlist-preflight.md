# A smaller library improves the bound at a fixed sample size

[Exp 301](motor-anchor-error-budget.md) showed that its evidence budget could not certify a policy even with a clean tuning sample. Exp 302 sizes the study before scoring the fresh sensor tables. Development picks the generic policy and the highest-coverage non-generic policy among those with the fewest sensor failures. Each retained policy failed on eight of 64 development sensors, giving a planning failure rate of one eighth. This is a planning assumption.

The fresh finite population has 538 sensors. With 269 tuning tables and 34 projected failures, the upper remaining allowance is 51 for two candidates and 60 for 23. The cap permits at most 53 failing tables among 269. Shortlisting therefore meets the preflight while the full library at the projected error count would abstain.

The actual matched splits have fewer failures than projected. The shortlist deploys in all 16 splits and the full library in 15. No same-family split breaches the cap under either selector. The shortlist achieves 121829 pooled correct answers versus 103866 for full, but the gain of one deployment misses the four-split gate. The finite experiment is negative under its frozen criterion. Pooling describes repeated splits of the same population, and counts the same tables more than once.

The shortlist chooses one policy across all splits. On the same 262 disjoint stress tables its failure count is 70, above the 20% cap. The generic reference fails 50 stress tables. That comparison concerns a different fault family, so the randomized finite-population bound has no authority there. The next design needs separate calibration evidence for each family it claims to cover.

[Runner](../../experiments/exp302_calibration_shortlist_preflight.py) · [Frozen split results](../../experiments/outputs/exp302.txt)

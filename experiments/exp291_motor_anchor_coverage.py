"""Exp 291 predeclaration. When does one motor fact cover multiple tasks?

The world has three uniform binary motor facts, indexed by masks 1,2,4.
One anchor reveals one calibration-state motor transition and thus one of the
facts before the task is selected. Calibration transitions are unavailable
as probes. Include the zero-anchor reference.
Two probes emit parities of the facts, with masks 0..7. Enumerate all 36
unordered pairs with replacement, including constant probes (mask 0).
Budget is one or two. Locked mode repeats the first signal on any later
probe; open mode allows each probe to yield its own signal. The task is
known before probing. Give one utility for answering its Boolean target
correctly. Use seven nonconstant parity tasks, AND of all bits, and
majority of all bits. All eight worlds have equal positive weight.

Compare a constructive certificate (choose a common terminal answer in
each belief group, or split the group using a legal probe) against an
independent exact-value recursion over motor/sensor transition tables.
Report per-anchor coverage and the minimum number of facts in a menu
from which a task-informed selector could draw. A menu is impossible
if some task has no sufficient anchor. The main menu diagnostic uses
only coordinate tasks 1,2,4; full task results are also retained.
Separately compute a pooled reference that observes both probe signals,
even when the two signals cannot jointly be collected. For parity tasks,
audit elementary mask spans: anchor+one probe in locked or one-step
mode, and anchor+both probes in open two-step mode.

Hypothesis: coverage separates universal facts from task-dependent
menus even when a second probe is allowed under lock. POSITIVE requires
exact agreement between certificates and value=1 for every arm/task,
agreement with parity spans for every parity task, at least one locked
two-step family with a one-fact menu and one with minimum two facts,
and at least one pooled false positive at locked budget 2 but none at
open budget 2. Falsifier: any of these requirements fails. INVALID for
missing/duplicate cells, non-balanced anchor bits, nonunit world-known
oracles, or a value outside [0,1]. Synthesized finite enumeration only.
"""

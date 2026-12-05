# Why the cross-talk guard loses coverage

Exp 293 compared two four-observation calibration schedules. Both use only the three labelled basis states. The nominal model class assumes each signal is a parity of three motor facts. The protected model class allows each channel's parity signal to be flipped whenever a particular pair of facts are both on. It includes a clean channel and allows the choice of cross-talk term to vary independently by channel.

## An indistinguishability certificate

At a basis state, every two-fact interaction is zero. The calibration results therefore leave all interaction choices available for any consistent parity model. At any state with two or more active facts, there is an interaction that flips that channel, and the clean channel leaves it unchanged. Across the two channels, that state can produce any of the four joint signal pairs. The regression test checks that a state with this property remains in both branches of every single-bit anchor across the matched panels and nominal truth bank.

Consider a task that requires a different answer at some other world in the same anchor branch. Choose a consistent sensor model for that other world. The world with unconstrained signals can match both outputs of that model. A legal decision tree then sees the same anchor and probe results in both worlds, including when it picks probes adaptively. The same terminal answer cannot be correct in both cases.

Thus a certificate covering this supplied model class can guarantee only answers that are constant within each branch of its chosen anchor. In this task bank that is exactly the three coordinate tasks, each answered directly from its matching anchor. This argument depends on the independent, static cross-talk model and basis-only calibration. It is a post-run explanation of the protected coverage ceiling. The tally under the six single-channel shifts is a separate measured result.

## What changes the result

Calibrating at a joint state can constrain interaction terms that the basis states cannot see. A follow-up needs to price those observations and test them on a disjoint deployment bank. The target is an observation policy that removes the specific indistinguishability witnesses for useful decisions while preserving a false-claim bound. Objective-driven design and model-error-aware design have established antecedents. [Optimal Bayesian experimental design in the presence of model error](https://dspace.mit.edu/entities/publication/4167bf5a-d217-4ad8-9d2e-e81a405a68e2)

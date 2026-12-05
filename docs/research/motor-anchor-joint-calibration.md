# Identifying the sensor can cost more than certifying the decision

Exp 294 evaluated four-bit sensors of the form `s(x) = L(x) XOR q(x)`, where L is a homogeneous parity and q is either zero or a pair conjunction. Each task permits one known coordinate and one sensor read. The 17 tasks are 15 nonzero parities, four-way AND, and a threshold of three active bits. Calibration states and deployment states are disjoint. The policy certificate checks the entire 16-world support.

## Seven observations identify the function

The four basis reads recover the linear coefficients because every joint term is zero on them. Fix a center coordinate and query the three triples that contain it. The six joint terms have distinct nonzero signatures. A pair incident to the center appears in two triples, and a pair among outer coordinates appears in exactly one. The clean sensor has the zero signature. This separates seven possible interaction choices with three binary observations.

All 112 sensor functions in the family are distinct. Any binary-outcome calibration tree identifying every function needs at least seven reads in the worst case, since six reads give no more than 64 leaves. The separating panel attains the bound under the stated query access. The representation itself is standard Boolean algebra. [Sparse GF(2) polynomials](https://www.cs.columbia.edu/~rocco/Public/hs6.pdf#page=12)

## Five observations suffice for this task bank

If a sensor has an active pair interaction, the only certifiable parity tasks are the four directly named coordinates. For a different parity target, fixing any single anchor leaves a nonconstant parity on the other inputs. A correct answer from the one binary sensor read would require that sensor to equal the target or its complement in each anchor branch.

- If the interaction avoids the anchor, the sensor remains quadratic in that branch and cannot equal a parity or its complement.
- If the interaction uses the anchor, the sensor is affine on each branch with different linear coefficients in the two branches. The target has identical linear coefficients in the two branches. It cannot match both.
- The four-way AND task with the anchor set to one, and the threshold task with the anchor set to zero, both reduce to a three-way AND. A sensor of degree at most two cannot equal that function or its complement on the branch.

The four basis reads give the expected parity at the all-input state. Any nonzero pair term flips that one output. Reading it therefore distinguishes a clean sensor from an interacting sensor. For a clean sensor it completes identification. For an interacting sensor the policy can certify exactly the four coordinate tasks directly from the anchors, whatever the interacting pair. The post-run regression check verifies that this five-read panel matches every known-sensor coverage mask. This is a bound for the supplied task and sensor classes. It leaves open whether another query design could attain the same decision coverage with fewer than five reads.

[Runner](../../experiments/exp294_motor_anchor_joint_calibration.py) · [Raw results](../../experiments/outputs/exp294.txt)

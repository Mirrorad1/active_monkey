# Selective calibration command design

Add a selective mode to the existing planner and expose it with `--selective` on the plan and simulate commands. A partial decoder chooses one anchor and supplies answers for unanimous compatible branches. Its coverage is a count on the supplied world/model pairs. At a terminal state, distinguish complete certificates, partial certificates, and abstention. For simulation, retain lists of reserve states answered, abstained, and wrong.

Use the supplied Exp 297 guarded tables as ordinary model inputs. Model-class expansion remains explicit in the configuration. Keep the current complete-certificate mode as the default and preserve its frozen adaptive traces. The selective planner includes stopping and maximizes the same answered-pair objective as Exp 297. Validate its query traces, decoders, and reserve masks against the raw receipt, including outside-class examples.

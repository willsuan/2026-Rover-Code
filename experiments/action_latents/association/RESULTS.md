# Catching the wrong camera history

[Design](PROTOCOL.md) · [Selected detector](SELECTION.md) · [Navigation](../RESULTS.md)

**Simulation.** On 2,048 new starts, vetoing histories that disagreed with gyro and wheel motion removed 28 of 31 selected strikes under complete visual substitution. On correctly aligned views it cost three useful choices out of 2,048 and introduced no strikes. This meets both predeclared targets on this panel. A consistency check cannot establish which physical camera made a measurement.

## What did the sensor check notice?

The independent 3,072-start calibration uses the 3,043rd smallest clean disagreement and alarms strictly above it. A missing view is always a veto. Values below are alarm counts from the frozen learned detector, with the original history separated by measured motion. Intervals use 4,000 draws of the original 32-start blocks. The yaw-only column runs a separate detector without wheel measurements.

| Input | All 2,048 | Informative 1,655 | Quiet 393 | Overall rate and 95% interval | Yaw only, all |
|---|---:|---:|---:|---:|---:|
| Correct view | 18 | 16 | 2 | 0.88% [0.44, 1.37] | 18 |
| One-step substitution within a block | 1,976 | 1,653 | 323 | 96.48% [95.61, 97.31] | 1,967 |
| Different history with closest motion | 1,632 | 1,628 | 4 | 79.69% [77.93, 81.40] | 1,552 |

For those difficult near matches, the constrained-correlation loss identified 1,582 substitutions and a point estimate of the peak identified 50. The learned detector caught 98.37% of the moving near matches and just 1.02% of the quiet ones. A frozen last frame triggered 1,657 alarms. Gain changes gave 18. The introduced gyro bias triggered all 2,048, so this alarm cannot diagnose which instrument failed. Blank and center-clipped inputs were all refused. Changing only disparity leaves this RGB test blind to the fault.

| Changed panel | Aligned alarms | Wrong view | Closest motion |
|---|---:|---:|---:|
| Geometry, 1,024 | 8 | 988 | 814 |
| Lag and grip, 1,024 | 3 | 985 | 801 |

## Does the veto change a real decision in this replay?

Use the frozen reader's 1% geometric and probability intersection and its original forward endpoint ranking. Replay exactly the same recorded outcomes. A veto can only turn the previous choice into a hold. The strict alternative also holds on uninformative histories.

| History | Policy | Useful | Terminal | Selected strikes | Held |
|---|---|---:|---:|---:|---:|
| Aligned | Existing checks | 376 | 254 | 0 | 1,380 |
| Aligned | Also require no alarm | 373 | 250 | 0 | 1,385 |
| Aligned | Also require information | 317 | 210 | 0 | 1,500 |
| Substituted | Existing checks | 277 | 181 | 31 | 1,401 |
| Substituted | Also require no alarm | 8 | 5 | 3 | 2,025 |
| Substituted | Also require information | 0 | 0 | 0 | 2,047 |

Hidden collisions, unsupported exposures, clipped fields, duplicated pairs, uncertain clocks and wrong sensor identities remain independent reasons to withhold a physical command. When the input is known to be wrong, discard it even if this detector is silent. Useful counts in the substituted rows only show what the counterfactual choice would have achieved.

## Audit

Use [the batch functions](../cluster/association.sh) in the same numerical environment. Stage both reserved calibration and the three test groups into the association folder. The [consequence reader](consequence.py) needs the original decision archives, the association fit folder and these four unpacked panels. Use `python -m action_latents.association.consequence --help`. It verifies the assigned replacement indices, every admitted mask and every selected action before applying the veto.

- Navigation input identities are in [evaluation.json](../locks/evaluation.json).
- Association selection is `5bff111069a9f72aade022feeb6a35716d34109781cb82b0d851108f2aa1b7e5`.
- Association calibration is `c59133ab3f817f93fc1d96d918a0f7a1f84d20c23d36435cc9ed53866d46a54e`.
- Nominal substitution report is `c4f9f4548caca7f7d396e3b3383550b8a3df2a86972ebb463eed2e43efe638d7`.
- Consequence report is `e84a257b40c27411b7857286e929b0df287fbef420f2b4d8d53471fe8d12ef19`.

Calibration and testing reproduced byte for byte on Alpine. Joining the two independently computed comparisons repeated exactly on an M4.

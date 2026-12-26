# Which camera history fits the measured motion?

Keep the **contrastive matcher** for both sensor configurations. Fast motion evidence can reject an incompatible set of pictures. Agreement at rest cannot identify a scene. These are development results in simulation, chosen before opening [the reserved panels](PROTOCOL.md).

## Evidence that changed the choice

The 512-start practice fit used three epochs. On 128 development examples, the untrained correlation-gap score found 90/94 difficult moving substitutions versus 61/94 for the small learned model using the conservative order statistic. A preliminary interpolated 99th percentile would have given 91/94 to the former, at two false alarms. The fixed finite-sample rank in the protocol gave zero false alarms on this small set. The full fit uses 6,144 starts and 24 epochs. The [frozen choice](../locks/association.json) compares all methods at the same development rank. Nine aligned histories in 1,024 were flagged by each method. The other comparisons are counts of camera substitutions detected, higher is better.

| History and check | Ordinary out of 1,024 | Nearest moving swap | Nearest low-motion swap |
| --- | ---: | ---: | ---: |
| Wheels and gyro, single best motion | 286 | 37/783 | 0/241 |
| Wheels and gyro, correlation gap | 968 | 750/783 | 0/241 |
| Wheels and gyro, contrastive | **969** | **772/783** | **1/241** |
| Gyro only, single best motion | 756 | 173/781 | 0/243 |
| Gyro only, correlation gap | 949 | 684/781 | 1/243 |
| Gyro only, contrastive | **960** | **720/781** | **2/243** |

A moving row refers to the recipient's measured record. The nearest donor is chosen in its 32-start group using the full increments once, identically for all methods. In the gyro-only check wheel travel is absent from scoring and from the activity criterion. Different histories without visible movement can be indistinguishable. A detector that always withholds low motion would also withhold 241 correct histories in the full configuration.

## What the scores mean

For each successive pair of views, sweep 315 possible camera motions across an interior grid of ground pixels. Compare local contrast with the preceding frame. Keep every candidate correspondence inside the image. The single best match throws away other peaks. The gap measures how much correlation is lost by preferring motions compatible with the measured increment. It uses the mean over three intervals. No search over future drive commands is involved.

The learned matcher takes 19 statistics per interval, applies shared layers and combines the average, minimum and maximum embeddings. Every fitting block pairs all 32 videos with all 32 motion records. Its loss combines balanced binary classification with a bidirectional retrieval term. True diagonal assignments are known during training. No row index or matching library enters inference. A neural score is an uncalibrated disagreement, never an authentication probability.

## Run record

CU Alpine used one CPU. The first run spent 30.90 seconds preparing histories, 18.47 seconds fitting and selecting the full model and 15.07 seconds fitting and selecting yaw only. The two complete passes, file checks and job overhead took 179 seconds. The selected epochs were 12 and 18. Both runs produced identical parameters, histories and choices. A separate numerical replay on an Apple M4 reproduced all six sets of counts. Floating point arrays can differ across processors.

- Full training record `ffa5f60c4e550830096451c69427afa3a5d40275e805020eef0cff9ab545af30`
- Development decision `5bff111069a9f72aade022feeb6a35716d34109781cb82b0d851108f2aa1b7e5`

Use the [batch recipe](../cluster/association.sh). The fit job stages fit and development only. Calibration must bind this choice and both original navigation locks. The reserved score checks the separately sealed calibration digest. The [choice audit](consequence.py) joins previously measured actions, vetoes complete starts only, and refuses a mismatched evaluation.

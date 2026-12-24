# Predicting contact before choosing a drive

A single stereo model reduced the number of chosen drives with a simulated non-tire strike from **129 to 2** in 2,048 independent test scenes. It withheld 116 starts, including 114 with an event-free alternative. A plausible clear-terrain image substituted for the real observation largely erased the benefit. Keep this screen offline. A well-populated depth image cannot establish that it came from the right place or time.

All outcomes are from a placeholder articulated model. A strike means a normal force above 1 N on a non-tire part during a two-second proposal. This is an experiment with seven alternatives from the same starting state. It does not exercise a braking maneuver or certify physical clearance.

## How much choice is left?

Follow the [frozen protocol](PROTOCOL.md) and [reproduction instructions](README.md). The calibration set of 4,096 scenes had 581 with a strike. The primary cutoff was the fifth-smallest scene minimum among those 581. The single paired predictor admitted supported plans strictly below 0.00317704, with the full precision cutoff saved in the calibration record.

In the 2,048 test scenes, 751 of 14,336 proposals had a strike. There were 260 scenes with any such proposal and 2 with no event-free alternative. *Leaks* count scenes where at least one strike proposal passed the screen, even if the selector subsequently chose a different one. A *useful* choice avoids the strike and costs at most 5 cm more than the best event-free option. Cost adds final distance to 0.4 metres per radian of heading error.

| Screen at primary setting | Leaks / 260 | Holds / 2,048 | Holds despite option | Strikes selected | Useful / 2,046 | Mean excess cost when event-free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No screen | 260 | 0 | 0 | 129 | 1,747 | 1.62 cm |
| Coverage only | 257 | 10 | 10 | 129 | 1,731 | 1.69 cm |
| Link elevation | 2 | 918 | 916 | 1 | 760 | 4.70 cm |
| Logistic regression | 3 | 176 | 174 | 2 | 1,537 | 2.54 cm |
| No image in predictor | 7 | 1,937 | 1,935 | 5 | 37 | 8.62 cm |
| Temporal network | 3 | 136 | 134 | 2 | 1,561 | 2.78 cm |
| Temporal with pair ranking | 3 | 116 | 114 | 2 | 1,569 | 2.83 cm |
| Three paired seeds averaged | 3 | 159 | 157 | 2 | 1,524 | 2.89 cm |

The paired screen admitted 10,174 of 13,585 event-free proposals and 3 of 751 strike proposals. It changed 478 of 1,932 selected straight-goal drives. The mean cost of all selected drives was 19.54 cm. The four offset goals produced 3 strikes among 7,728 selections and 6,568 useful choices among 8,184 opportunities. Their outcomes are dependent within scene.

The measured leak rate was 3/260, or 1.15%. The 1% calibration objective applies marginally to new same-distribution, event-positive scenes under the assumptions in the protocol. It is not a bound on this panel or a conditional guarantee after driving. The secondary setting used calibration rank 29. The single paired screen leaked in 16 scenes, withheld 49 starts and selected 7 strikes. It recovered 1,722 useful straight choices. Holding everything selects zero strikes and zero useful options.

## Is the extra complexity worthwhile?

The paired network increased event-free straight selections by 2.93 percentage points over logistic regression, with a paired 95% scene bootstrap interval of 1.96 to 3.96 points. Its gain in useful choices was smaller at 1.56 points (−0.05 to 3.13). Against the ordinary temporal network it gained 0.39 points (−0.29 to 1.08) in useful choices. The ensemble lost 2.20 points (−2.93 to −1.52) relative to the single paired model. These are 4,000 resamples with fixed training and calibration. There is little evidence here to justify three deployments or to attribute the effect specifically to pair ranking.

| Raw per-plan score | Average precision | AUROC | Brier loss | Mean score | Calibration error, 10 bins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Link elevation | .389 | .925 | — | — | — |
| Logistic | .659 | .968 | .0274 | .0505 | .0059 |
| No image | .082 | .606 | .0494 | .0441 | .0083 |
| Temporal | .722 | .981 | .0229 | .0498 | .0043 |
| Paired | .728 | .980 | .0230 | .0496 | .0040 |
| Ensemble | .731 | .980 | .0229 | .0488 | .0048 |

## Observation failures

Keep the primary paired cutoff fixed. A blank or centrally masked image removed required coverage. A clean view of the wrong scene passed that check for most proposals. The test deliberately holds requests and outcomes constant for these three camera interventions.

| Condition | Scenes | Leaks / positive scenes | Holds | Selected strikes / drives | Useful / opportunities |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched | 2,048 | 3 / 260 | 116 | 2 / 1,932 | 1,569 / 2,046 |
| Lag and changed traction | 1,024 | 5 / 74 | 63 | 4 / 961 | 739 / 1,024 |
| Changed obstacle geometry | 1,024 | 16 / 343 | 174 | 9 / 850 | 643 / 1,020 |
| Central image removed | 2,048 | 0 / 260 | 2,048 | 0 / 0 | 0 / 2,046 |
| Blank | 2,048 | 0 / 260 | 2,048 | 0 / 0 | 0 / 2,046 |
| Substituted clear terrain | 2,048 | 248 / 260 | 29 | 121 / 2,019 | 1,438 / 2,046 |

The substitution admitted 661 strike proposals. Require independently associated exposure records, bounded clock and pose error, and checks for replayed frames. Even complete records cannot repair a wrong but internally consistent image from the source. Changes to geometry and traction need new data and a fresh calibration run before any operational interpretation.

## Reproduction record

The 17,408 generated scenes cover 121,856 physically branched futures. A second simulation using the serial Python sampler reproduced every source block from the native implementation byte for byte. The observation caches, all six parameter fits, calibration and full scoring were reproduced exactly on the same CPU software stack. The serialized `results.json` SHA-256 is `02d8e89c878f194896b34fab90ef00441a7eaea89bde2ca0aaca29c43c3e27d0`. The results include raw counts for every method, threshold and condition. Refer to [the tracking study](../trajectory_study/RESULTS.md) for the separate audit of closed-loop episodes.

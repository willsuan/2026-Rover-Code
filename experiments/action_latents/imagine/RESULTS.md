# What the camera generator actually predicted

[First experiment](PROTOCOL.md) · [Spatial dependence](COHERENCE.md) · [Fixed flow](SELECTION.md) · [Fixed joint model](JOINT-SELECTION.md) · [Using these views as training targets](../augmentation/RESULTS.md)

**The predicted brightness range improved. The best single picture still came from the learned mean.** All inputs and reference exposures in these two comparisons came from a simulator. A forecast covers four 24 × 15 RGB images over two seconds. It is too small to resolve many contacts. No generated pixel contributes to a clearance check.

## Commands matter

On 2,048 held starts, eight-step rectified flow reduced the whole-clip energy score by 0.00977 RGB levels relative to sampling Gaussian residuals around the learned mean. The paired 95% interval was 0.00797 to 0.01171. Assigning the prediction to a different drive from the same start cost 1.276 levels [1.254, 1.299]. Both predeclared checks passed. The effect of using the correct action was much larger than the difference between samplers.

The second study kept the mean fixed. Correlating patch brightness across space and time and learning local scales passed [all seven checks](COHERENCE.md) on that same panel. Relative to flow, the change was small in energy, a reduction of 0.00342 [0.00070, 0.00593]. The reduction in brightness CRPS was 0.04638 [0.04097, 0.05153]. The brightness interval widened from 2.69 to 4.04 levels on average. The increased width is why the enclosure rate alone is insufficient.

| Held method | Energy ↓ | Brightness CRPS ↓ | Enclosed | Retrieval | Mean clip RMS ↓ |
|---|---:|---:|---:|---:|---:|
| Deterministic mean | 14.6408 | 1.2162 | — | 85.30% | 14.641 |
| Independent Gaussian | 10.3721 | .9074 | 60.93% | 84.88% | 15.532 |
| Eight-step flow | 10.3623 | .9083 | 60.97% | 84.44% | 15.498 |
| Shared covariance | 10.3702 | .8725 | 77.34% | 84.72% | 15.529 |
| Local scales | 10.3605 | .9011 | 60.53% | 84.71% | 15.530 |
| Combined | 10.3589 | .8619 | 76.08% | 84.48% | 15.527 |
| Pooled actions, combined | 10.7073 | .8902 | 73.89% | 14.29% | 15.958 |

Enclosure is the fraction of measured frame averages strictly inside eight samples. The exchangeable continuous reference is 77.78%. Retrieval asks which of seven proposals gave rise to a measured clip. Ties receive fractional credit. All intervals use 4,000 paired resamples of intact starts. Neither the 14,336 drives nor the individual pixels are independent experimental units. Repeating the last frame gave RMS 19.681 and the projected warp gave 20.467.

## Transfer limits

| Stress panel | Starts | Flow energy | Combined energy | Combined enclosure | Combined retrieval |
|---|---:|---:|---:|---:|---:|
| Opposing steps | 1,024 | 10.772 | 10.755 | 73.78% | 82.31% |
| Changed lag and traction | 1,024 | 10.714 | 10.701 | 71.71% | 50.57% |
| Missing center | 2,048 | 23.288 | 22.104 | 0.87% | 17.42% |
| Blank history | 2,048 | 125.658 | 125.988 | 0% | 14.22% |
| Substituted views | 2,048 | 30.752 | 30.681 | 4.95% | 14.98% |
| Gyro bias | 2,048 | 10.463 | 10.459 | 74.31% | 72.84% |
| No wheel measurements | 2,048 | 11.977 | 11.977 | 56.39% | 26.66% |

Changing traction nearly halved the excess retrieval above chance while the energy score changed little. Plausible-looking futures can conceal poor motion discrimination. With a different camera history, the generator confidently pictures the wrong place.

## Replay and cost

Use [the first runner](../cluster/imagine.sh) and [the second runner](../cluster/joint.sh) with the [original](../locks/views.json) and [joint](../locks/joint.json) records. On Alpine CPUs the first training pass spent 38.3 seconds in preparation, 249.8 on the mean and 451.6 on flow. The additional joint fit spent 42.4 on preparation and 20.5 on optimization. For the whole primary panel, the first comparison used 26.1 seconds in preparation, 117.6 sampling and 48.8 scoring. The second used 16.6, 72.8 and 52.9 respectively. These are batched comparisons of multiple methods.

The [summary digests](../locks/followups.json) include every stress condition. The two studies share inputs and several controls. Treat them as paired experiments on one panel.

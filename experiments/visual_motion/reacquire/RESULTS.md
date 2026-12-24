# A missing image changes more than the next estimate

[Protocol](PROTOCOL.md) · [Reproduce](README.md) · [Recorded file reader](../../../tools/rover_lab/gap_review.md) · [Driving design](DRIVING.md) · [Arrival and contact results](ARRIVALS.md) · [Wider search](WIDE.md)

**The two bounding exposures recovered most of the lost translation in this simulation.** On 1,024 new 900 ms intervals with eight missing exposures, the selected model reduced mean horizontal error by 33.5 mm (paired 95% interval 31.7 to 35.4). It improved 968 individual estimates and worsened 56. It removed 101 errors over 80 mm and introduced none. The single remaining large error was 461 mm. Errors here are between exposure endpoints. A physical stop also depends on the route, earlier drift, control and contact.

The neural weight was useful against the fitted constant, with 0.90 mm lower average error (0.64 to 1.16). Against the fixed spectral guard the difference was −0.06 mm (−0.34 to +0.23). The unweighted, temporarily reprojected shift had **lower mean error** than the development winner. Keep the simpler controls in the driving comparison.

## Which evidence helped?

The selection used 4,096 training motions and 512 development motions. On development, the winning projection plus appearance weight had mean 9.26 mm, p95 25.04 mm and one error over 80 mm. The fixed weight was 0.874. The selected model uses only registration diagnostics, including the contrast, peak, alternative peaks and disagreement between eyes. It sees the shift from the prior but receives no features for elapsed time or prior position.

All numbers below are mm of horizontal displacement error on the primary 1,024 held-out motions. Unchanged counts include refusals. The worst error in every row occurred on motion 367.

| Method | Mean | Median | p95 | Worst | Above 80 | Unchanged |
|---|---:|---:|---:|---:|---:|---:|
| Command and gyro prior | 43.19 | 35.76 | 96.94 | 516.39 | 102 | 1,024 |
| Left image | 11.42 | 9.27 | 26.49 | 277.80 | 1 | 0 |
| Both images | 11.36 | 9.20 | 26.32 | 279.61 | 1 | 0 |
| Both, confidence check | 11.59 | 9.20 | 26.32 | 516.39 | 1 | 1 |
| Spectral | 9.61 | 7.77 | 21.29 | 378.55 | 1 | 0 |
| Spectral, guarded | 9.74 | 7.77 | 21.29 | 516.39 | 1 | 1 |
| Spectral, constant | 10.59 | 8.49 | 23.55 | 393.58 | 1 | 0 |
| Spectral, appearance | 10.00 | 8.05 | 22.21 | 461.10 | 1 | 0 |
| Spectral, motion context | 9.88 | 7.87 | 22.18 | 435.26 | 1 | 0 |
| Projected | **9.25** | 7.52 | 20.23 | 378.55 | 1 | 0 |
| Projected, guarded | 9.39 | 7.52 | 20.23 | 516.39 | 1 | 1 |
| Projected, constant | 10.33 | 8.31 | 22.45 | 393.58 | 1 | 0 |
| Projected, appearance, selected | 9.69 | 7.91 | 21.41 | 461.10 | 1 | 0 |
| Projected, motion context | 9.56 | 7.78 | 21.27 | 435.26 | 1 | 0 |

The temporary projection changed 28 ordinary cases, improving 25 and worsening three with the unweighted shift. The improvement over the nominal frame was 0.35 mm (0.19 to 0.54). A much bigger effect appeared on the changed mount. This is a synthetic comparison on a known approximate plane. A successful match does not identify the true mount or justify changing a calibration.

## Changed images, timing and calibration

These rows use 512 motions each. Dust, bands, weak optics, changed mount and blank use the same first 512 trajectories as the primary. Short and long change the endpoint times. Values through "Selected" are means. The last three columns refer to the selected algorithm.

| Condition | Prior | Both images | Spectral | Guarded | Projected | Selected | p95 | Worst | Above 80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dust-like | 43.75 | 15.40 | 10.85 | 11.40 | 10.30 | 11.62 | 25.06 | 428.15 | 1 |
| Stripes | 43.75 | 142.47 | 11.35 | 12.12 | 10.89 | 11.91 | 26.95 | 341.39 | 1 |
| Weak optics | 43.75 | 11.95 | 18.06 | 35.10 | 18.16 | 19.75 | 46.70 | 450.83 | 3 |
| Changed mount | 43.75 | 56.49 | 36.28 | 35.69 | 7.25 | 7.82 | 15.19 | 633.49 | 1 |
| Blank | 43.75 | 43.75 | 43.75 | 43.75 | 43.75 | 43.75 | 100.55 | 516.39 | 55 |
| 200 ms | 14.08 | 3.18 | 2.73 | 2.73 | 2.65 | 3.46 | 7.26 | 11.49 | 0 |
| 1,300 ms | 55.63 | 18.51 | 15.69 | 16.15 | 14.95 | 15.07 | 29.35 | 792.02 | 3 |

The alternative plane was used for 510 of 512 changed mounts. Weak optics yielded 496 unknown plane comparisons. For the textureless test, every method left all 512 priors alone. The ordinary intensity match was often better on weak optics. The stripe result shows the danger of trusting that method alone. It made 252 errors over 80 mm there. Examine the distributions and the competing peaks before choosing a threshold.

## Wider search

A new draw of 8,192 physical simulations supplied two groups of 256 motions. Each motion has four appearances. The mean and paired interval resample physical motions. Per-view counts are repeated observations of those motions. The local search spans ±320 mm per axis. The wide check accepts an outer shift only after cross-eye, confidence and forward/reverse tests.

| Group | Prior | Selected | Unrestricted wide | Checked wide | Changes | New over 80 | Removed over 80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Low progress | 157.8 | 66.3 | 9.9 | 18.5 | 126 | 0 | 126 |
| Random | 47.8 | 12.9 | 13.4 | 12.9 | 0 | 0 | 0 |

The reduction in the low-progress group was 47.73 mm (32.01 to 64.02). The checked rule passed the stated low-progress and random criteria. It still failed two individual cases on a different appearance test. Of 1,024 ordinary queries it changed only motion 367, from 461.1 to 4.4 mm. On its striped repeat the error fell from 341.4 to 4.9 mm. On striped motions 86 and 147 it raised errors from 1.8 to 419.1 mm and from 9.8 to 417.6 mm. Both false matches passed the reverse test. The two checks share the same repeated image content.

The three large changes on the 1,300 ms exposure reduced errors from 563, 792 and 95 mm to 8, 8 and 12 mm. No short or blank case changed. A [follow-up test](COMPETING.md) retains a strong nearby peak. All wider corrections are separate from the original driving trial.

## Identity

Inputs, registrations, training and displacement scoring repeated on the same build. The local observer reproduced every saved prior, raw spectral shift and selected estimate exactly on all 4,608 test inputs in the extended replay. The wide and original comparisons were scored twice.

| Output | SHA-256 |
|---|---|
| Model selection | `69cdffff3f38a28a627a8e47c5e829c63566b4697d21060aed35696713c22e3a` |
| Pinned numeric profile | `82ba6d9494ef79d6c26586bac6401a8b77eba2872b8f63dbefc0d5a506c9f14c` |
| Displacement test | `4d28324fa552ff470a8b1025ffe9dfa8f4302a101e0395025f0664ea5921ab2e` |
| Wide replay | `445c9163cb111f2c5928f3f04ad4df6d67442e10a0ee8c47ec746237c94db45d` |
| Independent stress comparison | `1c2fe93669be4bbaf32c64dc388aa14092f0f162a46f1c132a12f72b2531ef2b` |

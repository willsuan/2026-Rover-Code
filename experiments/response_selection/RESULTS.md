# History helps, with a cost

**Retain the hybrid as the reference predictor.** The four-specialist model made smaller average errors, especially on ordinary ground, but cost over three times as much on this host and gave up accuracy on the combined challenge. These are synthetic trials of a placeholder mechanism. They show why the motion model and operating conditions should be evaluated together.

[Protocol and preselected model](PROTOCOL.md) · [Reproduction](README.md) · [Earlier comparison](../response_study/RESULTS.md)

## Paired confirmation

There were 2,048 new command histories, each observed in four response regimes. The primary error is two-second position error plus 0.4 m per radian of absolute heading error. Average across regimes within a history. The 95th percentile is across those means. Position and after-zero errors are in mm. Heading is in milliradians. “Still” restricts the score to 342 histories of entirely zero requests, before any of the future controls. Smaller is better.

| Estimator | Score, mm | p95 | Position | Heading | After zero | Still |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 67.12 | 136.90 | 51.43 | 39.21 | 57.79 | 74.48 |
| Previous, symmetrized | 66.66 | 137.85 | 51.15 | 38.77 | 57.45 | 74.50 |
| Refit | 38.17 | 91.30 | 28.14 | 25.08 | 28.93 | 57.29 |
| Refit, symmetrized | 37.65 | 90.78 | 27.72 | 24.81 | 28.43 | 57.21 |
| Direct | 36.67 | 90.62 | 26.81 | 24.65 | 26.20 | 57.20 |
| Hybrid | 33.24 | 85.10 | 24.35 | 22.21 | 23.84 | 57.07 |
| Delay rule | 34.95 | 88.71 | 25.73 | 23.07 | 25.63 | 57.07 |
| Fixed mixture | 32.41 | 83.53 | 23.80 | 21.54 | 23.25 | 56.93 |
| Linear logits | 31.88 | 83.91 | 23.47 | 21.01 | 22.83 | 57.05 |
| Two models | 32.05 | 84.15 | 23.58 | 21.16 | 23.09 | 57.04 |
| Shared weights | **31.64** | 82.77 | 23.23 | 21.02 | 22.76 | 56.89 |
| Separate axes | 31.68 | 83.08 | 23.26 | 21.06 | 22.81 | 56.91 |

The shared selector lowered the score by 1.61 mm versus hybrid (paired 95% interval 1.38–1.85 mm), and 0.78 mm versus fixed (0.63–0.93 mm). The estimated improvement versus separate axes was inconclusive [−0.02, 0.11] mm. The two repeat training seeds gave 31.56 and 31.60 mm. These additional fits did not change the selected checkpoint.

| Condition | Earlier | Hybrid | Fixed mix | Shared | Shared minus hybrid, 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| Ordinary | **18.93** | 35.75 | 33.24 | 29.65 | −6.09 [−6.68, −5.54] |
| Delay | 91.24 | 26.90 | 26.27 | **26.17** | −0.73 [−1.01, −0.45] |
| Low traction | 51.56 | 38.24 | **37.13** | 38.21 | −0.03 [−0.56, 0.51] |
| Both | 106.74 | **32.07** | 33.01 | 32.51 | +0.44 [0.13, 0.76] |

The earlier model received 39.4% of the mixture on ordinary terrain on average, versus 0.13% under both changes. The hybrid received 29.2% and 64.7% respectively. A still window cannot resolve the response to a later turn. Even with the selector the lowest-excitation quarter scored 56.10 mm. Model choice does not replace independent time checks. With a +0.08 rad/s gyro bias the shared score increased to 37.74 mm and with a 100 ms history delay to 52.61 mm. Under that delay a fixed mix gave 52.18 mm.

## Host cost

For each of 384 tuning histories, fit one state then predict 21, 3, 21 and 3 action sequences, each 20 steps long. These match the shape of the tracker's two optimization rounds. The same pre-generated plans go to each model, in rotating order after eight warmups. Times include validation, conditioning, prediction and integration. They exclude proposal generation, evaluation of costs, terrain and transport. Other simulations were running on this Apple M4. Times are milliseconds. The median of the total need not equal the sum of the two medians.

| Motion model | Prepare median | Predict median | Total median | p95 | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier | 0.16 | 1.02 | 1.19 | 2.58 | 2.75 | 2.93 |
| Hybrid | 0.62 | 3.22 | 3.92 | 6.87 | 7.84 | 8.18 |
| Two | 1.25 | 5.74 | 7.15 | 11.01 | 12.50 | 14.21 |
| Four, shared | 1.70 | 10.58 | 12.44 | 17.43 | 19.69 | 21.83 |

The three source datasets with 18,432 histories, all forecast caches, seven fits, scores and timing decisions reproduced exactly on the same software stack. Confirmation report SHA-256 is `1ba79f6aa09533e3c6f7e7e4857f09572931eefa79b69045dce580e2d934090c`. Original timing record is `270ad16b39f310021fce1eb8f279a1a98ed67518e70dd7cd90b6f23d2e635759`. Measure on the intended vehicle computer under competing load before making timing assumptions.

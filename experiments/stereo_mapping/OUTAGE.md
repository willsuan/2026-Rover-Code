# Five consecutive missing right images

The [main comparison](PROTOCOL.md) reveals each target before starting the next interval. This separate stress test never reveals a missing right exposure to the predictor. It was designed after seeing the section 20 single-exposure result. It is exploratory, with no additional fitting or independent test claim.

Take a fresh stereo pair at offsets 0, 64, 128 and so on from each section start. Keep only anchors with five subsequent timestamps. Use the same trained temporal filter. Both estimates start with exactly the same one measured depth field. Do not carry a map from earlier anchors.

* **Direct** estimates motion from the anchor left to the current left. It can attempt again after a refusal.
* **Chained** tracks one left-to-left interval at a time. Compose those transforms and project the original measured map to the new optical frames. The previous projected left depth supplies the scale for the next PnP step. Do not measure new stereo, feed back synthesized values, or chain through a lost step. At the first missing image the two methods are identical.

Both use the original pair for historical appearance. They stop after five exposures or 3 s from the anchor. Retain every requested age in the denominator. On an unsupported pixel, refused estimate or expired window, carry the anchor right pixel and count its error. Report whole-image error, observed coverage and refusal counts per age. Include the comparison with carrying the original right and copying the current left. Report by age, since successive intervals are correlated.

The motion checks were selected for short increments. The longer direct baseline can fail their translation or rotation limits even when left tracking is otherwise possible. The chained estimate compounds errors. Never infer an available obstacle measurement from a plausible image.

## Observed stress test

Use the [recorded commands](README.md#recorded-research-comparison) to reproduce. Section 20 contributed 23 anchors and section 12 contributed 44, for **335 requested missing exposures**. Mean age is time elapsed from the complete anchor. Each error is mean absolute intensity over the full frame. Coverage and refusals are shown in **direct / chained** order. Refusals include expiration and remain in the error and coverage denominators.

| Section | Exposure | Age (s) | Carry | Left | Direct | Chained | Coverage | Refused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 1 | 0.464 | 21.443 | 24.486 | 5.349 | 5.349 | 83.60% / 83.60% | 0 / 0 |
| 20 | 2 | 0.844 | 22.612 | 24.816 | 6.202 | 6.081 | 83.45% / 83.47% | 0 / 0 |
| 20 | 3 | 1.207 | 22.989 | 24.890 | 8.010 | 7.579 | 77.48% / 77.59% | 1 / 1 |
| 20 | 4 | 1.550 | 23.104 | 24.957 | 10.217 | 8.645 | 70.36% / 73.81% | 2 / 1 |
| 20 | 5 | 1.928 | 23.868 | 24.711 | 12.930 | 10.013 | 60.39% / 69.37% | 4 / 1 |
| 12 | 1 | 0.319 | 18.312 | 18.913 | 5.383 | 5.383 | 77.98% / 77.98% | 0 / 0 |
| 12 | 2 | 0.583 | 19.564 | 18.909 | 6.679 | 6.511 | 75.76% / 75.77% | 1 / 1 |
| 12 | 3 | 0.858 | 20.506 | 18.803 | 9.285 | 7.774 | 66.81% / 73.49% | 5 / 1 |
| 12 | 4 | 1.118 | 20.839 | 18.816 | 14.385 | 9.017 | 42.34% / 69.44% | 18 / 1 |
| 12 | 5 | 1.395 | 21.130 | 18.711 | 18.539 | 10.405 | 18.75% / 64.56% | 32 / 1 |

At exposure five, direct motion on section 12 failed the left-track distribution check 21 times, found no consensus eight times, exceeded the motion bounds twice and expired once. Section 20 had one consensus failure, two motion-bound failures and one expiration. Both chains expired once at that age. Much of the aggregate difference comes from avoiding fallback.

Among fifth exposures where **both** motion estimates succeeded, chaining improved 17 of 19 on section 20 and 10 of 12 on section 12. Mean errors fell from 10.204 to 9.026 and from 10.064 to 9.227 on those subsets. Errors still grew substantially as the geometry aged. These measurements support short retrospective image recovery on this cart. They do not validate five-frame obstacle ranging or establish an acceptable camera timeout.

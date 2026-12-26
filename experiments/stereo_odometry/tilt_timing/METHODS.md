# Calibration and trailing gravity alternatives

[Protocol](PROTOCOL.md) · [Timing probe](clocks.py)

## Effective delay on development

The ratio of the two disagreement scores changes little. The chosen +1,050 ms delay reduces the average from 5.703° to 5.636°. The readings arrive at roughly 1 Hz and the camera intervals vary. Coarse visual interpolation and dynamic acceleration may be important. A separate inspection of camera acceleration and raw tilt on the development segments found weak, inconsistent correlations. We keep the declared clock control without fitting an acceleration response.

| Section | Best lag alone ms | Unadjusted ° | Best ° | Lag fitted without this section ms |
|---|---:|---:|---:|---:|
| 22 | −375 | 5.793 | 5.681 | 725 |
| 08 | 975 | 5.194 | 5.047 | 675 |
| 21 | 100 | 6.122 | 6.035 | 1,050 |

The full scan repeated exactly with SHA-256 `e0251ec8d3e19c4fa2c7736efdc608987aa3534f5ec69fe347d7b32d00d4a3e4`. None of the individual or combined minima lies on a grid boundary. Both sign and magnitude disagree across sections. This is weak evidence for a shared time adjustment.

## Fixed alternatives for vertical development

Keep Steady as the common orientation and heading source. Use the original measured launch on a connected first segment. After an interruption, transport the first six measured tilt readings through within-segment camera rotations. Align their robust mean to down at the first camera tick with all six in hand. Start a fresh segment there and discard earlier unsupported steps. Use only tilt in the development comparison. Save the sun observations for the complete retrospective streams.

* Clock carries a tilt reading forward from the inferred physical sample time to its reported time using the camera rotation between the two. If the effective sample is later, defer it and apply it at that later time. Keep late arrivals stale regardless of the clock hypothesis. Skip a correction with no supporting visual history.
* Constant uses one small, camera-fixed pitch offset about the rectified right axis. Estimate the change in each vertical leg from the first-order sensitivity of its integrated displacements. Give each section and length equal weight and use robust residuals, regularization and a 2° bound. Use the identical pitch adjustment in Both. Apply this offset only with a fresh accepted tilt observation within five seconds.
* History transports tilt readings into a common visual frame and reduces their influence with a smooth angular residual weight. Align the resulting direction to down with a minimal rotation while preserving the original heading source. Require at least three readings, reduce weight for a small history and bound the difference from Steady to 3°. Use the same five-second freshness rule. Compare 10, 30 and 60 second histories with the reported timestamps and no pitch calibration. Also compare 30 s with just the clock correction, just the constant, and both.

Test the same translation stream on every pass. Each alternative can affect only a future translation. Preserve all declared alternatives through selection. Cross-validate on the fixed connected development windows before inspecting new retrospective height forecasts.

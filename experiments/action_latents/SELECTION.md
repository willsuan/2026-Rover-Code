# Development decision for seven simulated drives

This locks the non-pretrained model family before any analysis of calibration or held-out outcomes. The synthetic producer may render the remaining partitions and precompute their observations independently. Only fit and development feed the decisions below. The one frozen-video comparison has a separate lock because it requires a GPU feature pass. Both locks are required for the final comparison.

The [primary selection](locks/primary.json) has SHA-256 `462980696e02bb7885f2052ccaa308bca6c6eb4f83e3e41e4be96995c130c6d1`. It binds all 13 complete fits and their two development reports. Two CPU runs produced the same 13 identities, including curves and weights. A second development pass reproduced the forecasts byte for byte. The 1,024 development starts contain 7,168 simulated continuations. No control on this page is a measured field result.

| Predictor | Endpoint error in mm | Wrong request in mm | Brier loss | Within-start retrieval |
|---|---:|---:|---:|---:|
| Ideal differential drive | 325.48 | — | — | — |
| Adaptive planar dynamics | 86.92 | — | — | — |
| Previous stereo and contact screen | 39.93 | 242.30 | .0248 | — |
| Physical supervision alone | 33.28 | 243.44 | .0203 | 13.7% |
| Detached average teacher | 32.92 | 243.86 | .0197 | 63.3% |
| Variance and covariance | 33.26 | 243.18 | .0205 | 71.6% |
| Distribution matching | 33.39 | 243.26 | .0202 | 83.2% |
| One-sided supply correction | 33.26 | 243.42 | .0202 | 72.3% |
| Three independent seeds averaged | 32.63 | 242.81 | .0194 | — |
| Shared prediction across commands | 130.90 | 130.90 | .0329 | 14.3% |
| No residual connection | 34.91 | 243.36 | .0222 | 59.9% |
| No wheel rates or wheel-derived inputs | 56.55 | 243.08 | .0300 | 62.8% |
| No RGB context | 33.48 | 243.22 | .0203 | 47.3% |
| Width 24 | 33.97 | 243.50 | .0237 | 56.6% |
| Distilled width 24 | 34.27 | 243.90 | .0226 | 57.9% |

Retrieval compares each predicted four-step embedding to the seven future camera and rate embeddings from its own start. Chance is 1/7. The physical-only network has no teacher target in its loss. A higher retrieval score can coincide with worse physical prediction. The one-sided correction increased encoder rank from 7.37 to 16.48 relative to the plain teacher with little change in error. Distillation reduced the small model's Brier loss slightly and increased mean distance error. Ranking these approaches by latent loss alone would miss both effects.

## Freeze the comparisons

Retain the named `sadl` method with endpoint ranking as the single primary comparison against `paired`. Apply both the calibrated link-height veto and each method's own calibrated strike screen at 1%. Use identical support for all full-sensor models. Report the ungated, height-only, and individual probability screens as diagnostics. This height veto comes from the earlier geometric strip calculation on a fixed reference path. It shares the same depth exposure and cannot independently catch a misassociated frame. The secondary 5% level is exploratory. A direct or latent method sees exactly the same admissible options as its endpoint counterpart. If no option remains, hold.

Preserve the arithmetic ensemble, the best Brier and endpoint predictor here, as a secondary comparison and as teacher for the 45,365-parameter student. Compare an average of three models with the extra cost of three evaluations. Report the performance of original and distilled small models separately. Do not replace the primary test with a favorable diagnostic or infer physical safety from high coverage.

Compare frozen and combined features at the original precision. Reuse those fits, masks and full-precision calibration for the reduced-precision encoder pass. For transferred observations with missing center columns or no pixels, do not pair unchanged pretrained features with corrupted inputs. Report these interventions on the compact models. Non-overlapping optical identities must block real replay even if a deliberately substituted camera looks plausible in this diagnostic.

The [analysis protocol](PROTOCOL.md) and [training contract](TRAINING.md) describe the unit of evidence and predeclared decision rule. Preserve individual starts, paired shifts, and failures.

## Frozen video selection

The [video selection](locks/video.json) has SHA-256 `a1b04ed295a79b99f9b408ca9dbfe942db9d71647d6947125e17bf9cdcf66b0e`. Two complete training runs and two development passes matched. The two development fits use the same 6,144 training and 1,024 development starts as the primary comparison. Retain both without changing the primary test.

| Predictor | Endpoint error in mm | Wrong request in mm | Brier loss | Within-start retrieval |
|---|---:|---:|---:|---:|
| Frozen video features | 32.95 | 243.21 | .0208 | 60.3% |
| Frozen and compact together | 32.90 | 242.85 | .0212 | 72.9% |

Both receive motion history, the strip predictor and geometric observations. Only the camera context changes. At this scale both have slightly larger endpoint error and Brier loss than the compact three-seed average. The [compute audit](VIDEO.md) measures the additional cost. Keep the selected weights fixed for the separate BF16 evaluation. Smaller frame sizes are a development-only timing and sensitivity study.

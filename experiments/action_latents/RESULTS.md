# Which of seven requests should the rover try?

[Design](PROTOCOL.md) · [Training](TRAINING.md) · [Selection](SELECTION.md) · [Held identities](locks/evaluation.json) · [Camera check](association/RESULTS.md) · [Video precision](VIDEO.md)

**The primary simulation comparison passed.** On 2,048 unseen starts the compact action predictor chose 376 useful drives, compared with 270 for the previous paired system. Both selected zero strikes at the strict setting. The new predictor still held on 1,380 starts, including 1,376 where at least one of the seven alternatives was strike-free. On deliberately substituted images it selected **31 strikes**. Keep this a passive test.

## What changed

The primary comparison was fixed before calibration. It uses the single `sadl` model, physical endpoint cost and the intersection of the strict 1% height and probability screens. Each threshold comes from the third lowest score among the 395 calibration starts containing a strike. The full calibration population was 3,072. The percentage is the setting for admitting any striking option within a positive start under matched sampling. It is neither a per-drive collision probability nor a field guarantee. The geometric and neural screens use the same stereo exposure.

The forward goal is 1.2 m away. A useful choice avoids a strike and costs within 0.05 m of the best strike-free continuation. Pose cost includes 0.40 m per radian of heading error. A terminal arrival ends within 0.15 m and 15° of the goal without a strike. The two definitions count different events. There are 14,336 nominal simulated continuations. Of those, 771 struck, 255 starts had at least one strike and four had no strike-free option.

| Forward goal | Previous | Primary | Change per 100 starts | Paired 95% interval |
|---|---:|---:|---:|---:|
| Useful | 270 | 376 | +5.18 | +4.15 to +6.20 |
| Terminal | 164 | 254 | +4.39 | +3.52 to +5.32 |
| Held | 1,510 | 1,380 | −6.35 | −7.42 to −5.27 |
| Selected a strike | 0 | 0 | 0 | All paired differences zero |

Of the useful decisions, 112 gained and six lost relative to the previous model. For the four offset goals combined, 1,287 of 8,192 became 1,639 of 8,192. They share the same starts. The intervals use 4,000 resamples of entire starts. All-zero empirical differences cannot bound unobserved events.

## Do actions matter?

On the same starts, deliberately pairing a prediction with the wrong command increased the primary mean endpoint error from 32.19 to 242.30 mm, Brier loss from .0226 to .0685, and reduced strike ordering from 96.7% to 19.8% on 251 starts with both outcomes. The network that shared one prediction across requests scored 130.10 mm before and after permutation. The differential-drive and adaptive planar baselines scored 327.94 and 89.19 mm. The previous paired reference uses learned stereo and motion dynamics.

The following diagnostics reuse the nominal test starts. All use the same geometric veto, with a separately calibrated risk cutoff per model. None of these rows selected a strike at this setting. Retrieval asks which of seven future encodings matches the request. Chance is 14.3%. AP denotes average precision for strikes. ECE is the absolute calibration gap in ten bins weighted by bin size.

| Predictor | Mean / p95 endpoint, mm | Brier | AP | ECE | Retrieval | Useful | Terminal | Held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous paired | 40.03 / 135.58 | .0247 | .705 | .0058 | — | 270 | 164 | 1,510 |
| Physical loss only | 32.08 / 95.34 | .0213 | .804 | .0098 | 14.1% | 364 | 247 | 1,389 |
| Moving teacher | 31.95 / 93.56 | .0208 | .807 | .0081 | 63.7% | 377 | 255 | 1,376 |
| Variance and covariance | 32.31 / 94.46 | .0232 | .774 | .0110 | 71.1% | 381 | 256 | 1,372 |
| Distribution matching | 32.17 / 94.35 | .0226 | .781 | .0094 | 82.5% | 386 | 257 | 1,369 |
| One-sided correction, primary | 32.19 / 94.34 | .0226 | .782 | .0096 | 71.8% | 376 | 254 | 1,380 |
| Three seeds | 31.46 / 93.02 | .0200 | .819 | .0057 | — | 361 | 246 | 1,398 |
| Shared across commands | 130.10 / 242.65 | .0347 | .516 | .0139 | 14.3% | 256 | 202 | 1,561 |
| No physical residual | 34.43 / 97.08 | .0232 | .784 | .0128 | 59.7% | 206 | 129 | 1,719 |
| No RGB context | 32.02 / 93.94 | .0221 | .787 | .0099 | 47.7% | 337 | 221 | 1,429 |
| Frozen V-JEPA 2 context | 31.95 / 94.76 | .0215 | .802 | .0096 | 61.1% | 369 | 251 | 1,384 |
| Frozen and compact | 31.62 / 92.90 | .0230 | .780 | .0115 | 72.8% | 357 | 242 | 1,410 |
| Width 24 | 33.32 / 98.02 | .0243 | .720 | .0054 | 56.4% | 339 | 225 | 1,420 |
| Distilled width 24 | 33.40 / 97.83 | .0242 | .719 | .0059 | 57.4% | 374 | 251 | 1,379 |

The primary path error averaged 18.13 mm over four samples. Heading error was 28.36 mrad, the signed rolling-distance proxy erred by 19.97 mm and the peak tilt estimate by 2.90 mrad. The ensemble scored 17.79 mm, 27.52 mrad, 19.05 mm and 2.68 mrad respectively.

The primary model beat physical supervision in useful choices by 0.59 percentage points, with a paired interval of 0.20 to 0.98. It trailed distribution matching by 0.49 points, with interval −0.83 to −0.20. Its difference from the moving teacher included zero. These exploratory intervals share starts and are unadjusted for multiple comparisons. This experiment does not establish a general advantage for the SADL-inspired correction. The larger frozen video model offered no clear useful-choice advantage. Distillation gained 35 useful choices over the identically sized student control while slightly increasing mean endpoint error.

## Direct action or search

Hold the model, supported set, screens, requested pose and recorded continuations fixed. The direct head votes once for a steering template. Latent search ranks all four-step predicted embeddings against a target key. Endpoint search ranks decoded poses by the target cost. These are inspired by the direct and search approaches, using a small discrete menu.

| Model | Direct, useful / terminal | Latent, useful / terminal | Endpoint, useful / terminal |
|---|---:|---:|---:|
| Primary | 352 / 250 | 367 / 251 | 376 / 254 |
| Ensemble | 337 / 242 | 356 / 245 | 361 / 246 |
| Frozen | 346 / 243 | 364 / 248 | 369 / 251 |
| Combined | 337 / 239 | 352 / 240 | 357 / 242 |
| Distilled | 349 / 245 | 364 / 248 | 374 / 251 |

Direct minus endpoint on the primary model was −1.17 points of usefulness, interval −1.76 to −0.59. Latent minus endpoint was −0.44, interval −0.88 to −0.05. Keep the explicit endpoint ranker for this fixture. The study cannot determine compute savings from removing search because all heads share a forward pass.

## What breaks

Coverage counts starts for which all 28 positions fell inside the 90% simultaneous radius. The primary radius was 134.58 mm, down from 182.53 mm. The ensemble used a varying radius averaging 100.88 mm on the nominal trial, with 89.89% simultaneous coverage. Keep cutoffs fixed on every change below. The last row is the separately trained wheel-free model with its own strip.

| Input | Starts | Mean error, mm | Covered | Useful | Terminal | Strikes | Held |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 2,048 | 32.2 | 90.0% | 376 | 254 | 0 | 1,380 |
| Opposing steps | 1,024 | 45.5 | 76.9% | 141 | 81 | 0 | 773 |
| Changed lag and grip | 1,024 | 88.3 | 64.5% | 266 | 29 | 0 | 605 |
| Center missing | 2,048 | 74.9 | 61.2% | 0 | 0 | 0 | 2,048 |
| Full image loss | 2,048 | 92.2 | 57.9% | 0 | 0 | 0 | 2,048 |
| Wrong exposure history | 2,048 | 115.8 | 39.1% | 277 | 181 | 31 | 1,401 |
| Biased yaw rate | 2,048 | 69.9 | 73.9% | 393 | 282 | 1 | 1,320 |
| No wheel readings | 2,048 | 56.1 | 90.4% | 14 | 6 | 0 | 2,012 |

With support alone the primary model picked 133 strikes on nominal inputs. The risk-only 1% screen picked one. The strict geometric screen alone picked one. Their intersection picked zero but gave up considerable coverage. Loosening both to 5% increased useful picks to 1,280 with one strike on nominal data, 517 with nine strikes on opposing steps and 664 with two strikes on lag and grip. These are screening diagnostics and do not authorize reconfiguration.

## Verify

Each cluster evaluation ran twice with file verification. From the repository root supply the original unpacked calibration folder with both forecast archives, and an evaluation root with the 13 named folders. [Recount](recount.py) needs NumPy only. It independently reconstructs thresholds, geometry and risk masks, choices including ties and holds, and the paired primary interval. All **20,357,120** choices matched across repeated methods, goals, screens and interventions. This total is a software check and does not increase the sample size.

```bash
python experiments/action_latents/recount.py "$calibration" "$evaluation" "$out/recount.json"
python experiments/action_latents/recount.py "$calibration" "$evaluation" "$out/recount.json" --verify
```

The reference report digest is `a5c1c159148346759f374084f3f9244535ec23b71031f7da6b088cc84033bfc3`. For a new simulation, preserve new identities separately and report changes in hardware or numerical libraries. Do not rewrite an old lock to make a new run appear identical. See the [cluster guide](cluster/README.md) for generation, training and file layout.

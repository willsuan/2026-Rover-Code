# Where the learned terrain model actually helps

**Retain the linear height correction as the reference camera controller.** The paired recurrent correction had the lowest mean position error on the standard courses. Its additional gain over height was 1.72 mm. It gave up one completion there, lost the tracking advantage under poor camera conditions and did worse on the combined stress. The larger gains came from accounting for motion response and visible terrain at all.

These are [frozen comparisons](PROTOCOL.md) with a simulated articulated mechanism, an assumed noisy pose provider and a known route. The controllers try to follow the reference through the scene. They do not select a new obstacle-free reference. All trials, including early failures, stay in the denominator.

## Standard courses

384 courses, including 62 with no obstacles. The tracking columns report the mean and 95th percentile of per-course mean position error across 410 recorded samples, including the final settling interval. The terminal column is mean position error at the final pose. Variation is the average over the two sides of the sum of all absolute requested speed changes on that course. Success uses all of [the joint criteria](README.md#comparators).

| Method | Mean, mm | P95, mm | Terminal, mm | Variation, m/s | Settled | Successful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Feedback | 62.50 | 160.73 | 28.06 | 2.72 | 380 | 367 |
| Kinematic | 80.41 | 162.09 | 42.34 | 2.72 | 382 | 336 |
| Identified | 42.74 | 125.05 | 17.39 | 2.17 | 380 | 372 |
| Adaptive | 41.33 | 114.75 | 16.28 | 2.17 | 382 | 374 |
| Linear height | 32.92 | 91.86 | 14.78 | 2.16 | 382 | 374 |
| Ordinary recurrent | 31.86 | 82.99 | 14.51 | 2.15 | 381 | 372 |
| Paired recurrent | 31.19 | 81.71 | 14.87 | 2.15 | 381 | 373 |
| Sampling | 46.65 | 122.37 | 18.89 | 3.10 | 377 | 368 |

No standard trial latched a stop. Paired minus adaptive averaged −10.14 mm in tracking error with a paired 95% interval of [−11.64, −8.65] mm. Paired minus height was −1.72 [−2.73, −0.75] mm in tracking and +0.09 [−0.53, +1.09] mm at the endpoint. The paired versus ordinary training comparison yielded −0.67 [−1.52, +0.02] mm. This panel gives limited evidence for a specific benefit from the paired loss.

Optimizing the wrong dynamics was costly. A no-slip model increased tracking error compared with direct feedback. Among the two searches using the same adaptive model and 48 forecasts per decision, damped least squares reduced mean error by 5.32 [4.20, 6.48] mm versus cross-entropy sampling. It also had lower command variation and six more completions. Equal forecast count does not imply equal latency.

## Matched stress courses

128 cases per condition, including 27 with no obstacles. Cells show **successful courses** followed by mean tracking error in millimetres. Rerun each controller per condition. The five non-camera arms preserved their complete trial digests when only camera conditions changed.

| Method | More lag | Higher obstacles | Poor camera | Combined |
| --- | ---: | ---: | ---: | ---: |
| Feedback | 75 / 130.52 | 50 / 471.85 | 122 / 58.65 | 20 / 570.36 |
| Kinematic | 9 / 157.71 | 53 / 474.31 | 119 / 76.97 | 0 / 544.12 |
| Identified | 109 / 79.80 | 67 / 456.49 | 124 / 39.98 | 34 / 552.44 |
| Adaptive | 118 / 63.88 | 68 / 438.79 | 126 / 38.77 | 41 / 514.24 |
| Linear height | 124 / 44.84 | 71 / 400.18 | 125 / 31.96 | 42 / 489.80 |
| Ordinary recurrent | 122 / 43.66 | 75 / 388.85 | 125 / 32.73 | 41 / 500.35 |
| Paired recurrent | 125 / 41.70 | 74 / 386.03 | 125 / 32.74 | 42 / 498.01 |
| Sampling | 113 / 69.98 | 58 / 459.70 | 123 / 43.48 | 38 / 549.35 |

With added lag, paired improved tracking by 22.17 [16.71, 29.02] mm over adaptive and increased joint success by 5.47 [1.56, 9.38] percentage points. Compared with height, its tracking difference was −3.14 [−8.60, +0.13] mm. Its disadvantage under poor camera conditions was 0.78 [0.20, 1.43] mm. On combined stress, both achieved 42 successes and height tracked better by 8.21 [1.49, 16.17] mm.

## Failure analysis

On taller obstacles, height recorded 37 stops and paired 36. Combined stress produced 42 and 43 stops respectively. Every such stop followed a sampled non-tire contact. The remaining failures include endpoint, heading and settling violations. Contact counts refer to the original 20 ms endpoint observer. [High-rate review](../contact_study/README.md) keeps these choices fixed while inspecting the intermediate 2 ms solver samples as well.

For protecting the mechanism the highest priority is an independent check **before** the hazardous approach. The original stop rule observes a failure after it happens. A low predicted trajectory error, a successful terminal score or a lack of sampled forces cannot establish clearance.

All intervals here are descriptive percentiles of 4,000 paired resamples of course IDs, conditional on fitted models and settings. Related contrasts share cases. The observations provide no evidence about the actual onboard clock, camera registration, actuator gains, unobserved terrain, structural tolerances or independent stopping authority.

## Reproduction and finer timing

Re-running the full panel reproduced all 7,168 trajectories and record digests. A separate [solver audit](../contact_study/trajectory_audit.py) replayed the archived controls at 20 ms, checking all saved poses, the original hold tick and the endpoint-derived outcomes. It inspected the forces already computed at the intermediate 2 ms solver steps as well.

| Condition | Runs | Any contact, 20 ms | Any contact, fine | First detected earlier | Maximum observed lag |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 3,072 | 0 | 0 | 0 | — |
| Lag | 1,024 | 0 | 0 | 0 | — |
| Higher | 1,024 | 305 | 305 | 266 | 748 ms |
| Poor camera | 1,024 | 0 | 0 | 0 | — |
| Combined | 1,024 | 345 | 345 | 310 | 658 ms |

For these particular closed-loop runs, no additional trajectory became a contact failure. Among the 650 runs with a measured impact, 576 showed one sooner. A delayed reading can be a second contact after a missed transient. The peak involved a front link in 604 runs, a middle link in 30 and a rear link in 16. The original reaction remained unchanged. This says nothing about reaction timing on a real device. Compare the [different open-loop result](../contact_study/README.md#higher-rate-recount), where five entire contact cases were missed by the slower sampling rule.

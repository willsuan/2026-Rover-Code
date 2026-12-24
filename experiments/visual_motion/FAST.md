# Which camera estimates need to run?

The full camera gate places a mean forward weight of 0.0009 on the six-axis PnP solver and 0.0050 on two-time stereo without encoders in development. Those estimates can still help indirectly as evidence of inconsistent tracks. This is a separate ablation, specified before the primary test scores. It does not change the earlier [selection](PROTOCOL.md) or the camera used to train the response model.

* Refit the corrected gate with only the fixed-gyro translation solver, then with that solver plus direct intensity alignment. Blank the excluded entries in the archived observations before encoding. Preserve all frame and feature-quality evidence that the narrower solver can actually measure.
* Verify the reduced pixel path separately. Decode the same two images and use the same gyro increment for the full, paired and gyro-only paths. Require exact agreement in all retained features, valid flags and velocities. A missing camera input must still reduce to the frozen local estimate.
* Compare five-second endpoint error, p95 and >80 mm counts for all three arms on every test recording. Only the drive is the unit of replication. Keep appearance changes paired and separate. Measure CPU work for full image updates in rotated order on identical inputs, excluding image generation, logging and compilation. Separate missing intervals. Report quantiles and deadline misses. The input images are small and pre-rectified. The tests cannot settle device latency.
* The primary speed comparison is full versus paired without encoders. Treat a trimmed variant as a performance candidate only if development improves on the full gate in both mean-plus-quarter-p95 and median computation time. Inspect the independent error differences and failure cases before any further use.

## Independent comparison

All three variants were retrained and checked on the same development and independent data with zero or six encoded wheels. The full model remains the research reference. On development, the no-encoder objective in mm was 35.62 full, 35.28 paired and 43.05 gyro. The full / paired median times were 11.95 / 9.06 ms over 2,346 complete intervals. The reduction satisfied the development rule. Independent recordings exposed an accuracy cost.

Each cell below gives mean endpoint error in mm and number over 80 mm. The paired path runs both measured-rotation translation and direct intensity refinement. The gyro column still uses stereo and temporal matching. Only its absolute rotation comes from the gyro.

| Condition | Full, none | Paired, none | Gyro, none | Full, six | Paired, six | Gyro, six |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary, 512 | 9.2 / 0 | 9.4 / 0 | 11.4 / 0 | 6.6 / 0 | 6.7 / 0 | 7.9 / 0 |
| Combined, 256 | 9.8 / 0 | 10.9 / 0 | 14.2 / 0 | 8.5 / 0 | 8.8 / 0 | 10.6 / 0 |
| Dust, 256 | 19.2 / 7 | 23.0 / 6 | 50.4 / 39 | 12.8 / 0 | 13.7 / 2 | 20.9 / 2 |
| Stripes, 256 | 97.2 / 129 | 103.1 / 139 | 108.1 / 148 | 30.9 / 7 | 32.4 / 8 | 36.2 / 12 |
| Blur, 256 | 41.6 / 33 | 42.7 / 36 | 47.6 / 42 | 19.1 / 2 | 19.2 / 2 | 19.9 / 3 |
| Gaps, 256 | 45.5 / 29 | 46.1 / 32 | 46.6 / 35 | 13.4 / 0 | 13.4 / 0 | 14.5 / 0 |
| All lost, 256 | 94.1 / 132 | 94.1 / 132 | 94.1 / 132 | 34.9 / 7 | 34.9 / 7 | 34.9 / 7 |

Without encoders on combined drives the paired variant cost 1.16 mm on average (paired interval 0.68–1.70 mm), improving 98 drives and worsening 158. Its p95 rose from 21.02 to 23.21 mm. In low contrast the cost was 3.82 mm (2.55–5.15 mm) and p95 rose from 45.93 to 67.02 mm. Dropping both geometric checks has a cost despite their small average forward mixture weights.

## Wall-clock observations

Measured on one shared Apple silicon host with one thread requested from OpenCV. The same build reported ten with this setting in a subsequent check. See the [serial repeat](../study_io/CAMERA.md). These are elapsed times under concurrent simulation load. No physical camera, transfer, middleware, operating temperature or onboard CPU budget was measured. The rotated comparison used the same 2,946 complete updates out of 3,300 opportunities, including six drives per independent condition.

| Method | Median ms | p95 ms | p99 ms | Peak ms | ≥20 ms | ≥100 ms |
|---|---:|---:|---:|---:|---:|---:|
| Full | 13.32 | 20.83 | 24.85 | 84.60 | 202 | 0 |
| Paired | 10.13 | 16.65 | 20.01 | 88.33 | 30 | 0 |
| Gyro | 7.24 | 13.43 | 16.63 | 23.25 | 4 | 0 |

The paired path finished first against the full path 2,116 times. Median within-update saving was 3.21 ms. A separate 16-drives-per-condition run had 7,856 complete full updates (13.36 ms median, 21.28 ms p95, 629 at least 20 ms and none at least 100 ms) and 944 incomplete updates (0.40 ms median). Reading precomputed optical evidence alone required 0.31 / 0.33 ms median and 0.97 / 1.03 ms p95 with zero / six wheel channels. This is a 100 ms camera stream. Never put the image work on the 20 ms motor or receipt thread.

Keep the full estimator unless measured integration latency justifies revisiting the trade. In particular, the 100 ms image interval also contains acquisition, transport and other processing. A timing test on a laptop cannot reserve any of that time on the vehicle.

Regenerating the 66 test recordings returned the same observations and errors (report `96e000dc23249f978badf122514ad7b561416af947c8a8f7b3c3f6de74ffc85c`). On that repeat, medians were 13.48 / 10.36 / 7.44 ms for full, paired and gyro. Counts at 20 ms or later were 226 / 32 / 5 and none reached 100 ms. The second pass over precomputed evidence had one 22.51 ms update. Mean and median compute cost alone hide interruptions.

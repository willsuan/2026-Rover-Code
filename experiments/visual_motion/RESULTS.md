# When images reveal wheel slip

[Methods](PROTOCOL.md) · [Reproduction](README.md) · [Speed comparison](FAST.md) · [Diagnostic recording](../../tools/rover_lab/visual.md)

**On 256 combined simulated drives without encoders**, using the camera lowered five-second endpoint error by a mean 84.35 mm. The paired 95% bootstrap interval for the reduction is 74.21–96.14 mm. Error fell on 254 drives and rose on two. Both observers saw the same issued requests and measured gyro. The camera estimator also beat direct alignment by a mean 10.42 mm (9.05–11.91 mm), improving 222 and worsening 34. The temporal correction added 1.87 mm on average over a temporal mixture alone. It hurt 100 of 256 drives.

The model trained on 3,072 drives. Development used 512 different drives to select the corrected temporal estimator. A third split of 256 set the diagnostic radii. There are 3,072 test recordings, including matched changes to the same commands and appearances on the same mechanical drives. Only the 256 independent drive indices in the primary condition enter the primary interval. The five-second score has no information about success under closed-loop control or physical sensor quality.

## Combined mechanics, ordinary texture

Distances are mm. Path is the mean positional error across the 50 completed blocks, then averaged over drives. The final column counts endpoints strictly farther than 80 mm. It does not score heading, contacts or stopping. A failed visual interval uses the local motion estimate.

| Observer without encoders | Mean | Median | p95 | Worst | Path | >80 |
|---|---:|---:|---:|---:|---:|---:|
| Nominal command response | 503.2 | 489.6 | 751.5 | 1,515.3 | 459.4 | 256 |
| Local learned response | 94.1 | 81.6 | 166.3 | 904.0 | 106.7 | 132 |
| PnP | 68.5 | 63.1 | 126.2 | 256.3 | 39.3 | 78 |
| Two-time stereo | 58.6 | 57.8 | 92.9 | 113.2 | 33.5 | 35 |
| Measured rotation | 45.7 | 46.5 | 70.4 | 93.6 | 27.5 | 6 |
| Direct alignment | 20.2 | 18.8 | 37.1 | 108.1 | 13.1 | 3 |
| Geometric guards | 20.3 | 18.6 | 38.8 | 108.1 | 13.1 | 3 |
| Bounded adjustment | 47.3 | 35.3 | 95.8 | 510.9 | 49.0 | 25 |
| Fitted constant mix | 69.1 | 59.2 | 120.9 | 676.7 | 80.8 | 60 |
| Per-interval learned mix | 14.0 | 11.3 | 31.8 | 99.6 | 8.9 | 1 |
| Temporal mix | 11.7 | 10.0 | 23.9 | 74.2 | 7.2 | 0 |
| Temporal mix and correction | **9.8** | **8.9** | **21.0** | **40.8** | **5.8** | **0** |

With six measured wheels, mean error fell from 34.9 to 8.5 mm (26.35 mm reduction, paired interval 16.98–37.73 mm). It improved on 227 drives and worsened on 29. Median, p95 and maximum were 7.9, 18.7 and 29.0 mm. Path error averaged 5.1 mm. Seven endpoints exceeded 80 mm before fusion, zero after. This does not establish that the real rover has six independent wheel readings.

## Where the estimate breaks down

Endpoint mean / p95 in mm. Ordinary has 512 drives, all other rows 256. Missing counts intervals with no valid solver, out of 25,600 for ordinary and 12,800 otherwise. From the first combined row down the recorded chassis motion, gyro and requests are identical within each drive. Texture and image loss alone changed the results.

| Test | Local, none | Camera, none | Camera, six | >80, none / six | Missing |
|---|---:|---:|---:|---:|---:|
| Ordinary | 30.9 / 88.3 | 9.2 / 21.9 | 6.6 / 15.0 | 0 / 0 | 5 |
| Reference | 55.5 / 126.5 | 8.8 / 20.2 | 8.3 / 18.8 | 0 / 0 | 11 |
| Delayed | 63.3 / 133.2 | 9.5 / 19.5 | 8.0 / 17.5 | 0 / 0 | 9 |
| Low grip | 59.4 / 129.6 | 8.4 / 18.8 | 8.5 / 18.4 | 0 / 0 | 8 |
| Taller steps | 88.0 / 244.5 | 10.0 / 20.4 | 9.7 / 20.0 | 0 / 0 | 7 |
| Combined | 94.1 / 166.3 | 9.8 / 21.0 | 8.5 / 18.7 | 0 / 0 | 8 |
| Combined, dust-like contrast | 94.1 / 166.3 | 19.2 / 45.9 | 12.8 / 27.5 | 7 / 0 | 78 |
| Combined, periodic bands | 94.1 / 166.3 | **97.2 / 204.2** | 30.9 / 56.3 | 129 / 7 | 679 |
| Combined, blur and registration | 94.1 / 166.3 | 41.6 / 121.8 | 19.1 / 38.7 | 33 / 2 | 806 |
| Combined, eight lost images | 94.1 / 166.3 | 45.5 / 98.7 | 13.4 / 30.7 | 29 / 0 | 2,309 |
| Combined, no images | 94.1 / 166.3 | 94.1 / 166.3 | 34.9 / 54.4 | 132 / 7 | 12,800 |

On stripes the no-encoder correction made 138 drives worse. Its mean change was +3.09 mm, with the paired interval spanning −6.70 to +11.60 mm. A gain was not demonstrated. Direct alignment by itself reached 532.4 mm mean error. Ground texture can create plausible, incorrect correspondences. The temporal model put more than 95% of both velocity weights on the local estimate during 4,912 supported intervals. The largest corrected stripe misses were 683 mm without encoders and 702 mm with six, both on drive 8. Simply averaging the two estimates offers no guarantee.

## Can we recognize a bad drive?

The 245th smallest calibration error gives a constant radius of 71.1 mm without encoders and 27.9 mm with six. The corresponding multiplicative factors on the accumulated learned error magnitude are 0.5870 and 0.5175. Here is the no-encoder audit. “Narrow miss” counts errors over 80 mm when the diagnostic radius was at most 80 mm. It is a subset of “Narrow”.

| Condition | Fixed covered | Learned covered | Median radius, mm | Narrow | Narrow miss |
|---|---:|---:|---:|---:|---:|
| Ordinary | 512 | 493 | 25.4 | 512 | 0 |
| Combined | 256 | 256 | 36.9 | 256 | 0 |
| Dust | 249 | 250 | 57.3 | 225 | 2 |
| Stripes | 112 | 181 | 110.9 | 19 | **14** |
| Blur | 214 | 242 | 95.2 | 80 | 2 |
| Gaps | 210 | 208 | 73.9 | 150 | **16** |
| No images | 106 | 244 | 186.2 | 1 | 0 |

Using a scale improves some shifts while under-covering on others. The camera failures cluster and the calibrated mixture differs from each individual condition. Never accept the learned radius as evidence of arrival. Repeat with measured optics, time mapping, camera-to-chassis pose, body rates and independent ground truth, keeping failures in the denominator.

## Verification

The streaming reader reproduced the batched coefficients and estimates over all 153,600 intervals per layout, including the matched appearance changes. Maximum absolute discrepancies were 3.43 × 10⁻⁷ m/s in velocity, 4.30 × 10⁻⁶ in the scale, 1.55 × 10⁻⁶ in mixture weights and 1.35 × 10⁻⁷ in any pose coordinate (m or rad). A fitted constant, per-interval network, temporal network and corrected network were each trained twice with identical results on the same build.

Development selection `ef0854854bc07b5b33b67884610d85c72c2e26e3fc17916b4082d0f10244391b`. Held-out report `47fa1eafd7733efe5b8373ec05a485aaf2bc4cf77a7d4290597e9730ae7e4496`. Streaming comparison `5b782230c18886e6f04e57cc8d6a713e4d6e9c9794079ff639609b7d260adada`. The [diagnostic subset](README.md#replay-the-difficult-texture-cases) keeps the pixel identities behind all 14 narrow stripe misses plus the worst case.

All 17 groups, covering 6,912 recordings across training, development, calibration and testing, were regenerated independently on the same machine. Inputs, optical observations, poses, exposure identities and refusal counts matched. The separate raw-pixel run over 176 held-out recordings also repeated (comparison `d0c6fcc5ee061dd7bba394f1a19fa10b088b2e2fbe1ab65dd464d80a6f1aff0f`). The second run's 7,856 complete updates took 15.01 ms median, 24.71 ms p95, and 44.47 ms maximum. 1,418 reached at least 20 ms. See the [timing comparison](FAST.md) for the first run and measurement limits.

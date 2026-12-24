# Does the view change a good decision?

**Yes on the simulated terrain.** Stereo improved the path forecast and the choice among seven paths. It helped most when a raised fixture really changed motion. Ordinary recurrent training performed about as well as training on paired differences. Keep the simple height model as a comparator. Keep independent collision and observation checks for all methods.

The [frozen comparison](PROTOCOL.md) uses 17,792 independent groups across seven partitions. A group shares its past and motor response, with three scene siblings and either one or seven future requests. All 69,504 outcomes come from a placeholder rig in simulation. The camera inputs are synthetic disparities. Neither geometry nor exposure timing is a surveyed CU installation.

## Where the endpoint moves

Mean absolute errors on the 2,048 new groups with one request per scene. Displacement is Euclidean, heading is wrapped. The final column measures the error in the **difference** between a raised and its matched flat endpoint. A camera-blind predictor sees identical inputs in both.

| Model | 2 s position (mm) | p95 (mm) | Flat (mm) | Raised (mm) | 2 s yaw (mrad) | Change (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion prior | 47.33 | 139.52 | 21.67 | 60.17 | 47.62 | 54.06 |
| Linear, blind | 45.66 | 112.24 | 37.86 | 49.56 | 47.57 | 54.06 |
| Linear, stereo | 28.12 | 75.91 | 21.69 | 31.34 | 22.11 | 18.04 |
| Recurrent, blind | 43.70 | 120.09 | 27.88 | 51.61 | 47.55 | 54.06 |
| Recurrent, stereo | 24.12 | 66.81 | 20.56 | 25.90 | 18.20 | 11.75 |
| Recurrent, stereo + paired loss | 24.08 | 66.13 | 20.62 | 25.81 | 18.09 | 11.47 |

Across 6,144 outcomes, the paired model reduced mean position error by 23.25 mm versus the motion prior (paired group bootstrap 95% interval 22.11–24.41 mm) and by 4.04 mm versus linear stereo (3.65–4.43). Against ordinary recurrent stereo, the change in mean endpoint error was −0.04 mm (−0.15 to +0.06). The paired loss reduced error in the matched scene difference by 0.27 mm (0.15–0.39). That small advantage did not consistently improve planning.

## Which request to choose

Regret is the excess actual cost above the best available request, in equivalent millimetres. The [cost](decisions.py) adds 400 mm per radian of terminal heading error. It omits collision and trajectory margin. The first target is straight ahead. Four secondary targets are offset to either side.

| Strategy | Best of seven, straight | Straight regret | Within 20 mm | Offset regret | Best of seven, offset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always centre | 41.80% | 22.53 | 60.55% | 90.72 | 4.44% |
| Motion prior | 58.66% | 12.33 | 77.60% | 5.74 | 75.16% |
| Linear, blind | 58.92% | 12.24 | 77.86% | 5.92 | 73.11% |
| Linear, stereo | 73.05% | 6.33 | 88.74% | 3.66 | 78.52% |
| Recurrent, blind | 59.05% | 12.30 | 77.86% | 5.56 | 74.54% |
| Recurrent, stereo | 76.69% | 4.74 | 91.67% | 2.53 | 82.31% |
| Recurrent, stereo + paired loss | 76.43% | 4.85 | 91.47% | 2.47 | 82.63% |

All 512 groups, 1,536 scenes and 10,752 simulated request outcomes are included. Paired stereo reduced mean straight regret by 7.48 mm versus the motion prior (6.30–8.69) and by 1.48 mm versus linear stereo (0.73–2.24). Against ordinary recurrent stereo, the paired estimate was +0.11 mm (−0.14 to +0.38). No non-tire contacts occurred for any request here.

## Failure cases

* **Taller fixtures alone** produced 107 non-tire contacts in 2,304 outcomes. Mean endpoint errors were 121.14 mm for the prior, 54.17 for linear stereo, 40.16 for ordinary stereo and 41.33 for paired stereo.
* **Degraded observations alone** produced mean errors of 47.89, 34.86, 29.94 and 29.76 mm in the same order. This corruption still left some stereo support in every drive. Missing terrain evidence must remain explicit in the operator and planner interfaces.
* **Both together** produced 410 contacts among 8,064 outcomes in 384 groups. The paired method's 63.26 mm mean narrowly beat linear stereo at 65.91, but the p95 was worse at 220.45 versus 214.92 mm. Straight regret fell from 67.16 mm with the prior to 43.05 mm with paired stereo. The paired method still selected **49 contacts in 1,152 straight choices** and **217 in 4,608 offset choices**. The difference from the prior's straight contact rate spans zero. Cost minimization cannot decide which requests are admissible.

Keep the observer as an offline comparison. Test the complete controller, independent veto and braking distance under signed frame and time conventions. Require a separate measured drive before drawing conclusions about the physical chassis.

## Cost of the preview

[Native geometry](../../tools/stereo_preview/README.md) and the NumPy reference produced identical sample weights across 53,376 synthetic disparity frames, 69,504 paths and 125,107,200 requested stencil locations. The largest height or height sample difference was below 3.73 × 10⁻⁹ m. Only 28,886,493 of those locations had measured support. A small numerical discrepancy says nothing about the physical accuracy of a depth camera.

The [timing experiment](latency.py) interleaves seven configurations per frame on a shared arm64 Mac under concurrent simulation work. It includes motion conditioning, the selected projection, forecasting seven paths and selecting by cost. The grid rows isolate projection. All rows exclude raw camera acquisition, disparity estimation, transport, decoding, disk access, safety checks and execution. Latencies are wall-clock milliseconds after 12 warm-ups, with one numerical library thread.

| Computation | Ranking p50 | p95 | Maximum | Combined p50 | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion only | 0.359 | 0.820 | 3.72 | 0.360 | 0.861 | 9.74 |
| NumPy grid | 2.681 | 4.135 | 17.79 | 1.874 | 3.161 | 13.95 |
| C++ grid | 0.197 | 0.456 | 0.68 | 0.153 | 0.336 | 2.73 |
| NumPy + linear | 4.519 | 7.017 | 38.01 | 3.622 | 6.480 | 24.07 |
| C++ + linear | 1.154 | 2.237 | 31.21 | 1.109 | 2.170 | 12.46 |
| NumPy + paired | 4.775 | 7.476 | 20.81 | 3.844 | 6.707 | 20.42 |
| C++ + paired | 1.348 | 2.906 | 13.36 | 1.291 | 2.924 | 9.93 |

The per-frame median speedups for the complete paired forecast are 3.44× on the 1,536 ranking frames and 2.86× on 1,152 combined frames. All choices and support arrays agreed between backends. The largest component discrepancy in the paths was below 6.17 × 10⁻⁹. No hard deadline or onboard throughput follows from these tests. The C++ label refers to geometry and sampling. Both use the same numerical model.

```sh
python -m terrain_forecast.latency measure run/terrain run/mobility/adaptive run/wheels/height run/wheels/paired run/timing --split ranking
python -m terrain_forecast.latency measure run/terrain run/mobility/adaptive run/wheels/height run/wheels/paired run/timing-combined --split combined
python -m terrain_forecast.latency verify run/timing
python -m terrain_forecast.latency verify run/timing-combined
```

### Follow-up on sampling

Contact counts above use the original observations every 20 ms. The [solver-rate audit](../contact_study/README.md#higher-rate-recount) kept all choices fixed. Adding each 2 ms integration sample increased the combined partition's count from 410 to 415, including 50 straight and 220 offset choices for paired stereo. Use the latter counts when assessing contact risk. This follow-up did not change the original score archive.

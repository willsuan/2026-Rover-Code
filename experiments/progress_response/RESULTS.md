# Forecasting the persistence of low progress

[Preselected comparisons](PROTOCOL.md) · [Model and replay](README.md) · [Inspect a saved drive](../../tools/rover_lab/low_progress.md)

**The learned loss of progress is useful as a diagnostic, with a large penalty for unobserved terrain.** On the deliberately difficult trajectories the persistent correction reduced the average two-second planar error by 420 mm relative to the original recurrent model. It helped 253 of 256 drives. On uniformly sampled rough drives it raised mean error by 9 mm and the number of large misses increased. High simultaneous coverage required very wide intervals. Keep these models outside motion authority.

The proposed requests were the actual issued requests in each simulated recording. Future states were excluded during prediction. No drive from the earlier diagnostic example contributed to these tests. This design cannot establish what would have happened under a different proposed control.

## Position error at two seconds

Each entry gives **mean / p95** in mm. For each drive first average errors over the three independent training seeds for each new model, eleven overlapping queries and four rough-ground appearances. The ordinary comparison has one appearance. The calibration and the offline reader use selected single checkpoints. No averaged model is deployed.

| Forecast | 256 selected | 256 random rough | 512 ordinary |
|---|---:|---:|---:|
| Fitted response | 592 / 945 | 187 / 301 | 23 / 67 |
| Original recurrent | 785 / 1170 | 142 / 410 | 30 / 110 |
| Fixed decay of recent progress loss | 714 / 1037 | **135 / 378** | 30 / 107 |
| Direct attenuation | 374 / 673 | 144 / 342 | 23 / 69 |
| Persistent attenuation | 365 / 645 | 151 / 352 | 23 / 68 |
| Persistence and ground alignment | **320 / 583** | 149 / 337 | 23 / 70 |

Paired changes use 4,000 resamples of whole drives. Negative values indicate lower error.

| Comparison | Selected change, mm (95% interval) | Random change, mm (95% interval) |
|---|---:|---:|
| Persistence less original | −420.3 (−447.4 to −394.0) | +9.1 (−8.7 to +25.7) |
| Persistence less fixed decay | −349.3 (−373.3 to −325.8) | +16.2 (−0.4 to +31.5) |
| Persistence less direct | −9.7 (−15.6 to −3.9) | +7.2 (+4.1 to +10.4) |
| Adding ground alignment to persistence | −44.2 (−54.4 to −34.5) | −1.3 (−6.7 to +4.1) |

Most of the selected-set gain was already present with direct attenuation. The temporal state accounted for a further 9.7 mm against that control. The mean selected errors for seeds 35716, 76148 and 93172 were 366.1, 368.7 and 358.9 mm with persistence. The ground-aware results were 301.2, 332.7 and 327.3 mm. In the ordinary group persistence changed the mean by −6.9 mm (−8.8 to −5.1) relative to the original. Adding ground alignment raised it by 0.6 mm (+0.3 to +1.0).

## Short forecasts and large misses

At 100 ms, persistence on difficult drives averaged 12.3 mm versus 18.1 mm for the original. At 500 ms, errors were 72.8 and 156.4 mm. Adding ground alignment yielded 12.4 and 64.1 mm. On random rough drives the fitted model had the lowest 100 ms mean, 6.3 mm. Direct attenuation had the lowest 500 ms mean, 34.0 mm.

At two seconds, 6,465 of the 11,264 difficult queries exceeded 250 mm with persistence versus 10,950 for the original and 5,975 with ground alignment. The worst single query after averaging errors across seeds was 1.493 m with persistence. The worst drive mean was 878 mm. On random rough drives the number of queries over 250 mm increased from 1,855 to 2,204. With ground alignment there were 2,235. The 11,264 predictions in either group come from 256 drives.

| Extra stress on the selected drives | Original mean, mm | Persistent mean, mm | With ground, mm |
|---|---:|---:|---:|
| Gap | 789 | 451 | 515 |
| No images | 810 | 671 | 678 |
| Camera raised | 778 | 314 | 351 |
| Camera tilted | 780 | 312 | 273 |

## Limits of the uncertainty output

For simultaneous success every one of 880 time points on a rough drive must lie within its radius, across eleven windows, twenty steps and four appearances. The cutoff is chosen without the test group label. Each entry lists **whole drives covered / mean radius at the first step / mean radius at two seconds** on the 256 selected cases. Radii are in mm.

| Model | Constant growth with time | Learned scale | Queries with learned first radius ≤80 mm |
|---|---:|---:|---:|
| Direct | 244 / 74 / 1481 | 246 / 203 / 4698 | 21 of 11,264 |
| Persistent | 236 / 72 / 1442 | 250 / 201 / 5390 | 1 of 11,264 |
| With ground | 234 / 62 / 1249 | 249 / 174 / 3437 | 51 of 11,264 |

The persistent learned radius covered 255/256 random rough drives and 510/512 ordinary drives. Even among the ordinary queries its average first contiguous prefix within 80 mm lasted only 89.7 ms. The constant-growth calibration gave exactly one step within 80 mm. Spatial accuracy, uncertainty and computational speed require separate acceptance criteria. These results support comparing mismatches on recordings. They do not justify a stop distance, terrain classification or confidence limit for CU.

## Reproduction

Nine training fits, selection, point scores and intervals repeated exactly. The numerical export contains the single development-selected checkpoints for the three models plus the independent tracking observer. The forecast history uses the original stereo translation as trained.

* Selection and calibration `d9b3403f9fb6b4b70d9e8ed49913274d8ec7c83c3f71585a7d756b2d12d5a3e1`
* Held evaluation `71881a30c33b6483a873c6bc6bd4d0862d6ccae33775232fddb9122600178844`
* Numerical file `bea69e7232751d2e416ed73cb221669d788bb36dd789c40ef0659b2e3726fa6a`

The underlying 32,768 mechanical searches and all 33 [camera groups](../slip_recovery/RESULTS.md) were regenerated on the same host. The [offline observation tool](../../tools/rover_lab/low_progress.md) also checked two ROS 2 bag imports and twelve native recording layouts with independent trajectory references. Portable and accelerated results agreed except for the implementation flag.

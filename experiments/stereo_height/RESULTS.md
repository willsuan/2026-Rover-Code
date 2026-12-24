# Stereo improved the terrain map. Arrivals stayed close to the geometric baseline.

[Design](PROTOCOL.md) · [Timing method](PERFORMANCE.md) · [Run locally](README.md) · [Lighting follow-up](light/README.md) · [Suspension replay](../single_survey/IMPACT.md)

**Keep the tuned geometric method as the driving reference.** The development-selected network improved ordinary terrain overlap by 5.69 percentage points over a network seeing only matched depth. It gained eight contact-free arrivals and lost ten relative to tuned geometry on the 256 combined roads. The difference was inconclusive. All cameras, mechanisms and roads here are simulated.

## From one rectified pair to a map

The selected network used left and right image agreement at five hypothesized heights, trained for 19 epochs with a 75% cutoff. Its scores are segmentation scores. Do not interpret them as probabilities of collision. Each row includes every one of the 1,536 test layouts. A missing ground plane withholds the contour and stays in the denominator.

| Method | IoU % | Recall % | Precision % | Edge recall % | Recall ≥2 m % | Positive height MAE, mm | Missed regions / 1,259 | False alarms / 563 empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original rule | 39.34 | 48.35 | 67.84 | 41.20 | 24.15 | 61.63 | 203 | 96 |
| Tuned rule | 46.48 | 68.14 | 59.38 | 60.70 | 47.47 | 47.34 | 171 | 85 |
| Frozen [disparity model](../single_survey/RESULTS.md) | 48.09 | 65.97 | 63.96 | 56.15 | 51.79 | 32.47 | 192 | 86 |
| Depth | 62.18 | 77.81 | 75.58 | 66.09 | 67.64 | 19.25 | 107 | 73 |
| Reduced depth | 61.93 | 76.60 | 76.38 | 64.95 | 64.81 | 20.34 | 114 | 72 |
| Image agreement | **67.87** | **81.23** | **80.49** | **70.64** | **74.29** | **17.39** | **85** | **68** |

Training on the output of the actual simulated-image matcher helped more than adding the five height tests. Full depth beat the frozen disparity model by **14.09 points** in IoU (paired 95% interval 13.09 to 15.13). Image agreement beat full depth by **5.69** (4.81 to 6.55) and its matched reduced-input control by **5.94** (5.03 to 6.82). The models had identical parameter counts. Only 54.35% of cells had measured support. A prediction beyond those cells cannot turn into a measured point.

| Exposure | Layouts | No ground plane | Depth IoU % | Agreement IoU % | Difference in points with 95% interval |
|---|---:|---:|---:|---:|---:|
| Ordinary | 1,536 | 5 | 62.18 | 67.87 | +5.69 [4.81, 6.55] |
| Oblique shapes | 768 | 0 | 55.25 | 60.02 | +4.77 [3.60, 5.93] |
| Degraded optics | 768 | 380 | 16.36 | 19.18 | +2.81 [1.77, 3.91] |
| Unshaded repeat | 768 | 1 | 64.67 | 61.26 | −3.40 [−4.78, −2.11] |
| Blank repeat | 192 | 192 | 0 | 0 | 0 |

Removing the face shading and material differences on the same 768 layouts moved the agreement advantage by **−8.32 points** (−9.91 to −6.82). The learned method missed 105 whole regions there against 58 for depth. Under degraded optics the agreement model missed 401 of 614 regions. The missing planes alone accounted for 51.54% of all positive cells. Avoid relying on this single view in poor imaging conditions.

## From the same parked images to a physical simulation

Entries are **contact-free arrivals / non-tire strikes / declined departures**. Each row uses the same requests, optical draw, measured startup pose, identified controller, camera motion observer and 50 mm nominal planning reserve for every method. Missing or rejected starts count against arrivals. A drive can also miss its terminal pose or still be moving. No computation or transport delay is simulated.

| Roads | Original | Tuned | Frozen | Depth | Reduced | Agreement |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary, 192 | 186/0/1 | 183/0/4 | 185/0/2 | 180/0/6 | 178/0/8 | 182/0/3 |
| Combined, 256 | 141/3/36 | 141/1/53 | 142/4/39 | 141/0/58 | 137/1/59 | 139/1/57 |
| Changed, 128 | 66/3/14 | 67/2/14 | 61/1/17 | 67/2/20 | 65/2/22 | 66/1/19 |

* On combined roads, agreement changed 128 departure paths relative to tuned geometry. The primary difference in arrivals was **−0.78 points** (−4.30 to +2.34). Both had one strike, on the same road. A zero observed difference cannot bound the true strike risk.
* Against depth it changed 74 paths, gained five arrivals and lost seven, **−0.78 points** (−3.52 to +1.95). Depth had stayed parked on the one road where agreement struck a box. Against reduced depth it gained four and lost two (+0.78 points, −1.17 to +2.73).
* Training on stereo-matched depth removed four combined-road contacts relative to the frozen model. Two resulted in a refusal and one in an arrival. The net arrival difference was −0.39 points (−3.91 to +3.12).
* Agreement versus tuned was −0.52 points (−3.12 to +1.56) for ordinary roads and −0.78 (−7.81 to +5.47) with changed mechanics. In the changed case one strike was added, and two were avoided, one by staying parked. No road had a strike under all six methods.

### Check the whole suspension

The [retrospective physical replay](../single_survey/IMPACT.md) recovered all 21 strikes. All had at least one marked cell over the struck rectangle. The lower end sphere alone would have missed seven strikes. The computed whole capsule gap matched the physical solver within 1 nm. When the link was instead frozen as parked, six paths overlapped the true box on the registered plan, 12 only on the driven path, and three required changed geometry. These are event counts across repeated roads.

On combined road 186, agreement reported 51 mm of planner clearance. The parked link on the planned curve had only **6.17 mm** at this particular box. At impact its lower end sphere still cleared by 4.10 mm, but the shaft touched 17.73 mm up the axis. On changed road 99 the nominal frozen clearance was 119.92 mm and the low cap did hit. Only 15 of 60 box cells were marked. The striking point was 354 mm from its nearest registered intended position.

## CPU cost and replay

Median / 95th percentile in milliseconds, two interleaved passes on a shared Apple M4 CPU. BLAS and OpenMP were limited to one thread. OpenCV was asked for one, while a separate query on the same build reported ten. See the [serial repeat](../study_io/CAMERA.md). Each includes 256 pairs after warmup. The faster implementation uses C++ projection, optional OpenCV execution of a fixed graph and the original calculation close to score cutoffs. Times cover decoded arrays through the mask and reason. The matcher is already included in each complete row.

| Method | Reference, pass 1 | Checked, pass 1 | Reference, pass 2 | Checked, pass 2 |
|---|---:|---:|---:|---:|
| Matching alone | 3.56 / 5.51 | — | 4.24 / 7.87 | — |
| Tuned | 11.47 / 14.61 | 4.44 / 6.54 | 13.70 / 18.65 | 5.51 / 9.30 |
| Depth | 16.67 / 21.00 | 5.91 / 8.53 | 20.35 / 26.90 | 7.05 / 12.37 |
| Agreement | 19.59 / 24.98 | 8.56 / 12.38 | 24.52 / 31.84 | 10.98 / 16.47 |

The paired median speedup for agreement was 2.28× in both passes. Across 4,032 ordinary and stress pairs, plus their repeated computation, all checked and raw masks, reasons and measured supports agreed with the saved reference. The maximum absolute agreement score difference was about 0.000005. The guard rechecked 17 agreement frames and 37 depth frames per pass. These host times do not establish performance on the rover.

The drive audit checked 108,631 motion decisions across 3,456 simulated trials, including forecast and plan checks. The input pairs and measurements, all three fits, selection, both score calculations, every drive, impact reconstruction and whole-link distance calculations repeated on the same build. The image score SHA-256 is `e463ffb4f158e29417e45173ee4b887d74138a3c2b8591c40cfa384a592f22a9`. Mask parity is `1edc49c796a95d6fb010bb48e5ec135a2e8c0264ae3a264677ff2f9c834b2857`. The driving score is `9ff74ff56eefdda2b347ef0f9aaeddc7a5d510e6443164f3b6c227dd8b40bdc6`.

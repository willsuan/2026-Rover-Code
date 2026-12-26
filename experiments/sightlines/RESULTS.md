# Seeing more black ink did not improve decoding

Moving the simulated camera in the direction that exposed the most print beat a simple depth rule on area in 30 of 46 paired cases. **It gained zero reads and lost one.** Keep the simpler rule as a control. The larger design opportunity is [where the references sit](../witness_layout/RESULTS.md). Under an 8 mm camera calibration shift, relocating two marks recovered 17 correct confirmations out of 144 matched requests. Under a coupled yaw fault it also admitted one more false confirmation. Neither design is validated for use on hardware.

[Protocol](PROTOCOL.md) · [Geometry and reproduction](README.md) · [Measurements](data/)

## What moving the camera can reveal

The reference study covered 144 matched starts, 96 under changed appearance and 72 non-target requests. Of those, 90, 74 and zero reached settled placements. Missing references occurred on 23 completed placements in each of the first two groups. Matched 49 had an obstacle contact. It stays in the original report and contributes no completed placement here.

The two groups below each contain **44 missing eye and mark pairs**. Each lens can move in its own horizontal disk, with no restriction from mount mechanics or image boundaries. Each row counts the observations for which more than the stated fraction of ideal black ink must remain behind the simulated tool or a fixed barrier at the best location. Counts for the numerical lower and upper estimates agreed at all reported thresholds.

| Group | Travel limit | Any | Over 10% | Over 50% | Over 90% | Mean hidden area at best view |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 0 mm | 44 | 36 | 19 | 12 | 48.04% |
| Matched | 50 mm | 43 | 35 | 19 | 8 | 45.65% |
| Matched | 200 mm | 41 | 34 | 18 | 8 | 43.78% |
| Changed appearance | 0 mm | 44 | 31 | 22 | 18 | 54.79% |
| Changed appearance | 50 mm | 43 | 31 | 22 | 17 | 52.94% |
| Changed appearance | 200 mm | 41 | 27 | 22 | 16 | 50.99% |

Means use the midpoint of the aggregate interval. The largest single-observation gap between the best observed overlap and its lower estimate was under 0.020 percentage points. The earlier [whole-cell argument](../witness_layout/OCCLUSION.md) certified at least some ink hidden at 50 mm for 35 matched and 29 changed observations. The area calculation raises those counts to 43 and 43. The change comes from finer geometric evidence. It does not make any physical placement worse.

Each reported displacement also underwent an independent segment and box intersection check, totaling 8,306,688 rays over the three radii. The largest absolute discrepancy from integrated area was 0.060 percentage points or less. All earlier whole-cell lower bounds held. Floating-point calculations and ray sampling leave numerical uncertainty. The measurements concern ideal printed area. Partial visibility can suffice for the reader.

## Same target, same noise, one extra exposure

Use the earlier single target per eligible release, which gives **23 observations per group**. Simulate that camera alone from the original location, the earlier depth proposal and the design solution with the smallest found overlap within 50 mm. All three use the same new noise draw. Success requires decoding the requested ID within 1.5 mm of its reference. Table entries are mean hidden area and number of successful single-mark reads.

| Group | Repeat | Depth rule | Geometry search | Area improved over depth | Reads gained / lost vs depth |
| --- | --- | --- | --- | ---: | ---: |
| Matched | 47.33%, 0/23 | 44.49%, 0/23 | 44.06%, 0/23 | 18 | 0 / 0 |
| Changed appearance | 54.17%, 2/23 | 52.27%, 3/23 | 51.74%, 2/23 | 12 | 0 / 1 |

* **Matched 122** has reference 49 fully behind the head from both eyes even at 200 mm. A view cannot reveal it within that range.
* **Changed 83** started with 1.551% of the print area hidden in eye 0. The depth rule reduced this to 0.047% and the area search to 0.035%. Both read the mark. Their center errors were 0.084 and 0.127 mm.
* **Changed 17** is the lost read. The depth rule left 0.103% of ink hidden and decoded with 0.069 mm error. The area search left 0.095% hidden and did not decode. This tiny area change is within the stopping tolerance. There is no evidence that it caused the loss. The displacement also changes sampling of the projected edges.
* **Changed 82** decoded in all three extra exposures.

These small paired counts characterize this simulation. The geometric objective sees evaluator-only information. Its read rate is neither a field prediction nor a limit on better decoders. No extra image entered a placement verdict.

## Query time

Three repetitions on all 88 missing detections, one CPU thread on an Apple M4. Timings include the Python calls with original inputs in memory. Disk searches start with a fresh set of probes at each radius. Each is timed separately after geometry setup. Other local work ran concurrently. The figures exclude sensor acquisition, control, full-scene rendering and file access.

| Operation | Median | 95th percentile |
| --- | ---: | ---: |
| Prepare one view and its solids | 0.374 ms | 1.013 ms |
| Integrate one fixed view after setup | 0.055 ms | 0.120 ms |
| Independent 32 × 32 samples per black cell | 9.016 ms | 18.896 ms |
| Search the 50 mm disk | 1.616 ms | 31.246 ms |
| Search the 200 mm disk | 0.976 ms | 24.306 ms |

The larger disk sometimes supplies a completely clear view in the initial probes. A boundary case can take longer because the search keeps subdividing until the area interval is narrow. The geometric computation presumes a known snapshot. It is unsuitable as a runtime estimate for sensing or building that snapshot.

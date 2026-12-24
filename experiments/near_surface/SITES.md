# Can we keep the pickup veto and recover deliveries?

[Previous measured-map comparison](RESULTS.md) · [Original checks](../grip_search/PROTOCOL.md)

## Question and design

The color and range detector stopped 12 of the remaining 15 pad hits when applied to pickup in addition to placement. It also removed 127 verified deliveries in 720 independent small-block simulations. These earlier outcomes are now development evidence. We want to know whether searching the other observed sites in the same frame pair can recover valid proposals while preserving the veto on each selected site.

The three remaining collisions are particularly instructive. On 84538261 and 84540309, neither learned detector nor the matched statistic flagged any cells. On 84540014 only the statistic flagged a cell and it lay outside the measured pad strip. Search alone cannot fix missing evidence. A secondary sensitivity test will move the virtual closure and release centers both up 1.75 mm. The nominal pad bottom lies 6 mm above the table in the aligned fixture (16 + 9 − 19 mm). The hypothesis is that the change may clear some of the 5–8.5 mm obstructions even when optical data miss them. This also reduces side overlap with the tool and changes the joint path. The offset is inside the existing 2 mm bench envelope. We do not change the table, obstacle, object, limits, force regulator, alignment, dynamics, contact tests or independent release criteria. This is a test of fixture geometry. No measured CU offset has been established.

## Comparisons frozen before independent testing

1. Keep the first eligible search result as a common prerequisite. Inherit its chosen exposure window. A missing or denied proposal, bad camera registration or missing detector result cannot be rescued. Retain color-based landing alone and the earlier combined veto as separate controls. Compare to matched range and per-frame statistic vetoes.
2. For each detector, leave every passing proposal unchanged. If the current grip is vetoed, consider only measured axial sites from the [frozen generator](../grip_search/choose.py). Require both observations, support in every sweep bin, prior evidence as applicable, height and learned contact checks in both cameras. Never request a different image or use the simulated pose. Reject each overlapping site using that same frozen occupancy mask. Add the same occupied cells to the measured landing background and repeat the placement check for the resulting grip. Retain the first fully eligible alternative in the original search order. An unsupported candidate can never be a fallback.
3. Evaluate the 1.75 mm vertical change separately on the color landing control and on the color search result. No change to the selected pixel, heading, exposure window, lateral displacement, placement turn or decision status is allowed in the height comparison. Use identical disturbances for each paired action. Inspect the exact physical simulation for first unintended contact, grip loss, placement error and independent release verification. Never count a refusal as a success.
4. Use different development and test seeds from every earlier comparison. Keep 720 small-block, 384 thin or low, 432 solid and 432 wrong-object trials balanced over six appearances. A 12-case-per-group pilot is for plumbing only. Do not move a negative object. Reproduce the entire study independently.
5. The primary comparison is verified delivery with the color search minus the color combined veto on all 720 small blocks. Report both new and prevented contacts and any losses on each cohort. The secondary height contrast is color search with raised centers minus the same search with nominal centers. Resample 4,000 paired whole scenes. The controls test whether the network is necessary. Report any remaining contact and deterioration under the height change even if the overall count improves. No aggregate improvement establishes an acceptable collision rate.

The evaluator alone has access to the known object and hidden obstacles. The image reader is a separate command using saved observations. It has no actuator endpoint or simulated labels.

## Reproduce

Use the [same setup and variable names](README.md#reproduce) with the full frozen readers. `--pilot` selects different scenes while preserving the deployed models. A second invocation with `--verify` repeats the complete calculation. The [motion trials](height_trial.py) call the original stationary physics with changed wrist targets. The [site selector](sites.py) never reads the reference mechanics.

```sh
sites="$r/site-actions"
python -m near_surface.site_archive "$out/head-net" "$out/surface-net" "$m" "$t" "$w" "$cut" "$sites" small0 small1 stress solid negative
python -m near_surface.site_results "$out/head-net" "$out/surface-net" "$m" "$t" "$w" "$cut" "$sites" "$r/site-results.json"
python -m near_surface.sites "$out/head-net" "$out/surface-net" "$m" "$t" "$w" "$cut" "$capture" "$r/observed-sites.json"
python -m pytest -q experiments/near_surface
```

The last review reads a previously saved burst. `attempts` counts inspected alternatives per detector. A zero can mean the original passed, no alternative was available or the original failed before the veto. Read the parent status and decisions with the counts. An observed site does not describe a safe arm motion. There are no height recommendations in a capture report.

## Results

On 720 new small-block scenes the color and range search verified **621 deliveries** versus **497** when the original two vetoes could only cancel the pickup. The paired gain was 17.22 percentage points (95% interval 14.58 to 20.00). It preserved all 497 verified outcomes. In these scenes neither version made unintended contact. Search also created four additional lost grips. Zero contacts in one sample is insufficient evidence for a physical arm.

| Small-block approach | Proposed | Reached physics | Verified | Unintended contact | Lost grip |
|---|---:|---:|---:|---:|---:|
| Color and range, landing only | 648 | 647 | 628 | 12 | 7 |
| Both vetoes | 503 | 502 | 497 | 0 | 5 |
| Both vetoes and another observed site | 635 | 630 | 621 | 0 | 9 |
| Landing only, raised 1.75 mm | 648 | 647 | 637 | 0 | 10 |
| Both and another site, raised 1.75 mm | 635 | 630 | 616 | 0 | 14 |
| Range only, both vetoes | 539 | 538 | 528 | 4 | 6 |
| Range only, both and another site | 641 | 637 | 624 | 4 | 9 |
| Temporal statistic, both vetoes | 355 | 354 | 342 | 9 | 3 |
| Temporal statistic, both and another site | 614 | 609 | 582 | 9 | 18 |

The color and range check vetoed 145 of 648 possible pickups. It inspected 457 other sites on those 145 scenes. Of 132 new proposals, four failed the bench envelope, four more lost the object and 124 met independent placement checks. The 95th percentile error across the 621 verified placements was 17.7 mm, with a maximum of 39.6 mm. Equal count of lost grips for range and color search conceals one change in each direction. Range alone verified three additional deliveries in total but caused four pad contacts. The temporal statistic caused eight pad contacts and one stem contact.

Raising the grip and release together lost another five of the 621 verified deliveries (−0.69 percentage points, interval −1.39 to −0.14). The apparently strong raised landing-only result is fragile. When the same vertical change was applied to three earlier color-veto failures, scenes 84538261 and 84540309 still had unintended contact. Only 84540014 cleared. Keep both vetoes and the nominal height for the next fixture test.

| Other scenes | Count | Verified with both vetoes | With another site | With another site raised | Search losses at nominal / raised height |
|---|---:|---:|---:|---:|---:|
| Thin or low | 384 | 254 | 280 | 274 | 9 / 15 |
| Solid | 432 | 304 | 307 | 305 | 5 / 7 |
| Wrong object | 432 | 0 | 0 | 0 | 0 / 0 |

All methods declined the 432 wrong-object scenes before motion. None made unintended contact on the thin or low and solid cohorts. Missing pixels still dominate the small-block failures. With search, 49 of 120 deliveries passed under holes versus 111 to 116 of 120 for each of the other appearances. The 17 additional verified deliveries on the holes subset leave 71 unresolved.

All five archives covering 1,968 scenes and the paired scorer replayed exactly on this host. The score digest is `65d1d1d7fe6bc2ffec8e71621ae164f31092cd5567b66bbbb5106e2f9c283123`. The models, cameras, blockage dimensions, limits, forces and tool are simulated. Before interpreting the difference as a hardware improvement, measure the mount and jaw geometry, exposure gaps, feedback and collision instrumentation with the arm and science teams.

# Can a better handle reference improve the release?

The stationary search in the [first comparison](PROTOCOL.md) sometimes chose two different points along a motionless handle. In those records, all 38 lost grips for the guarded search had an observed negative axial shift from the original anchor. A transfer can miss the destination if an off-center grip is mistakenly treated as an accurate handle reference. These observations motivate **a separate experiment on new scenes**.

## Measured geometry

Start with the [all-sites control](CONFIRMATION.md). It retains raw clearance, permits rearward retries and applies the paired color veto to nine-frame proposals. This test keeps that measured contact, landing heading and camera budget. It can decline a grip or adjust only the release offset. There is no altered force setting, additional camera or physically actuated arm.

1. Project directly supported rays onto a nominal 32 mm top plane. Keep a 20 mm wide strip running from 170 to 34 mm behind the original measured anchor. Use the exact selected five or nine frames, on both cameras. Require a finite temporal return and support in at least half the exposures on each ray.
2. Fit the boundary between background and handle separately for each camera. The soft occupancy rises from zero at 18 mm to one at 29 mm, falls from one at 40 mm to zero at 51 mm and remains zero outside. At each half-millimetre split between −148 and −58 mm, sum occupancy to its left and one minus occupancy to its right. Take the weighted mean split with weights proportional to the exponential of minus half this cost. Width here measures ambiguity in that soft minimum. It is not an uncertainty guarantee.
3. Require 40 observations in the strip, split dispersion at most 4 mm, at least eight rays in each neighboring 18 mm band and an occupancy step of at least 0.53. Both estimates must agree within 8 mm. Require measured support for the direct and learned comparisons independently. A failed eye cannot be replaced by a mirrored view.
4. Fit an offset from that boundary to the handle center using the median residual against a labeled synthetic training set. Compare the learned range estimate with per-ray averaging and a single constant offset relative to the anchor. For a separate calibration set, subtract half the two-view difference from absolute axial residuals and floor at zero. Use sorted value number `ceil(0.95 × (n + 1))`. Add half the new two-view difference to obtain an axial radius. Use zero view difference for the constant control. This pooled nominal interval is conditional on supported proposals in this fixture. Test its coverage out of sample. No orientation, force or contact guarantee follows.
5. Use the most rearward possible grasp in this interval to assess the lever. Decline a grasp more than 24 mm behind the estimated center at this bound. Without a supported endpoint, retain only a nonnegative shift relative to the original anchor and make no placement change. Count all refusals. The 24 mm level is an experimental choice informed by development grip losses.

## Placement comparison on the same grips

The nominal site check already accounts for the selected point relative to the observed anchor. A signed center correction is therefore **subtracted** along the shaft after the selected turn. Keep the previous orientation and try full, three quarters, half and one quarter of the correction in order. Only try adjustments when the measured displacement is at most 40 mm and its radius at most 12 mm. The original 20 mm offset bound and 39 mm wrist displacement bound both remain. If no correction passes, leave the original proposal unchanged.

For each shifted candidate, merge the original background and color obstacles with the observed background recomputed at each end of the axial interval. Apply the [prior footprint check](../grip_depth/placement.py) to this union at the original center assumption and at both estimated extremes. Use the same commanded hand location for each object hypothesis. The earlier enlarged boxes, wrist bounds and actual arm, contact and release witnesses still apply. These are finite checks at the receiving site. They assume the bench outside the imaged source region is empty. They cannot establish a collision-free continuous arm path.

| Policy | Grip selection | Release |
| --- | --- | --- |
| `baseline` | Original color search | Original |
| `corroborated` | Forward retries with paired color veto | Original |
| `all_sites` | Same veto with both retry directions | Original |
| `fixed_anchor` | All sites with a calibrated constant lever check | Original |
| `lever` | All sites with the two-view lever check | Original |
| `constant` | Same grip as lever | Median training correction with the same obstacle and confidence checks |
| `placed` | Same grip as lever | Measured two-view correction |

The direct-ray comparison measures endpoint estimation only. The constant release control receives the same measured uncertainty and obstacle tests as the per-scene correction. Only the requested axial adjustment differs. A change in release may still change grip retention or introduce contact. Count these changes explicitly.

## Independent evaluation

Fit 168 scenes beginning at 1282000000 and calibrate 240 beginning at 1282001000. Cycle through small, mixed, low or thin, solid, another small and another mixed scene. Train and calibrate only on supported proposals. The pilot uses separate data beginning at 1282020000 and 1282021000. Hold out a further 888 scenes beginning at 1282100000 and advance the seed by 1000 per group in table order. The 12-case per group pilot begins at 1282120000. None of the pilot trials contribute to the reported results.

| Group | Trials |
| --- | ---: |
| Small blocks with high depth loss | 216 |
| Thin and low with high loss | 120 |
| Six solid layouts with high loss | 120 |
| Six appearances in the mixed evaluation | 216 |
| Non-target controls, never moved | 216 |

The **primary contrast** is `placed` minus `lever` for a verified release with handle center no more than 10 mm from the nominal destination in the support plane, over **all 672 positive scenes**. This is a trial-specific precision objective. It is not a competition rule. The 5 mm contrast and comparisons with the constant and earlier controls are secondary. All holds, contacts, unverified releases, grip losses and mechanical refusals score zero. Also report the original verification endpoint and paired adverse events, including any changes from more cautious grip selection. For matched verified transfers using the identical contact pixel and site, report the difference in terminal error separately. Compute percentile intervals by resampling 4,000 whole paired scenes. There is no inference about unknown objects or real motors.

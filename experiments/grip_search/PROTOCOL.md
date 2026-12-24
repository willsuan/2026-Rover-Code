# Search after an added height veto

[Before this change](../low_obstacles/PROTOCOL.md) · [Original inspection](../grasp_revisit/PROTOCOL.md)

In an earlier set of 576 low or thin block trials the additional height veto removed the 46 obstacle contacts, while dropping completed transfers from 412 to 321. A previously accepted coarser proposal recovered 22 verified transfers but lost five additional grips. Those data and the pilot strike 49560006 informed this design. No scene from either set contributes to this comparison.

## Eligibility and alternatives

Begin with the original adaptive inspection. It must independently propose a placement. Keep it unchanged if it passes the calibrated height test. If it lacks registration or measured support, stop. Only a positive height veto can trigger more search. Retain the same five or nine frames, time window, registered identity, observed workplane, surface thresholds and landing constraints. When the nine-frame revisit was used, require the earlier pose check and repeat the initial elevated-cluster veto on **each** alternative.

Use the original measured cross-section search for each of the offsets, starting with the older preference and appending any additional even millimetre offsets with magnitudes from 10 through 32. Include the center. There are 25 nominal sections per camera. The 34 mm measured travel and 4 mm transverse limits remain unchanged. Deduplicate the same recovered reading within a view. Test each section against the existing point-cloud sweep, the calibrated height check, the depth return at the corresponding pixel, both surface model evaluations and the receiving-area search with rotation. Sensor inputs beyond the existing window, the material draw, physical obstruction list and future transfer measurements are unavailable to the search.

Compare five decisions on the same capture.

| Name | Behavior |
| --- | --- |
| `adaptive` | Parent decision without extra height test |
| `height` | Add the calibrated spatial height veto |
| `alternate` | Also consider the previous coarser search in the same window if it passed all gates |
| `first` | Keep any passing coarser option, otherwise take the first passing section using the original order and worst-view tie break |
| `balance` | After a veto rank all passing alternatives by measured proximity to the previous nominal 24 mm headward target. Break ties by stronger surface evidence, smaller height statistic, then lower view index |

Every method uses the same simulated mechanics, 9.2 N virtual regulator setting and independent delivery witness. A shared action and landing reuse the identical simulation. No original failure can be retroactively promoted using information from the mechanical evaluator.

## Preselected comparison

Use independent synthetic sample groups, each balanced over six acquisition styles.

* Primary set of 768 scenes. Use two groups of 384 with 32 draws per combination of thin or low layout and appearance.
* Original solid layouts. Use 432 scenes, 12 per combination.
* Small obstacles. Use 288 additional narrow, low blocks of height 5–8.5 mm and horizontal extent 5–14 mm. This is a separate stress condition where the apparent support can cover few pixels.
* Other tools. Use six draws for each style and each of the twelve negative labels, 432 in total. Record selection and proposal separately. Never simulate a transfer of a negative object.

Primary endpoint is the change in verified transfer fraction from `alternate` to `first` across all 768 attempts. Include refusals. Estimate a paired 95% interval with 4,000 resamples of whole scenes. Compare `balance` to `first` separately and show individual contact and slip counts for every arm. More verified transfers do not justify newly observed contacts. Inspect small-block failures separately even if the main contrast improves. These are virtual arms on simplified geometry.

# Can stereo preserve a 5 mm obstacle?

The [earlier range reconstruction](../active_grasp/RESULTS.md) gave a small average height error, yet flattened many of the narrow blocks that could touch a closing finger. This experiment asks two separate questions.

1. At the same calibration budget for false alarms near a block, can a predictor recover more of the block top than a fixed joint color and range filter?
2. If an existing reader proposes a grip, can the predictions withdraw hazardous choices without rejecting too many otherwise successful transfers?

Freeze the method and data partitions before evaluating either question. The first is a per-ray task on held synthetic imagery. The second is a separate evaluation on [paired changes to simulated grasp observations](../active_grasp/FAULTS.md). A successful recognition test alone says nothing about collision prevention.

## Shared observations

Use the [existing generator](../grip_depth/scene.py) with the high-dropout camera setting, two fixed views, calibrated intrinsics and extrinsics, a level surveyed support plane and one target tool. The training scenes have a single [small obstacle](../grip_search/archive.py) beside the handle. Its width and length are each 5–14 mm, its height 5–8.5 mm. All primary test scenes use nine exposures in each eye. Joint noise and missingness are those of the existing simulated readout.

Restrict every estimate in every method to the same pixels. A source pixel needs a finite [temporal depth](../grasp_revisit/recording.py) and enough directly measured samples for the original [measured-ray filter](../active_grasp/rays.py). Intersect each such ray with three hypothesized heights above the table, 0 mm, 7 mm and 32 mm. Look up the corresponding nearest pixel in the other camera for each height. A missing or out-of-bounds projection contributes zeros including a validity bit. Projection never makes an unsupported source pixel available.

At each of the four locations keep ten range channels including validity, point and two neighborhood estimates, dispersion, counts and coverage. Ten more channels encode joint estimates, guide weights and local contrast. The color statistics use observed rays close to table height. The model sees neither simulated geometry nor object masks. It has no scene identifier, appearance label, pose goal, proposed grip, intended action or contact outcome. Interference is the same [fixed per-camera pattern](../near_surface/archive.py) as in the earlier audit. The range-only controls must remain identical.

## Supervision and comparisons

The [clean renderer check](../active_grasp/surfaces.py) rerenders the first noisy exposure, verifies it still matches and captures the original pre-noise depth at that pixel. A second render hides only the block. A **visible top** is a changed ray at the actual top height. **Nearby table** is an unchanged table ray within a four-pixel halo of the visible silhouette. The renderer supplies these masks for fitting, calibration and evaluation only. All held-out estimates precede reading the clean reference.

Use a two-hidden-layer network with 36 and 20 rectified units. The first output corrects the measured height by at most 12 mm, relative to a point estimate clipped to ±80 mm. The second predicts a logit for a surface at least 4 mm above the table. Minimize smooth L1 height loss in millimetres with transition at 2 mm plus twice the binary cross-entropy. Each model uses 24 epochs, batches of up to 2,048, AdamW with decay 0.001, gradient norm limit 2 and a cosine schedule from 0.004 to 0.0003. Use initialization seed 194629 and a shared shuffle order. Development loss is a diagnostic. Use the last epoch in every comparison.

Draw 176 rays per camera with replacement. Focused sampling draws 72 uniform, 24 from surfaces above 18 mm, 16 from block tops, 32 from nearby table and 32 from table near surfaces above 18 mm. When a category is empty, draw those rows uniformly. Use five and nine exposures alternately during fitting and development. Half of each budget receives interference in both cameras. All learned comparisons use the same number of rows.

| Name | Samples | Measurements |
| --- | --- | --- |
| `point`, `temporal` | None | Raw inverse depth average or existing temporal depth |
| `color`, `joint` | None | Existing fixed kernels |
| `learned` | Existing cross-exposure fit | Earlier single-view learned convex kernels |
| `uniform` | Uniform | All four locations |
| `single` | Focused | Originating view only |
| `range` | Focused | Range channels only at all locations |
| `clean` | Focused without interference | All four locations |
| `paired` | Focused with interference | All four locations |

The `uniform`, `clean` and `paired` networks have the same shapes. The others have smaller input layers. The earlier kernel model uses a different target and training set. The controls isolate the effects of supervision, rare-pixel sampling, projection and augmentation to different degrees. The interference family is familiar to the augmented models, while its specific realizations are new.

## Disjoint partitions

| Use | First seed | Scenes | Layout |
| --- | ---: | ---: | --- |
| Fit | 1285200000 | 288 | Small |
| Development | 1285201000 | 48 | Small |
| Pixel calibration | 1285202000 | 96 | Small |
| Primary | 1285203000 | 192 | Small |
| Size shift | 1285204000 | 144 | Alternating low and thin |
| Veto calibration | 1285300000 | 288 | No obstacle near the tool |
| Veto evaluation | 1284100000 | 360 | [Coupled camera faults](../active_grasp/FAULTS.md) |

The size shift uses the [existing broader low blocks and taller thin blocks](../grasp_revisit/trial.py). Report them together and separately. Separate six-case pixel pilots begin at 1285220000, a 24-case veto calibration pilot begins at 1285320000, and veto pilots use the existing sensor pilot indices. Pilot scenes and weights supply no reported evidence.

## Scoring

**Primary contrast.** For every method, rank all supported nearby-table rays from the separate nominal calibration group. Use the predicted logit for the new models and estimated height for each earlier method. Choose the one-indexed order statistic `ceil(0.99 × (n + 1))`. Count strict exceedances as alerts. Compare `paired` and `joint` on visible supported block tops in the nominal small group. Report nearby-table false alarms alongside top sensitivity under both appearances. This is a matched empirical operating point. Spatial dependence, pooling by ray during calibration and a change of appearance can all move the realized alarm rate.

Also report mean squared height error, bias and the fraction above the same physical 4 mm threshold. First average pixels from both eyes within a scene, then average scenes equally. Show available and shared pixel counts and the number of contributing scenes per region. Use 4,000 paired bootstrap resamples over scenes for each contrast. Do not treat pixels as independent trials. Report timing on one host thread for extraction from a prepared pair and full-field prediction excluding simulation, capture, archival I/O and training.

**Transfer check.** Fix the original `placed` proposal and use exactly the captured observations for each separate fault condition. The additional veto may only withdraw a nine-exposure proposal. All previous holds and every five-exposure choice stay unchanged. Evaluate an array of points every 2 mm along ±24 mm of the handle and 23–47 mm to either side, at a height of 7 mm. Require both projected rays to be supported. Exclude raw heights with magnitude at least 20 mm and rays crossing inside 19 mm of the centerline at the handle top plane. Hold if either strip has less than 40% shared support. Otherwise use the largest of the two-view minimum scores across the samples.

For each model, calibrate a separate threshold on eligible, supported nine-exposure proposals in 288 unobstructed scenes. Use the order statistic `ceil(0.95 × (n + 1))` and withhold only above the threshold. Require at least 72 eligible supported examples. This counts the maximum per proposal once and includes no mechanical outcomes in calibration. Unsupported proposals remain additional holds outside that nominal budget.

Retain the recorded mechanical result exactly for every unchanged action. Count each withdrawn proposal as a hold against the full denominator. Compare the counts of successful transfers, 5 and 10 mm placements, contacts, grip losses and mistaken non-target proposals with the original reader. Preserve the nominal, interference, late-depth change and combined results separately. Compare the original point average, fixed joint filter, earlier learned kernel and all five new predictors under the same withdrawal rule. These are retrospective, conditional comparisons. They do not evaluate a new release, continuous path safety or the effects of moving the cameras.

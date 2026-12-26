# When two sensors are wrong at once

[Original direction study](../sky/PROTOCOL.md) · [Frozen angle estimator](../sky/SELECTION.md) · [Exposure study](../exposure_transfer/README.md) · [Camera correction](../path_fit/PROTOCOL.md)

The [University of Toronto Devon Island traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) records a pushcart with stereo images, a dedicated sun sensor and an inclinometer. Credit P. T. Furgale, P. Carle, J. Enright and T. D. Barfoot, *The Devon Island Rover Navigation Dataset*, 2012. The normal observations here are real, the interventions are artificial and their frequency is unknown. No CU direction sensor or validated mounting calibration is assumed.

Can a separate heading cue retain its improvement when vision is affected by unequal exposure and the cue itself is stale, missing or miscalibrated? A precise chord can point in the wrong direction. A perfectly valid angle observation can be systematically wrong. These questions require separate diagnostics.

## Fixed comparisons

Use only sections 12 and 20. Both informed earlier studies, including the choice of the [steady observer](../sky/estimator.py). This is a paired retrospective stress test. It cannot estimate generalization to a new site or rig. Keep the original angle calibration, solar model, timestamps, measured initial camera orientation, visual estimator, rejection logic and model selection. Never fit to either section or correct a position with GPS. Never estimate across a missing visual interval. Verify every camera output, then seal every crossed forecast before opening either position reference.

1. Replay the previous adaptive stereo reader's complete recorded, paired glare, unequal exposure and veil streams. Carry forward its unmodified motion (**Factory**), the rig-specific distance multiplier (**Scalar**) and the angular candidate chosen by development only (**Learned**, the Joint model). Learned already failed its camera-only gate. Also retain the frozen **Response** model as a secondary scale-only diagnostic because it reduced median distance error but sometimes worsened tail errors in the previous [camera comparison](../path_fit/RESULTS.md). No new fitting or changes to the frozen readers.
2. Evaluate **Vision**, the older **Anchored** tilt and sun correction, and the frozen **Steady** filter. Translation in every angle update must be bit-identical to the incoming camera displacement. Do not use later measurements to revise a previous pose. The measured launch orientation, partly derived from the direction sensors by the original survey team, is the same in all cases. Direction faults do not perturb that starting prior.
3. Reproduce the original clean recorded camera and all three archived direction outputs before reporting. Preserve earlier blind arithmetic. With both vector sources withheld, require exact equality to the [independent rotation round trip](../sky/study.py) for every observer, including unused controls. Report the maximum numerical difference from direct vision.

## Perturb only what arrives at the direction estimator

Keep the [six original angle cases](../sky/methods.py). These are recorded readings, the middle third without sun, a 30° jump on every seventh sun direction, a persistent 3° solar bias after one third, no sun anywhere and no angle readings at all.

Add the following cases. Their values are explicit test settings. The logs provide no basis for assigning these fault probabilities.

* **Transport.** Add 80 ms plus a 35 ms sinusoid of period seven seconds to each message's delivery. Add 300 ms more between seconds 11 and 12 of every 23 s cycle. Preserve per-sensor arrival order and original acquisition times. Deliver at the first available camera update. A reading delayed into the past stays stale. Count late messages remaining after the final update.
* **Mount.** Apply a fixed 1.2° error about the nominal upward sensor axis and a 0.6° error about the camera optical axis to both vectors, as one rotation vector. This models a common mounting change after the launch reference. It preserves both vector lengths and their mutual angles.
* **Combined.** Apply Transport, omit sun observations between seconds 6 and 10 of each 19 s cycle and rotate the reported tilt around the camera x axis by a 0.45° sinusoid at 2.3 Hz. This tests simultaneous packet latency, a recurrent outage and vibration. No condition indicator or delivery prediction reaches an estimator.

All cycles start at the first exposure. Every camera and image condition on a section gets the exact same intervention on the same measured directions. Missing data, discarded stale readings and invalid measurements remain distinct.

## Readout

Use every exposure on the common uninterrupted launch prefix. Report horizontal RMS including launch, peak and terminal horizontal error, terminal spatial error, vertical error, 10 m absolute bearing p95, median and p95 absolute 10 m chord errors, 25 m tail and all 100 mm success counts. Include sensor arrival, omission, expiry, rejection and update counts. Compare within each camera condition. Preserve every adverse cell.

* Apply the [original direction decision](../sky/study.py) independently to each recorded-direction cell. Steady must have lower horizontal RMS and endpoint error than Vision and Anchored with full coverage.
* For each single disturbance and the combined case report separately whether Steady lowers both horizontal errors relative to that condition's Vision. Count wins by fault. A failure under sustained bias or missing directions must remain visible even if typical performance is good.
* With recorded directions, compare Scalar plus Steady and Learned plus Steady to Factory plus Steady. Require strictly lower horizontal RMS and endpoint, no more than 10% increase in p95 bearing error and no more than 2 mm and 10 mm increases in the respective 10 and 25 m p95 chord errors. Also compare Learned against Scalar and apply the same checks to Response against both Factory and Scalar. Do not select the best camera on these routes.

The 10 m windows overlap, the four image streams share the same routes and all nine direction variants reuse the same angle logs. A count of passing cells is descriptive. No result authorizes navigation or infers the availability of an independent direction source on the CU rover.

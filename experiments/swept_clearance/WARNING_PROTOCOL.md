# Does observed motion give advance notice of a suspension strike?

This is a passive, post-drive monitor study. It does not change a command, a physical trajectory, an arrival label or either route comparison. It cannot show that a warning leaves enough distance to stop. The future force trace is used only to score the warning.

## Scope fixed before the independent test

Block B is development. The pilot inspected B/97 and B/129 and explored 0.4, 0.6, 0.8 and 1.0 second horizons, short velocity averages, gap thresholds and confirmation rules. Report those clips as illustrations. Hold out D and the four separate stress blocks, all undrawn at registration. Include A and C as supplemental evidence on the same combined distribution. Their generation had started before this protocol and their outcomes had not been examined for this study. Report all three combined blocks separately and provide a descriptive A+C+D total. The roads overlap the [route experiment](PROTOCOL.md) and the [gate comparison](GATE_PROTOCOL.md).

Evaluate selected and candidate separately on each block. Never pool the two drives on a single road as independent trials. Count all requests and declines. A monitor is observed only on departures. Do not remove a struck drive, failed arrival or unobserved obstacle from its denominator.

## Information available at one decision

Use the initial measured pose to express the commanded path in the parked frame. Share the same calibrated obstacle estimates from the initial stereo pair across both drives. At each 200 ms decision receive the estimated pose used by the controller, the same estimate before the camera-return shift and the body velocity and yaw rate from the last completed 100 ms observation. Use zero velocity at departure. The returned-image adjustment only enters after release. The [original audit](score.py) reconstructs these streams from the available prefixes.

No physical poses, true obstacles, solver forces, future controller choices or post-departure success flags enter a detector. The commanded reference was fixed before moving. A separate comparison with the actual solver positions measures the drift retrospectively.

## Fixed warning rules

* **Twist**, the proposed monitor, propagates the corrected pose along a constant body twist for 600 ms. Sample every 20 ms including both ends. Warn if any nominal suspension capsule intersects an inferred block.
* **Uncorrected** does the same with the pose before any camera-return offset.
* **Current** checks only the present corrected pose.
* **Plan** checks the next 600 ms of the original timed reference.
* **Lateral** flags at least 50 mm of absolute estimated lateral displacement at the same forward station on the original path.
* **Confirmed** requires the proposed warning at two consecutive decisions. Date the alert at the second decision.

These are sampled forecasts. No tire contact enters the detector. Use only the first signal from each rule on a drive. A missing or unsupported block model cannot assert a geometric warning.

## Evaluation

The first non-tire force above 1 N on the 2 ms solver records defines the incident. A timely warning precedes this event by 200 through 600 ms inclusive. This is a lead of at least one controller period within the advertised horizon. Report earlier signals separately, late signals with less than 200 ms positive lead and all misses including signals at or after the event. An alarm anywhere on a strike-free departure is a nuisance, even if that drive missed the goal. Record how many of those nuisance alarms occurred on successful arrivals.

Report counts and denominators for every control, all new incidents, including misses, and the lead on each. These rare events support a descriptive comparison only. A warning model that makes frequent false alarms could interfere with successful drives. No safety, braking or on-board timing claim follows from this test.

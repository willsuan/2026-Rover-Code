# Can a pose correction improve the whole drive?

## Freeze before looking at outcomes

A post hoc review of the [earlier disparity trial](../../single_survey/RESULTS.md) found 50 combined drives under the ray model that departed, missed the goal and had no recorded strike. Of these, 48 missed the 80 mm position tolerance. The median magnitude of position drift from the measured start was about 91 mm, and the median drift accumulated between the two exposures bounding the gap was about 90 mm. These are related quantities with overlapping samples. Subtracting a final error cannot predict success after a different control decision. The trial below uses fresh simulations and the [raw stereo setup](../../stereo_height/RESULTS.md).

Use two blocks of 256 independent combined roads, seeds 771941 and 771961. Pool these disjoint draws for the primary analysis, preserving both blocks as separate rows. Under the first seed, also test 192 ordinary drives without image loss, 128 with changed mechanics and terrain, and two sets of 128 with stripes and weak optics. Secondary rows repeat underlying draws. Never add them to the primary sample. Use separate seeds 771989 and 772001 and four drives per row for pipeline checks only.

Hold the start survey fixed to the tuned geometric rule from the first synchronized stereo pair. Use the same scored approach, observed initial pose, 50 mm nominal reserve, candidate set and identified-response controller for each arm. All must make the same preflight decision, including declines. The optical motion observer and the 50 Hz gyro supply position and motion without external fixes or wheel measurements. The simulator's wheel servos still use internal state. Keep the simulator's contact and tilt hold as in the earlier study. This is a disconnected control experiment with no real actuator interface.

## Intervention

Use the unchanged [adjacent-frame observer](../online.py). On the first new pair after eight missing exposures, compute a **position offset** from the two bounding exposures, the same gyro and the integrated blind estimate. Rotate that offset using the heading estimate at the earlier exposure. Hold it in the startup frame from its release onward. Do not insert it in the velocity series or change the fitted response window. Do not move a past decision. Compare five variants.

| Variant | Information returned to the controller |
|---|---|
| Prior | Unmodified position of the existing camera observer |
| Spectral | Two-eye frequency-domain estimate on the nominal ground projection |
| Guarded | Same estimate, subject to the fixed confidence rule |
| Selected | Locked development winner of the [displacement study](PROTOCOL.md) |
| Late | Same as selected with release deferred by an additional 200 ms |

The first three are fixed controls. Preserve any duplicates if selection matches one of them. The late arm tests the cost of a delayed **correction only**. Other observations, computation and transport retain zero modeled latency. Keep requesting at the same times during the gap. Frame loss is explicit. A missing initial image, unobserved starting attitude or interrupted gyro cannot be repaired by this correction.

## Comparison and replay

Primary is selected minus prior in contact-free arrivals across the 512 combined roads. Count all declines, misses, unsettled endings, holds and non-tire contacts, including transient 2 ms strikes. Report paired 95% intervals from 4,000 resamples, gains, losses and strike changes. Also report terminal position error and the measured change in estimation error at the returning frame. A lower bound above zero for arrivals and no increase in the number of primary strikes are required to recommend a new simulation reference. Inspect any new strike even if net counts improve. No comparison authorizes hardware movement.

Retain the bounding images and inertial interval. Rebuild corrections, departure contours, each controller request, physical terminal metrics and contact labels. Require matching pre-correction requests and trajectories under all arms. The selected and late estimates must match at production. Require identical drive observations on no-loss cases. Independently compare the prior with the unmodified controller. Repeat complete physics generation and scoring with sealed records.

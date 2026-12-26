# How the route rule was chosen

The earlier [camera-return experiment](../visual_motion/reacquire/ARRIVALS.md) supplied the development data. All 12 non-tire strikes under its selected correction were on roads with two blocks. Only 22 of 187 such roads ended in a contact-free arrival, and 111 of the requests were declined. The other 325 roads contained 264 successes and no strikes. High clearance alone can make the score worse by discarding useful routes.

Two observed rear-right strikes illustrated different parts of the problem. Replaying A17 reproduced the first hit at 5.902 s, 156 N, and a parked full-link overlap of 6.40 mm on the intended path. Replaying B165 reproduced 5.720 s, 317 N, and 11.11 mm of overlap on the plan. The actual end sphere on B165 was still clear by 0.061 mm at a measured shaft overlap of 0.064 mm. That difference motivated the tip-only control in the [fixed comparison](PROTOCOL.md).

## Two compact residual models

The existing agreement network supplies a soft score and height for each 50 mm cell. Its 0.75 binary contour missed some distant regions. A 0.35 working contour gave the shape estimator more edge evidence. Fit robust ridge regression to correct four rectangle edges and the 90th percentile height of each region. A one-to-one nearest-center match within 350 mm provides training labels from known synthetic boxes. Clip the predicted corrections and preserve positive dimensions.

For tracking, parameterize the paths by forward progress. Fit a second ridge regression with the requested offset and bow, the three path offsets, the measured starting pose and a constant. Predict lateral and yaw corrections at each of 97 stations. Exclude declined and struck drives, errors over 200 mm at the goal and severe tracking deviations over 380 mm or 0.38 rad. This targets ordinary tracking deformation. It underrepresents stalls and extreme failures.

Fit first on the earlier A block and inspect errors on the earlier B block. Both blocks were already visible during development. These are descriptive diagnostics before clipping and extra margins.

| Mean absolute error on B | Raw | Fitted |
| --- | ---: | ---: |
| Near x edge, mm | 30.0 | 16.8 |
| Lower y edge, mm | 29.1 | 16.0 |
| Far x edge, mm | 60.1 | 25.3 |
| Upper y edge, mm | 25.0 | 16.6 |
| Top height, mm | 6.9 | 4.0 |
| Lateral tracking, mm | 16.3 | 10.7 |
| Heading tracking, mrad | 28.0 | 20.5 |

The edge fit used 291 matched components and checked 310. The motion fit used 182 tracks and checked 165. Refit on the union to get 1,896 coefficients. Geometry failed differently across ranges, especially at the rear edge of a far block.

## Additional checks on thin margins

For fitted blocks starting less than 1.65 m away, measure support in a 225 mm band from 200 mm before the near edge through 25 mm beyond it. Among 57 poorly supported close detections in development, the 95th percentile of the forward error of this edge was about 95 mm. With at least half the cells supported it was 27 mm on 357 detections. This diagnostic used the same data as the fit. The 100 mm extension is a heuristic for a poorly observed face. The change never creates additional measured support.

Also raise the cost of margins under 35 mm. The finite search can still consider narrow paths when alternatives demand excessive wheel speed. The final sampled reserve, interpolation and coverage checks are mandatory. This is a development choice that couples motion estimation, obstacle fitting and search. Separate controls can test specific parts of that choice on the fixed future panel.

## Final selection

On the same 512 development requests, calibrated search before the extra thin-margin checks returned 318 contact-free arrivals, six drives with strikes and 158 declines. With the checks, six unsuccessful requests became successes and seven successes were lost, giving 317 arrivals, two drives with strikes and 163 declines. The earlier selected camera-return policy had 286 arrivals and 12 strikes. Retain the extra checks because they reduced observed strikes at a cost of one net arrival. All these counts include declines in the denominator. These exploratory comparisons reused development data and equivalent physical traces where the selected routes matched. Only the predeclared fresh roads can assess generalization.

## Replay examples

The fixed policy declined A17 and B165 because its estimated terminal tire separation was negative on both. Using the completed replay, the [parked-geometry check](README.md#check-the-requested-endpoint-after-replay) placed the rear-right suspension at the exact requested endpoint. It found a sphere inside the arm overlapping the actual block with 6.38 mm of slack on A17 and 11.09 mm on B165. Only the tire on B165 produced an overlap witness over the entire pose tolerance. These checks hold articulation fixed.

A225 went the other way. The earlier method declined. The candidate considered 684 curves and reached the requested pose with 4.92 mm final position error and no non-tire strike. Its predicted minimum sampled gap was 23.80 mm with a 9.01 mm interpolation allowance. This is an illustrative development replay.

On A225 the measured minimum suspension gap at the 2 ms solves was 21.72 mm. The middle-right arm reached this gap at 3.216 s. All six wheels passed the low block with positive lateral separation in the fixed road axes. The narrowest observed side gap in that test was 74.96 mm on the middle-right tire at 3.442 s. The rotating body-axis projection alone was inconclusive on the rear-left tire near exit. Both projections are reported because the bounding intervals change during a turn.

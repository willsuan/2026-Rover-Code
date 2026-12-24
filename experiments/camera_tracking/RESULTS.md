# Does a better response model improve steering?

[Comparison design](PROTOCOL.md) · [Run and audit](README.md) · [Numerical acceleration](../../tools/response_native/RESULTS.md)

**Keep the fitted response as the no-encoder steering reference.** Learning the residual gained 22 contact-free arrivals and lost 14 on the 256 combined courses. The net change of +3.13 percentage points was inconclusive (95% interval −1.56 to +7.81). The learned method added four strikes and removed three. Improving settling alone did not satisfy the decision rule. This is a controller comparison in simulation.

## 6,720 closed-loop drives

Entries are **verified arrivals / non-tire strikes / unsettled finishes**. The three counts need not sum to the number of courses. The combined set had nine common declines before movement. Keep them in every denominator. The four 128-drive comparisons reuse the first 128 combined indices with specific changes. Do not add them to the primary sample.

| Course | Command history | External fix | Camera feedback | Fixed response | Fitted response | Learned response | Learned without images |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary, 192 | 113/0/1 | 183/0/0 | 182/0/2 | 182/0/2 | **186/0/0** | 182/0/0 | 114/0/0 |
| Combined, 256 | 9/23/93 | 45/27/64 | 25/28/68 | 66/29/51 | 135/22/42 | **143/23/19** | 33/19/36 |
| Mechanics changed, 128 | 3/13/42 | 17/15/44 | 10/13/44 | 29/13/35 | 53/14/18 | 63/14/12 | 20/13/30 |
| Stripes, 128 | 2/8/47 | 20/10/39 | 3/9/33 | 12/11/17 | 15/8/18 | 19/9/12 | 16/7/20 |
| Weak contrast, 128 | 2/8/47 | 20/10/39 | 13/11/30 | 28/12/23 | 43/6/26 | 53/8/10 | 16/7/20 |
| Images restored, 128 | 2/8/47 | 20/10/39 | 17/11/39 | 56/12/33 | 87/9/16 | 92/10/11 | 16/7/20 |

All methods share the same one-image departure plan for a course. After departure, only the external fix control uses an updated position source. The others accumulate simulated inertial and command data with or without images. Mechanical results use a separate force trace at 2 ms. The controls make decisions every 200 ms. A simulated low-level servo still uses internal wheel state.

## Paired differences on combined courses

* Camera feedback improved on command-only feedback by 6.25 points (2.73 to 9.77) but added five strikes. Fixed prediction improved on camera feedback by 16.02 points (11.33 to 21.09).
* Fitting the response to recent measurements improved on fixed prediction by 26.95 points (21.48 to 32.42), with eight strikes removed and one added. Median position error among the 247 departures fell from 126.7 to 64.4 mm. Its 95th percentile was still 1.065 m.
* The learned predictor reduced the fraction of unsettled finishes by 8.98 points (5.08 to 12.89) and cumulative side-request variation by 0.290 m/s on average. Its terminal median was 62.8 mm and p95 was 1.094 m. The strike difference was +0.39 points (−1.56 to +2.34). Relative to the fitted response, it added contacts on indices 8, 21, 77 and 115 and removed them on 152, 182 and 214.

A retrospective intersection found strikes on **18 courses under all seven controllers**. These were indices 7, 25, 50, 61, 116, 125, 133, 139, 148, 155, 156, 174, 188, 193, 237, 239, 249 and 251. Their departure survey and requested geometry were common. This motivates a separate experiment with independent scenes. Agreement cannot distinguish a bad route, survey error or an infeasible request.

## Timing

Wall time per complete decision in ms, median / p95. Both passes use the same 1,179 problems from the camera-feedback drives, 48 proposals per problem, a shared Apple M4 CPU and one numerical thread. All numerical decision records repeated. Neither camera processing, scheduling nor physical command delivery is included. The simulation assumes zero compute and delivery delay.

| Forecast | First pass | Repeat |
|---|---:|---:|
| Fixed | 1.67 / 19.22 | 1.65 / 16.05 |
| Fitted | 1.94 / 17.13 | 1.91 / 15.78 |
| Learned linear filters | 3.48 / 23.12 | 3.65 / 23.11 |
| Dynamic filters | 16.59 / 40.06 | 16.01 / 36.53 |
| Recurrent residual | 16.77 / 41.09 | 15.83 / 36.90 |

In a [separate matched comparison](../../tools/response_native/RESULTS.md), the fastest local C++ implementation had a median of 4.83 and 4.93 ms for the recurrent method. That changes computational cost. It does not resolve the strikes.

The scorer and independent command audit reproduced their output for all seven controllers. The score SHA-256 is `ae54d7820f350345757aeeb7223a6f616ab74dc1d1a4cb520b75fd25cb8e7c3e`. The numerical benchmark SHA-256 is `6e49d99f89d143f2ee218a2302c09fb876fd6b48d7ad94528f085093a4105b75`.

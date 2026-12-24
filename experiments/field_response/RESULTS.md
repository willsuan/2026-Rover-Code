# Which model transferred to another surface?

**Start with fitted dynamics and keep the recurrent models as challengers.** The fitted model cut the average normalized error by 11.33 percentage points relative to ideal kinematics. Adding a recurrent residual increased error by 0.62 points on unfamiliar surfaces. With 24 earlier supervised maneuvers the difference narrowed to 0.12 points. Dropping initial telemetry cost 4.98 points for the unadapted recurrent model. Better acquisition and timing are the practical priority.

[Method and prior choices](PROTOCOL.md) · [Reproduction](README.md) · [DRIVE recordings](https://github.com/norlab-ulaval/Norlab_wiki/wiki/DRIVE-datasets)

## Six recordings, three platforms

Each new surface has 24 calibration intervals, two excluded intervals and a common test suffix. All methods use the same 526 test maneuvers on snow or ice, each with three two-second responses. A separate source-surface test has 64 maneuvers. The three vehicle means have equal weight. Lower is better. The normalized score combines endpoint error and heading error scaled by half track width and divides by two seconds at nominal top speed. A score of 10% has no meaning as a clearance limit.

| Model | Source test | Transfer, no support | 4 maneuvers | 12 maneuvers | 24 maneuvers |
|---|---:|---:|---:|---:|---:|
| Ideal | 22.06% | 22.16% | 24.96% | 18.11% | 15.14% |
| Fitted | 7.86% | 10.83% | 14.67% | 11.37% | **9.75%** |
| Source kernel | 7.82% | **10.71%** | 14.18% | 11.66% | 9.91% |
| Residual without telemetry | 12.78% | 16.43% | 20.07% | 15.75% | 14.90% |
| Direct recurrent | 8.39% | 11.41% | 15.56% | 11.40% | 10.05% |
| Recurrent residual | **7.66%** | 11.45% | 14.65% | 11.56% | 9.87% |

The following intervals use 4,000 paired block draws within the three recordings. A positive difference means the first method had higher error. The intervals describe these runs. Platform, command distribution and recording conditions vary together.

| Comparison on the new recordings | Difference in percentage points | 95% interval |
|---|---:|---:|
| Fitted less ideal | −11.331 | −11.980 to −10.670 |
| Source kernel less fitted | −0.126 | −0.307 to +0.080 |
| Residual less fitted | +0.617 | +0.422 to +0.816 |
| Residual less source kernel | +0.742 | +0.494 to +0.972 |
| Residual less direct | +0.041 | −0.259 to +0.333 |
| Residual less its no-telemetry control | −4.978 | −5.469 to −4.493 |
| Residual with 24 less zero | −1.581 | −1.985 to −1.188 |
| Fitted with 4 less zero | +3.840 | +3.348 to +4.343 |
| Fitted with 12 less zero | +0.535 | +0.101 to +0.976 |
| Fitted with 24 less zero | −1.088 | −1.497 to −0.682 |
| Residual less fitted, both with 24 | +0.124 | −0.027 to +0.276 |
| Residual less source kernel, both with 24 | −0.044 | −0.207 to +0.121 |

On the smaller source tests the residual difference from fitted was −0.199 points (−0.442 to +0.026). Transfer reversed that ordering. On the new surfaces the recurrent residual improved the tracked HD2 by 0.415 points, regressed the Husky by 2.187 points and regressed the Warthog by 0.078 points. An aggregate score hides the changes in direction.

## What failed

* With the first four labeled maneuvers, fitted error grew on all three vehicles. Even 12 hurt on average. In a retrospective check of the **support** only, HD2's first four final forward requests were all positive and one steady row had 43.5% normalized error. One Warthog row had 43.1%. Treating a few maneuvers as a reliable map of traction warrants a separate test on new recordings.
* With 24, fitted mean position error on the HD2 rose from 154 to 157 mm. On the Husky it fell from 278 to 243 mm and on the Warthog from 955 to 824 mm. Warthog p95 remained 2.43 m. A learned correction can benefit an average and still leave unacceptable misses.
* The source lag sweep selected 0.2, 0.4 and 0.6 s respectively for Husky, HD2 and Warthog. Forward-dominant fits selected 0.3, 0.4 and 0.8 s. Turn-dominant fits selected 0.2, 0.4 and 0.6 s. These are effective offsets. A command stamped upstream of a controller and a delayed pose estimate can masquerade as a slow motor.
* The public inputs include only initial telemetry and future requests. Even the initial samples may reflect upstream filtering. No result measures performance under CU latency, camera motion, payload changes, a missing wheel channel or closed-loop obstacle avoidance. The reference is an estimate from scan registration. The adaptation experiments need an external reference on the new surface.

## Cost of a batch of 48

These are two passes on a shared Apple M4 CPU using Python 3.11.15, NumPy 1.26.4 and one numerical thread. Each value in ms is the median across the three vehicle-specific timing summaries. Each summary uses 61 randomized calls after three warmups, the same 48 development queries and 40 ticks. All calls matched the reference evaluator. Feature formation, inference and integration are included. Source fitting, calibration, recording, perception and planning are outside the timer. Tail behavior depends on other processes.

| Model | Median A | Median B | p95 A | p95 B |
|---|---:|---:|---:|---:|
| Ideal | 0.123 | 0.134 | 0.296 | 0.322 |
| Fitted | 0.290 | 0.338 | 0.945 | 0.715 |
| Source kernel | 7.667 | 7.582 | 15.961 | 16.081 |
| Direct ensemble | 7.519 | 7.142 | 17.033 | 14.714 |
| Residual ensemble | 9.478 | 8.008 | 17.151 | 16.567 |
| Fitted with 24 | 3.042 | 2.713 | 9.624 | 8.712 |
| Residual with 24 | 11.750 | 11.564 | 19.195 | 20.713 |

The 27 full fits, all predictions and the score repeated byte for byte. The maximum absolute difference between a trained network and its exported numerical trajectory on development data was 1.73 × 10⁻⁶ or less across position coordinates in metres and heading in radians. The forecast replay checked command changes after ticks 1, 11, 19 and 39 and tested the no-telemetry input again with all initial measurements removed.

* Score `a2fb316c46812c8377a0984a7dcda2b71bc5e7310a5df3bd03261f42cce47e98`
* Lag study `f4546d5122be31a0f6a826ba8ea9a4573e1bcb783a7e400023c98499c9892a10`

## Error by platform

Each row reports the mean endpoint distance and 95th percentile in metres, absolute mean wrapped heading error in radians, mean planar path error in metres, and mean endpoint distance for transition and steady rows separately. The last column gives the normalized score. Each adapted model uses the same supervised correction and the same number of earlier maneuvers.

### Husky

| Test | Method | Mean | p95 | Heading | Path | Transition | Steady | Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tile | Ideal | 0.276 | 0.871 | 0.861 | 0.139 | 0.331 | 0.248 | 19.24% |
| Tile | Fitted | 0.151 | 0.638 | 0.288 | 0.080 | 0.132 | 0.160 | 8.95% |
| Tile | Kernel | 0.152 | 0.616 | 0.281 | 0.081 | 0.126 | 0.165 | 8.98% |
| Tile | No telemetry | 0.192 | 0.717 | 0.350 | 0.105 | 0.247 | 0.165 | 11.20% |
| Tile | Direct | 0.161 | 0.623 | 0.294 | 0.087 | 0.132 | 0.175 | 9.43% |
| Tile | Residual | 0.151 | 0.645 | 0.278 | 0.080 | 0.131 | 0.161 | 8.87% |
| Snow | Ideal | 0.533 | 1.245 | 0.825 | 0.295 | 0.748 | 0.425 | 30.11% |
| Snow | Fitted | 0.278 | 0.671 | 0.218 | 0.160 | 0.353 | 0.241 | 14.61% |
| Snow | Kernel | 0.271 | 0.655 | 0.188 | 0.155 | 0.346 | 0.233 | 14.08% |
| Snow | No telemetry | 0.392 | 1.076 | 0.382 | 0.223 | 0.642 | 0.267 | 20.99% |
| Snow | Direct | 0.262 | 0.597 | 0.317 | 0.164 | 0.319 | 0.234 | 14.44% |
| Snow | Residual | 0.309 | 0.672 | 0.338 | 0.173 | 0.389 | 0.269 | 16.79% |
| Snow +4 | Ideal | 0.555 | 1.222 | 0.492 | 0.297 | 0.725 | 0.471 | 29.14% |
| Snow +4 | Fitted | 0.307 | 0.694 | 0.227 | 0.178 | 0.350 | 0.286 | 15.99% |
| Snow +4 | Kernel | 0.293 | 0.653 | 0.213 | 0.169 | 0.341 | 0.269 | 15.23% |
| Snow +4 | No telemetry | 0.391 | 1.003 | 0.364 | 0.229 | 0.573 | 0.300 | 20.77% |
| Snow +4 | Direct | 0.294 | 0.645 | 0.258 | 0.180 | 0.331 | 0.276 | 15.52% |
| Snow +4 | Residual | 0.316 | 0.670 | 0.246 | 0.180 | 0.373 | 0.288 | 16.57% |
| Snow +12 | Ideal | 0.359 | 0.922 | 0.343 | 0.200 | 0.520 | 0.279 | 19.06% |
| Snow +12 | Fitted | 0.247 | 0.550 | 0.193 | 0.144 | 0.286 | 0.228 | 12.99% |
| Snow +12 | Kernel | 0.246 | 0.559 | 0.183 | 0.142 | 0.281 | 0.229 | 12.86% |
| Snow +12 | No telemetry | 0.321 | 0.807 | 0.372 | 0.202 | 0.474 | 0.244 | 17.59% |
| Snow +12 | Direct | 0.242 | 0.530 | 0.242 | 0.147 | 0.283 | 0.221 | 13.00% |
| Snow +12 | Residual | 0.264 | 0.588 | 0.236 | 0.150 | 0.308 | 0.242 | 14.02% |
| Snow +24 | Ideal | 0.325 | 0.793 | 0.255 | 0.177 | 0.456 | 0.260 | 16.94% |
| Snow +24 | Fitted | 0.243 | 0.580 | 0.196 | 0.140 | 0.294 | 0.217 | 12.72% |
| Snow +24 | Kernel | 0.242 | 0.574 | 0.182 | 0.140 | 0.291 | 0.218 | 12.63% |
| Snow +24 | No telemetry | 0.321 | 0.807 | 0.406 | 0.204 | 0.465 | 0.250 | 17.74% |
| Snow +24 | Direct | 0.245 | 0.530 | 0.219 | 0.144 | 0.298 | 0.219 | 12.96% |
| Snow +24 | Residual | 0.259 | 0.583 | 0.211 | 0.146 | 0.312 | 0.233 | 13.62% |

Source has 18 intervals. Transfer has 175 intervals. Each interval has one transition and two steady rows.

### HD2

| Test | Method | Mean | p95 | Heading | Path | Transition | Steady | Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tile | Ideal | 0.348 | 1.207 | 0.632 | 0.229 | 0.692 | 0.176 | 17.60% |
| Tile | Fitted | 0.187 | 0.479 | 0.390 | 0.131 | 0.264 | 0.148 | 10.07% |
| Tile | Kernel | 0.187 | 0.504 | 0.392 | 0.131 | 0.242 | 0.159 | 10.03% |
| Tile | No telemetry | 0.266 | 0.850 | 0.538 | 0.184 | 0.506 | 0.147 | 13.94% |
| Tile | Direct | 0.184 | 0.526 | 0.428 | 0.136 | 0.242 | 0.155 | 10.21% |
| Tile | Residual | 0.176 | 0.569 | 0.391 | 0.128 | 0.237 | 0.145 | 9.66% |
| Snow | Ideal | 0.322 | 1.119 | 0.524 | 0.207 | 0.632 | 0.167 | 15.89% |
| Snow | Fitted | 0.154 | 0.392 | 0.271 | 0.091 | 0.208 | 0.126 | 7.80% |
| Snow | Kernel | 0.157 | 0.389 | 0.271 | 0.089 | 0.203 | 0.133 | 7.97% |
| Snow | No telemetry | 0.263 | 0.967 | 0.554 | 0.177 | 0.510 | 0.140 | 14.04% |
| Snow | Direct | 0.150 | 0.324 | 0.296 | 0.104 | 0.173 | 0.139 | 7.86% |
| Snow | Residual | 0.141 | 0.350 | 0.276 | 0.084 | 0.174 | 0.125 | 7.39% |
| Snow +4 | Ideal | 0.427 | 1.173 | 0.504 | 0.234 | 0.669 | 0.307 | 19.83% |
| Snow +4 | Fitted | 0.231 | 0.446 | 0.240 | 0.120 | 0.275 | 0.209 | 10.53% |
| Snow +4 | Kernel | 0.199 | 0.401 | 0.222 | 0.107 | 0.236 | 0.180 | 9.20% |
| Snow +4 | No telemetry | 0.347 | 1.064 | 0.492 | 0.217 | 0.567 | 0.238 | 16.58% |
| Snow +4 | Direct | 0.230 | 0.384 | 0.241 | 0.136 | 0.242 | 0.224 | 10.48% |
| Snow +4 | Residual | 0.216 | 0.396 | 0.230 | 0.113 | 0.233 | 0.207 | 9.89% |
| Snow +12 | Ideal | 0.304 | 0.967 | 0.430 | 0.168 | 0.547 | 0.182 | 14.59% |
| Snow +12 | Fitted | 0.171 | 0.415 | 0.257 | 0.096 | 0.231 | 0.140 | 8.35% |
| Snow +12 | Kernel | 0.189 | 0.418 | 0.226 | 0.103 | 0.230 | 0.169 | 8.91% |
| Snow +12 | No telemetry | 0.283 | 0.953 | 0.528 | 0.182 | 0.521 | 0.165 | 14.62% |
| Snow +12 | Direct | 0.164 | 0.324 | 0.281 | 0.097 | 0.188 | 0.152 | 8.29% |
| Snow +12 | Residual | 0.160 | 0.354 | 0.243 | 0.089 | 0.194 | 0.143 | 7.84% |
| Snow +24 | Ideal | 0.264 | 0.783 | 0.372 | 0.130 | 0.451 | 0.171 | 12.77% |
| Snow +24 | Fitted | 0.157 | 0.384 | 0.250 | 0.087 | 0.216 | 0.128 | 7.84% |
| Snow +24 | Kernel | 0.168 | 0.430 | 0.225 | 0.091 | 0.215 | 0.145 | 8.13% |
| Snow +24 | No telemetry | 0.271 | 0.935 | 0.493 | 0.179 | 0.513 | 0.149 | 13.93% |
| Snow +24 | Direct | 0.148 | 0.307 | 0.264 | 0.086 | 0.180 | 0.132 | 7.63% |
| Snow +24 | Residual | 0.145 | 0.346 | 0.237 | 0.080 | 0.179 | 0.128 | 7.33% |

Source has 30 intervals. Transfer has 180 intervals. Each interval has one transition and two steady rows.

### Warthog

| Test | Method | Mean | p95 | Heading | Path | Transition | Steady | Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gravel | Ideal | 2.642 | 5.223 | 1.660 | 1.424 | 3.098 | 2.414 | 29.34% |
| Gravel | Fitted | 0.426 | 1.082 | 0.205 | 0.267 | 0.661 | 0.309 | 4.55% |
| Gravel | Kernel | 0.419 | 0.967 | 0.169 | 0.238 | 0.575 | 0.341 | 4.45% |
| Gravel | No telemetry | 1.247 | 3.772 | 0.571 | 0.831 | 2.692 | 0.524 | 13.20% |
| Gravel | Direct | 0.493 | 1.196 | 0.333 | 0.340 | 0.785 | 0.348 | 5.53% |
| Gravel | Residual | 0.410 | 1.141 | 0.214 | 0.273 | 0.637 | 0.297 | 4.44% |
| Ice | Ideal | 1.540 | 4.897 | 1.721 | 0.930 | 1.753 | 1.433 | 20.49% |
| Ice | Fitted | 0.955 | 3.087 | 0.352 | 0.614 | 0.927 | 0.968 | 10.09% |
| Ice | Kernel | 0.959 | 3.214 | 0.367 | 0.549 | 1.028 | 0.925 | 10.07% |
| Ice | No telemetry | 1.263 | 3.754 | 0.811 | 0.666 | 1.819 | 0.985 | 14.25% |
| Ice | Direct | 1.009 | 3.153 | 0.717 | 0.682 | 0.963 | 1.032 | 11.93% |
| Ice | Residual | 0.960 | 3.116 | 0.363 | 0.621 | 0.938 | 0.971 | 10.17% |
| Ice +4 | Ideal | 2.311 | 5.449 | 1.516 | 1.268 | 2.381 | 2.276 | 25.91% |
| Ice +4 | Fitted | 1.697 | 3.821 | 0.532 | 1.009 | 1.569 | 1.762 | 17.50% |
| Ice +4 | Kernel | 1.739 | 3.639 | 0.687 | 0.945 | 1.703 | 1.757 | 18.12% |
| Ice +4 | No telemetry | 2.065 | 4.164 | 1.346 | 0.903 | 2.216 | 1.990 | 22.86% |
| Ice +4 | Direct | 1.762 | 3.606 | 1.502 | 1.069 | 1.615 | 1.836 | 20.69% |
| Ice +4 | Residual | 1.694 | 3.756 | 0.553 | 1.003 | 1.561 | 1.760 | 17.49% |
| Ice +12 | Ideal | 1.863 | 4.689 | 1.241 | 0.857 | 1.960 | 1.814 | 20.69% |
| Ice +12 | Fitted | 1.248 | 2.970 | 0.319 | 0.683 | 1.264 | 1.240 | 12.76% |
| Ice +12 | Kernel | 1.287 | 3.045 | 0.357 | 0.680 | 1.305 | 1.279 | 13.22% |
| Ice +12 | No telemetry | 1.330 | 3.157 | 0.932 | 0.684 | 1.550 | 1.220 | 15.05% |
| Ice +12 | Direct | 1.190 | 2.871 | 0.548 | 0.641 | 1.205 | 1.183 | 12.90% |
| Ice +12 | Residual | 1.252 | 3.004 | 0.321 | 0.686 | 1.267 | 1.244 | 12.81% |
| Ice +24 | Ideal | 1.426 | 3.693 | 0.850 | 0.685 | 1.724 | 1.277 | 15.70% |
| Ice +24 | Fitted | 0.824 | 2.425 | 0.322 | 0.494 | 0.911 | 0.781 | 8.67% |
| Ice +24 | Kernel | 0.841 | 2.547 | 0.367 | 0.476 | 0.931 | 0.797 | 8.98% |
| Ice +24 | No telemetry | 1.094 | 2.841 | 0.894 | 0.592 | 1.333 | 0.975 | 13.01% |
| Ice +24 | Direct | 0.862 | 2.480 | 0.488 | 0.483 | 0.944 | 0.822 | 9.57% |
| Ice +24 | Residual | 0.821 | 2.486 | 0.324 | 0.492 | 0.902 | 0.781 | 8.66% |

Source has 16 intervals. Transfer has 171 intervals. Each interval has one transition and two steady rows.

### Individual fits before adaptation

The entries are percentages for seeds 21737, 37171 and 72931 in order. The ensemble averages body velocities before integration. Its score can differ from the average of these scores.

| Vehicle | Network | Source | Transfer |
|---|---|---:|---:|
| husky | No telemetry | 11.26 / 11.21 / 11.18 | 20.58 / 20.99 / 21.71 |
| husky | Direct | 9.45 / 9.48 / 9.40 | 14.80 / 15.08 / 14.38 |
| husky | Residual | 8.92 / 8.92 / 8.88 | 15.97 / 16.55 / 18.36 |
| hd2 | No telemetry | 14.38 / 14.17 / 13.48 | 14.36 / 14.13 / 13.87 |
| hd2 | Direct | 10.24 / 10.30 / 10.21 | 7.98 / 7.92 / 7.84 |
| hd2 | Residual | 9.93 / 9.68 / 9.50 | 7.44 / 7.48 / 7.39 |
| warthog | No telemetry | 13.13 / 13.27 / 13.37 | 14.23 / 14.46 / 14.16 |
| warthog | Direct | 4.45 / 6.14 / 4.49 | 10.82 / 11.44 / 10.82 |
| warthog | Residual | 4.49 / 4.40 / 4.48 | 10.15 / 10.14 / 10.23 |

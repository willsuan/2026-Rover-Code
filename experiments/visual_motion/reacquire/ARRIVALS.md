# Did a camera correction help the rover finish?

[Steering trial](DRIVING.md) · [Displacement experiment](RESULTS.md) · [Geometric control](FOLLOWUP.md) · [Reproduce](README.md) · [Contact inspection](../../single_survey/IMPACT.md)

**Keep the existing steering reference.** The chosen correction added 33 contact-free arrivals on 512 new combined roads. The number of drives with a non-tire strike increased from 11 to 12. This violates the predeclared contact requirement even though the paired arrival difference was positive. All drives used the synthetic mechanics, sensor models and terrain. No robot was commanded.

## Paired results

All arms declined the same 126 starts. Of 386 departures, 292 used a detour. Labels for arrival count all requests in the denominator. Distances below describe departures only. A strike is any non-tire contact over 1 N in the 2 ms simulation records. Unsettled endings can overlap other failures.

| Position rule at camera return | Contact-free arrivals | Strikes | Unsettled | Median end distance, mm | 95th, mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continue the old estimate | 253 | 11 | 45 | 59.35 | 231.0 |
| Spectral shift | 272 | 13 | 50 | 50.47 | 207.1 |
| Guarded spectral shift | 272 | 13 | 50 | 50.47 | 207.1 |
| Selected projection and learned weight | 286 | 12 | 52 | 36.63 | 200.5 |
| Same selection released 200 ms later | 283 | 13 | 57 | 38.43 | 214.7 |
| Additional projected shift at full weight | 284 | 12 | 53 | 37.95 | 207.0 |

* The selected method gained 48 and lost 15 arrivals against the old estimate. The net difference was +6.45 percentage points, with a paired 95% bootstrap interval of +3.52 to +9.38. It added two strikes and removed one. The strike-rate interval was −0.39 to +0.78 points. A small sample of rare events cannot establish an upper bound on risk.
* Against the fixed guard, the selected method gained 17 and lost three arrivals, +2.73 points (+1.17 to +4.49). Changing both projection and weighting does not isolate the neural contribution. In the additional geometric comparison, full weight minus the learned choice was −0.39 points (−1.37 to +0.59). The two approaches shared the same strike count. The extra comparison does not establish a benefit from the learned weight alone.
* Deferring the chosen offset lost seven successes and gained four relative to immediate release, −0.59 points (−1.76 to +0.59). This delays a single estimate. The simulator gives all other processing and communication zero latency.
* The chosen rule reduced **displacement error during the blind interval** from 55.41 to 11.46 mm on average. It helped 349 departures and hurt 37. The worst fell from 240.9 to 49.3 mm. All 86 initial errors above 80 mm were removed. It changed the ground projection on 169 returns. The full-weight projection achieved 10.96 mm on average. Neither figure measures absolute error on arrival.
* The auditor regenerated decisions, compared histories up to receipt, and checked the immediate and delayed corrections for equality. It verified 136,146 decisions across the five original arms and 20,466 across the extra control. The number of drive replays was 5,440 plus 896. Many use the same motion request.

## Repeat and stress tests

Each entry gives **arrivals / strikes**. A conditional agreement in one column can hide different paths. Only the first two rows contribute to the primary interval.

| Group | Requests | Declines | Continue | Spectral | Guarded | Selected | Delayed | Full projection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined A | 256 | 52 | 137 / 6 | 144 / 7 | 144 / 7 | 152 / 7 | 149 / 7 | 149 / 7 |
| Combined B | 256 | 74 | 116 / 5 | 128 / 6 | 128 / 6 | 134 / 5 | 134 / 6 | 135 / 5 |
| Uninterrupted | 192 | 4 | 177 / 0 | 177 / 0 | 177 / 0 | 177 / 0 | 177 / 0 | — |
| Changed mechanics | 128 | 33 | 51 / 5 | 54 / 5 | 54 / 5 | 62 / 5 | 64 / 5 | 63 / 5 |
| Stripes | 128 | 37 | 13 / 6 | 13 / 5 | 13 / 5 | 15 / 5 | 16 / 5 | 17 / 5 |
| Weak optics | 128 | 125 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |

## Inspect the changes in contact

The auditor restored every struck course, measured the first force excursion and compared the actual capsule with the box, plus frozen-link sweeps. The planner had only the parked stereo pair. Hidden box dimensions and the measured solver trajectory enter this inspection only.

| Event | First affected part | Time, s | First normal force, N | Planner gap, mm | Parked full link on plan, mm | Height of box, mm | Cells marked / all |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 17, added | Rear right | 5.902 | 156 | +106 | −6.40 | 118.6 | 30 / 64 |
| B 165, added | Rear right | 5.720 | 317 | +58 | −11.11 | 122.6 | 38 / 64 |
| B 105, removed | Rear left | 5.384 | 162 | +127 | +70.41 | 127.7 | 14 / 40 |

On B 105 the parked link retained 70.41 mm of clearance on the intended path and overlapped the box by 0.084 mm on the physical path. The measured closest point at first contact was 21.78 mm up the axis. Even the real end sphere still had 7.64 mm clearance.

The positive raster gaps and negative full-link gaps on both new strikes explain why a change in steering can expose a risk already present in an intended path. In B 165 the measured end sphere remained clear by 0.061 mm when the full link penetrated by 0.064 mm. Correcting position alone cannot certify a preplanned path. Test route ranking and an independent clearance check on new scenes before changing the steering reference.

* Primary report SHA-256 `ffce9c12fa9d413a55408f64543f6cbd80eac4578f54e7eda9c559b6ba2580cb`
* Extra projection report SHA-256 `06bcde90aaa884637bddb2be4fb2bf3b4cb491126886f74904080a2a9fce67a1`

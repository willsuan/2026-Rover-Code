# Which drives finished at the requested pose?

In the combined simulation, planning a detour from the learned stationary terrain map produced **190 contact-free finishes in 256 requests**. The previous controller finished 67. A simpler median map also finished 190, with 13 recorded non-tire terrain strikes against zero for the learned map. The difference in completion against a tuned geometric map was inconclusive. The most persuasive result is the effect of planning around obstacles.

The [protocol](PROTOCOL.md) fixes the final position, heading and time. A decline or any non-tire force above 1 N counts as a failed request. A simulated body strike can go undetected in the controller's 20 ms sampling window and still count against it here. Successful arrival requires the last 200 ms to be settled, position within 80 mm and absolute heading error at most 0.08 rad. The [post task](../post_approach/PROTOCOL.md) is a separate experiment with a different endpoint.

## Nine controllers on the same courses

Each entry gives **successful requests / non-tire strikes / declines**. These counts omit some failure types and should not be added to obtain the total. Columns can share a requested course and noise draws. There are 10,368 simulated drives in this panel.

| Policy | Ordinary, 256 | Added lag, 192 | Higher obstacles, 256 | Poor view, 192 | Combined, 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous tracker | 252 / 0 / 0 | 173 / 0 / 0 | 141 / 68 / 0 | 187 / 0 / 0 | 67 / 75 / 0 |
| Rolling response | 249 / 0 / 0 | 187 / 0 / 0 | 137 / 67 / 0 | 186 / 0 / 0 | 84 / 70 / 0 |
| Rolling plus height | 250 / 0 / 0 | 184 / 0 / 0 | 143 / 63 / 0 | 187 / 0 / 0 | 78 / 74 / 0 |
| Hold if blocked | 234 / 0 / 15 | 174 / 0 / 13 | 48 / 0 / 208 | 167 / 0 / 19 | 48 / 0 / 208 |
| Single depth image | 241 / 0 / 4 | 180 / 0 / 4 | 199 / 5 / 41 | 186 / 0 / 0 | 177 / 18 / 7 |
| Burst median | 241 / 0 / 6 | 181 / 0 / 4 | 195 / 2 / 54 | 185 / 0 / 1 | 190 / 13 / 27 |
| Tuned geometry | 239 / 0 / 8 | 179 / 0 / 5 | 192 / 0 / 64 | 179 / 0 / 7 | 184 / 2 / 61 |
| Learned contour | 245 / 0 / 3 | 184 / 0 / 3 | 195 / 0 / 61 | 180 / 0 / 5 | **190 / 0 / 62** |
| Learned plus height | 246 / 0 / 3 | 181 / 0 / 3 | 195 / 0 / 61 | 181 / 0 / 5 | 188 / 1 / 62 |

Differences below compare the learned contour with each alternative on the combined condition, in percentage points with paired 95% bootstrap intervals. Gains and losses count requests on which exactly one method succeeded. Zero events in these runs cannot establish zero risk.

| Comparator | Gained | Lost | Completion difference |
| --- | ---: | ---: | ---: |
| Previous | 123 | 0 | +48.05 [41.80, 54.30] |
| Tuned geometry | 11 | 5 | +2.34 [−0.78, 5.47] |
| Rolling | 108 | 2 | +41.41 [35.55, 47.66] |
| Rolling plus height | 114 | 2 | +43.75 [37.88, 50.00] |
| Hold | 142 | 0 | +55.47 [49.60, 61.72] |
| Single | 22 | 9 | +5.08 [0.78, 9.38] |
| Burst | 8 | 8 | 0.00 [−2.74, 3.12] |
| Learned plus height | 5 | 3 | +0.78 [−1.17, 3.12] |

The strike difference against burst was −5.08 points [−7.81, −2.73]. On ordinary terrain completion **fell** by 2.73 points versus the previous tracker [−5.08, −0.78]. With poorer imagery alone it fell by 3.65 points [−6.25, −1.04]. With longer lag alone it improved by 5.73 points [1.56, 9.90]. The five exposures are stationary. No sensor observes changes in the route while the learned contour arm drives.

## Investigating the misses

The following analysis was added after scoring. [Replay](diagnose.py) applies the recorded commands with the original actuator settings and two-second history. It requires the identical saved poses. A patch contact here means a **tire** carried over 1 N against a raised patch at a sampled 20 ms endpoint. Tire contacts were intentionally excluded from the strike metric.

| Condition | Declines | Of those, another arm finished | Failures after departure | Of those, touched a patch |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 3 | 3 | 8 | 8 |
| Added lag | 3 | 3 | 5 | 5 |
| Higher obstacles | 61 | 25 | 0 | 0 |
| Poor view | 5 | 5 | 7 | 7 |
| Combined | 62 | 10 | 4 | 4 |

In the combined condition, 48 declines had a nominal goal overlapping the diagnostic suspension or tire projection. Five of those still had at least one successful alternative. The overlay is too crude to prove a conflict. The other controllers supply a lower bound on avoidable refusals, visible only in hindsight.

Of the 194 combined requests that started, 146 used a new path. Median final error was 9.6 mm and p95 was 29.0 mm. Four drives failed after a detour. All four had unsettled motion, 118–154 loaded tire-patch samples and a side request at the speed limit for 50–57 of 72 control intervals. Final errors on indices 35, 159, 189 and 212 were 1.797, 0.590, 1.531 and 0.896 m. The extra height feedback finished three of these four, yet did worse overall. A more useful test is to recognize slow progress using measured motion and tracking history before committing to another high-demand interval.

```sh
python -m corridor_study.diagnose "$R/fixed" "$R/fixed-diagnose.json"
python -m corridor_study.diagnose "$R/fixed" "$R/fixed-diagnose.json" --verify
```

The [full scorer](score.py) and diagnostic reproduced the reports exactly. The score SHA-256 is `150303267a3bf2351667947525e21efc59c5416127c9e0c392023d8c58e54728`. The diagnostic SHA-256 is `2211482acc660a3def7a0ae9270b5acccb4ad23d6f51a6c301b6067668092d42`. The mechanical dimensions, assumed independent odometry, image model, timing and motor response require separate CU measurements. These are simulator results only.

Independent full replay also reproduced all 10,368 trajectories, force traces, decisions and observation fingerprints across the five conditions on the original stack. See [the follow-up warning protocol](../progress_study/PROTOCOL.md) for a separate test of early detection. [Flexible post arrival](../post_approach/RESULTS.md) uses a different end condition.

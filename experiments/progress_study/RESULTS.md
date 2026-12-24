# Warning before loss of progress

We recommend logging the linear score alongside independent localization. It identified all 121 large misses early on the primary panel with fewer false warnings than the best single-score calibration rule. **Do not wire this warning to drive control.** It depends on independent pose information and misses many impacts. Even zero demand changes where the rover can slide.

[Study design](PROTOCOL.md) · [Reproduction](README.md) · [Streaming monitor](../../ros2_ws/src/rover_replay/PROGRESS.md)

## Primary comparison

The 512 combined courses with the rolling tracker produced 121 large misses, 172 successes, 155 non-tire strikes and 64 other failures. All departed. Here and below a large miss excludes strikes and holds. Early means by 5.8 s. A first alarm can occur through 7.0 s. The second column is the median first warning **on detected misses**, including later warnings. A warning on a struck drive can come after impact. The final column imposes lead time.

| Score | Early / 121 | First (s) | Any / 121 | False / 172 | Other / 64 | Strike / 155 | ≥400 ms before / 155 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear | 121 | 3.6 | 121 | 6 | 56 | 79 | 59 |
| Point network | 121 | 3.6 | 121 | 8 | 54 | 70 | 53 |
| Temporal network | 120 | 3.8 | 120 | 6 | 52 | 66 | 51 |
| Required speed | 117 | 3.8 | 121 | 13 | 56 | 62 | 49 |
| Braking rule | 116 | 4.6 | 121 | 8 | 57 | 35 | 21 |
| Position | 114 | 4.0 | 116 | 10 | 54 | 51 | 38 |
| Slip | 56 | 4.6 | 64 | 6 | 19 | 39 | 30 |

Against required speed the linear score gained four early detections and lost none. The paired difference was +3.31 percentage points (95% course bootstrap interval +0.83 to +6.61). It added one false warning and removed eight, a difference of −4.07 points (−7.56 to −1.16). Individual first warnings could still be 1.6 s later. We kept the preselected score and cutoffs for every panel.

## Transfer

Each cell lists **early / large misses**, **false / successes**, and the number of **declines**. A dash means no examples of that outcome. Use each row independently. Success here includes the simulated pose, yaw, stability and no-contact requirements, without the later camera-confirmation task.

| Condition | Previous tracker | Rolling tracker | Burst detour | Learned detour |
|---|---|---|---|---|
| Ordinary (384) | —, 0/372, 0 | —, 0/368, 0 | —, 0/358, 9 | —, 0/368, 3 |
| Lag (256) | —, 0/232, 0 | —, 1/243, 0 | —, 0/235, 5 | —, 0/241, 2 |
| Higher (384) | 34/34, 2/205, 0 | 49/49, 1/188, 0 | 4/5, 0/291, 78 | —, 0/282, 97 |
| Combined (512) | 108/109, 1/143, 0 | 121/121, 6/172, 0 | 31/33, 0/381, 56 | 6/6, 0/364, 137 |
| Changed (384) | 61/62, 0/129, 0 | 66/66, 1/147, 0 | 22/25, 1/280, 38 | 9/10, 1/270, 92 |

The learned planner left only six combined large misses and three strikes. One of the three had at least 400 ms of warning. On the changed plant the burst arm had one large miss with no alarm at all, two more after the early cutoff, and only four of sixteen strikes with 400 ms of warning. A planner changes the distribution of the remaining problems.

**Independent pose is critical.** On the primary panel, freezing localization after 3 s caused alarms on all 172 successful drives. Replacing pose with the reference after 3 s left just one of 121 large misses detected early. These are altered sensor tapes with unchanged commands. Fresh timestamps cannot prove that a moving pose estimate is independent of the plan or of spinning wheels.

## If a warning changes the commands

From the original start we reran 3,817 distinct branches, checking the complete prefix and retaining the delayed motor state. The action sets the speed requests to zero with the original torque limits. There is no parking brake or recovery policy here. All counts include the drives whose commands never changed.

| Rolling condition | Rule | Interrupted | Of these, successes | Original strikes | With zero now | With 200 ms extra delay |
|---|---|---:|---:|---:|---:|---:|
| Higher | Linear | 107 | 1 | 102 | 69 | 76 |
| Higher | Speed | 122 | 9 | 102 | 72 | 79 |
| Combined | Linear | 262 | 6 | 155 | 114 | 119 |
| Combined | Speed | 252 | 13 | 155 | 119 | 121 |
| Changed | Linear | 160 | 1 | 119 | 97 | 99 |
| Changed | Speed | 150 | 5 | 119 | 102 | 105 |

On the primary panel, immediate zero following a linear warning eliminated 41 of 155 strikes. Of the remaining 114, 38 persisted despite a warning and 76 had none. On the 121 large misses the median remaining travel fell from 1.387 m to 0.115 m and the median remaining time requesting the limit fell from 2.9 s to zero. The longest residual travel was 0.376 m. The vehicle still ended a median 2.048 m from its goal. On the combined learned detour the same action reduced three strikes to two and interrupted seven drives.

There was **one new strike**. On higher course 4, rolling tracker, the unmodified rover missed the goal by 1.163 m without striking. Required speed warned at 4.8 s. An immediate change was strike-free, but changing at 5.0 s put the right-front suspension into the step at 6.570 s. The linear monitor warned at 3.8 s and both of its branches were strike-free. This selected example warrants a separate sensitivity check. The measured force belongs to one contact model.

## Cost and reproducibility

The packaged streaming reader agreed with batch inference on every threshold decision and first alarm in 244,677 opportunities. The largest absolute score difference was 5.73 × 10⁻⁶ or less. On a shared M4 host (Darwin arm64, Python 3.11.15, NumPy 1.26.4), a single `add` measured 8.834 µs median, 22.500 µs p95, 41.677 µs p99 and 925.542 µs maximum. This excludes transport, creating the packet, sensor processing and initialization. It does not establish an onboard deadline.

The evaluation report has SHA-256 `b4819118c403491b7d804d80faab85112fecd4392528c08595b515fc8293cead`. The streaming panel has `97843d3a430508564df58f40d2a89414d9d497a6ce9573129bba5eda40ec254c`. The saved timing summary is checked for consistency on replay. New timings vary. Both reports and all five sets of intervention results reproduced in verification mode. The four trackers share each of 1,920 simulated scenario entries. Do not treat all 7,680 drives as independent field trials.

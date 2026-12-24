# Aim and wait affect different failure modes

The best next map comparison is a **1.175 m axial aim** with a separately verified stop. In the combined sample, the 45 mm change added 41 confirmed stops over the original aim. Almost all of the gain came from making the position easier to confirm. On the offset stress sample it also put seven more vehicles inside the minimum allowed gap. Do not reduce the aim across the board.

[Protocol](PROTOCOL.md) · [Replay](README.md) · [Clearance estimation](../clearance_study/RESULTS.md)

## Matched longer waits

All policies use a single 1.4 s settling interval for the comparisons below. Entries are **fully confirmed / physically qualifying**, with every request in the denominator, including declines. The region search adjusts position and final heading around each aim. The simulator is an independent evaluator of pose, near and far gaps, motion, holds and ground impacts. The post is a virtual optical target with a measured axis and no collision geometry.

| Planner | Ordinary, 256 | Combined, 384 | Changed, 320 | Offset, 256 |
|---|---:|---:|---:|---:|
| Map, 1.220 | 211 / 256 | 299 / 366 | 237 / 293 | 86 / 223 |
| Centered map, 1.175 | 230 / 255 | 340 / 367 | 270 / 292 | 87 / 216 |
| Sighted, 1.220 | 242 / 250 | 343 / 354 | 281 / 286 | 164 / 169 |
| Close sighted, 1.175 | 243 / 250 | 344 / 355 | 276 / 287 | 162 / 169 |
| Buffered close sighted | 243 / 250 | 333 / 341 | 272 / 281 | 161 / 166 |

The primary paired comparison on combined courses gained 49 and lost eight. This is +10.68 percentage points, with a 95% course bootstrap interval of +7.03 to +14.32. Physical qualification changed by +0.26 points (−1.04 to +1.56). The camera rejected 60 map departures for the far bound versus 17 with centering. The original rectangular calculation would have confirmed 269 and 261 respectively. **The recommendation depends on the geometry model.** Keep the same uncertainty and distance checks on both arms.

Centering also gained 37 confirmations and lost four on changed mechanics. In offset stress, the gain was 16 with 15 lost. The number too close rose from 12 to 19. Sighting almost doubled confirmations in this stress case, at the expense of many more declined departures. The 0.36 m map-consistency check stays fixed.

## Extra 400 ms at zero request

| Centered map | Unsettled, 1.0 → 1.4 s | Confirmed, 1.0 → 1.4 s | Change in unsettled, percentage points (95% interval) |
|---|---:|---:|---:|
| Ordinary | 1 → 1 | 231 → 230 | 0.00 [0.00, 0.00] |
| Combined | 6 → 1 | 342 → 340 | −1.30 [−2.60, −0.26] |
| Changed | 11 → 2 | 266 → 270 | −2.81 [−4.69, −1.25] |
| Offset | 5 → 1 | 85 → 87 | −1.56 [−3.52, −0.39] |

An additional wait reduced unsettled endpoints under several conditions, at a time cost of 400 ms per request. On combined courses it recovered one physical qualification, gained one full confirmation and lost three. A fresh exposure can pass or fail independently of the rest criterion. Neither fixed delay guarantees the body has stopped. No retries, post-selection of the better observation, or physical latency estimates enter these results.

## Incidents, refusals and the rest of the evidence

Each entry lists **strikes / declines / too near / too far** for the 1.4 s wait. A drive may appear in several categories. Near checks cover the full sampled path, far checks use the endpoint. The original short wait had the same counts except for 33 too far on changed close and 40 on changed buffered. The camera produced no accepted range violations or mismatched axes in these runs.

| Planner | Ordinary | Combined | Changed | Offset |
|---|---:|---:|---:|---:|
| Map | 0 / 0 / 0 / 0 | 0 / 13 / 0 / 18 | 7 / 11 / 0 / 26 | 0 / 10 / 12 / 21 |
| Centered map | 0 / 0 / 0 / 0 | 0 / 12 / 0 / 16 | 8 / 12 / 0 / 27 | 0 / 10 / 19 / 20 |
| Sighted | 0 / 6 / 0 / 6 | 4 / 21 / 0 / 30 | 9 / 15 / 0 / 34 | 1 / 84 / 0 / 87 |
| Close sighted | 0 / 6 / 0 / 6 | 2 / 21 / 0 / 29 | 8 / 16 / 0 / 32 | 1 / 84 / 0 / 87 |
| Buffered close sighted | 0 / 6 / 0 / 6 | 0 / 41 / 0 / 43 | 4 / 27 / 0 / 39 | 0 / 90 / 0 / 90 |

The larger buffer removed two combined strikes (paired −0.52 points, interval −1.30 to 0.00), four on changed mechanics (−1.25, −2.50 to −0.31) and one under offset stress. It also added 20, 11 and six declines respectively. A zero cell here cannot establish a hardware risk bound.

There was one wrong camera indication, on the same changed-mechanics close-sighted request at **both** wait durations. Course 102 struck the middle-left suspension at 4.944 s, peaking at 98.09 N in the simulator. Two control intervals contained contact above 1 N. Neither endpoint showed it. The ideal 2 ms event history correctly withheld both confirmations. This would require independent reliable event coverage on the real vehicle. Simply waiting for the camera and wheel rates to agree does not establish that earlier motion was clean.

The independent report includes 1,216 scene entries, 6,080 simulated drives and 12,160 single-time decisions. The two decisions share the same drive and matched noise draws. The five policies share scene IDs. The score reran with digest `cfa9e2285ba98f6a263f2b8b945efd10112be0b53043ba73c8d2d455c691ba90`.

A separate replay regenerated all four archives from their course seeds. The commands, solver trajectories, impact history, survey and confirmation records, including the delayed second window, reproduced byte for byte on this machine. This tests the software replay under one simulator and one contact law. It leaves physical stopping distance, terrain contact detection and optical errors open for measurement.

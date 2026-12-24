# A fast write does not establish timely reception

Two distinct offline trials on a shared Apple arm64 laptop found interruptions under an unchanged **40 ms** exclusive lease. Neither trial includes a vehicle. The timing distributions on another host, especially a Jetson or microcontroller, must be measured independently. The time limit is a research setting, subject to mechanical, controls and safety review. Neither trial estimates a safe physical stopping distance.

## One hour of writer timing

[Native comparison](../rover_lab/native_timing.py) ran the three arms under the same seven-worker workload with a shared release phase. [Replaying recorded intervals](../rover_lab/lease_gaps.py) without any additional delivery delay yielded the following. All observed deadline violations in this run were already late by the next dispatch. One interval of eight integer millisecond ticks overlapped all three.

| Writer | Miss pairs | Admitted before first rejection | Worst extra gap budget, ms |
| --- | ---: | ---: | ---: |
| Python 50 Hz | 2 | 32,567 | −18.33 |
| C++ 50 Hz | 2 | 32,567 | −17.94 |
| C++ 100 Hz | 1 | 221,139 | −7.67 |

The budget is 39 ms minus the worst recorded interval from previous issue to next completion. This guards any fractional phase of a millisecond tick counter. A shorter job cannot recover an expired grant. This run used assumed delivery and cannot resolve the interval after handoff.

## Two hours with a receiving thread

The [second study](../rover_lab/pipe_compare.py) sent a slot identifier over each anonymous pipe. Three processes used one monotonic origin without injected delays or losses. Other computational work ran during the capture. The load was uncontrolled and this is not a direct comparison to the one-hour experiment. No scheduling priority, device or physical channel was involved.

| Writer | Observations | Skipped slots | Misses | Late by issue | During job | After ready | Receipt p99, ms | Worst lateness, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single sleep 50 Hz | 359,962 | 38 | 43 | 15 | 0 | 28 | 2.231 | 128.39 |
| Staged 50 Hz | 359,970 | 30 | 34 | 13 | 0 | 21 | 2.347 | 129.86 |
| Staged 100 Hz | 719,818 | 182 | 25 | 10 | 0 | 15 | 2.378 | 118.75 |

Receipt is elapsed time from the observed issue to the reader timestamp. Lateness compares arrival to the earliest of the preceding deadline, this frame's own expiry and the end of the run. Initial arming has a separate bound. All transmitted records arrived. Each arm had two records already past their own expiry. A delivered record can be fresh by itself and still fail to replace its predecessor in time.

The first misses on all three arms were observed near 97.97 s. Each arm would have inhibited after its first failure. Further opportunities were diagnostic only. [Exact timestamp analysis](../rover_lab/pipe_gaps.py) found 19 shared intervals of lateness across all three streams, with summed span 450.266 ms and maximum span 107.746 ms. Overlap is consistent with shared delays. It cannot identify their cause. The interval after ready includes handoff, scheduling and time up to the read timestamp.

Recompute these counts on one capture with the [same Python environment](README.md#measure-an-actual-host-handoff).

```sh
python3 tools/rover_lab/pipe_compare.py run/handoff --exe build/lease/pipe_capture --seconds 7200
python3 tools/rover_lab/pipe_gaps.py run/handoff run/gaps.json
python3 tools/rover_lab/pipe_gaps.py run/handoff run/gaps.json --verify
```

The original two-hour analysis SHA-256 is `f7f43694821388d9b6a21ed26162bd9dcef5ca0fa164e48629f131776df61b84`. New timing runs will differ.

## Engineering decision

Treat command freshness as an end-to-end property shared by the sender and device owners. Do not widen the lease to turn this result into a pass. Advancing the writer to 100 Hz still leaves misses, and a second process on this same host can encounter the same interruption. Require a separately reviewed endpoint inhibit on stale input, explicit reauthorization after failure and timestamped passive evidence from the actual sender and receiver. Check the real application workload, degraded communication and worst expected power and thermal state separately. Physical emergency stop and stopping tests remain independent requirements.

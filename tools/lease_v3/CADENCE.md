# Separating intent rate from local review rate

In earlier [host timing measurements](TIMING.md), the time between a writer finishing and a reader receiving its record mattered. This follow-up keeps the final 40 ms exclusive expiry, source validity and support validity separate. It tests whether more frequent local review of a still-current intent would help.

This is a dry-run clock experiment using one monotonic timebase and anonymous pipes on the same computer. A publisher thread synthesizes a new intent every 50 ms and a separate clearance sample every 20 ms. Both streams originate in the same process. A broker thread wakes 5 ms off phase, every 10 ms. It drains complete records, checks the synthetic packet, calculates an expiring review result and releases a diagnostic index and timing tuple to an independent receiver process. No operating system priority changes, real robot data, real commands, radio or network are used.

The clearance records are timing stand-ins for a local sensor. Their age cap is 100 ms. The intent has a 150 ms cap based on when it was generated. The simulated final endpoint refresh interval is **strictly less than 40 ms** from issue, with all times integer milliseconds. A repeated local review must preserve the sequence, value and expiry of the original intent. Its deadline is the minimum of source expiry, local coverage expiry, issue plus 40 ms and the end of the trial. More frequent review cannot make an old observation or request fresh.

* Compare forwarding only a newly observed intent, using every even local release slot (50 Hz), and using every local release slot (100 Hz). They share a measured 100 Hz handoff. Subsampling cannot establish timing for separate binaries with different system loads.
* Also score the same decisions at local ready time, before the second pipe. An arrival at or beyond the previous deadline is a miss even if that arrival remains individually fresh. Missing initial input has a separate deadline.
* Simulate an independent device for each cadence. The first expiry or rejection ends eligibility for the entire run. Never rearm. Later pairwise opportunities measure where gaps occur for diagnosis only. A timeout can only be observed on a call in this model. Physical enforcement requires independent hardware.
* Inject publisher, sensor, broker and receiver interruptions and a stop request in short tests. In clean measurement compare a sustained shared-machine run with the same modeled deadlines. Save individual release, observation, issue and receipt timestamps so every count can be replayed. Report all missed slots, first loss of eligibility, condensed gap episodes, large delays and host load limitations.

## Capture and audit

Configure [the native experiment](README.md#check-it). Use a POSIX host and set `B` to the build directory. For the checker put `ros2_ws/src/rover_replay` on `PYTHONPATH` and install NumPy. The native tool accepts a whole number of seconds in [1, 14400]. Give each capture a fresh output file. The tool writes its buffered measurements **after** sampling ends.

```sh
ctest --test-dir "$B" --output-on-failure
"$B/cadence" 2 reader > receiver-delay.csv
python tools/rover_lab/cadence_review.py receiver-delay.csv receiver-delay.json
python tools/rover_lab/cadence_review.py receiver-delay.csv receiver-delay.json --verify
python -m pytest -q tools/rover_lab/test_cadence_review.py
```

Use `clean`, `source`, `sensor`, `broker`, `reader`, `stop` or `invalid`. A source or sensor interruption suppresses its releases from 300 to 560 ms. Broker and reader stalls add an 85 ms sleep once at or after 300 ms. Stop or invalid records replace the generated intent starting at 300 ms. Long captures use `clean`. Use the native binary from the same build for each comparison. Rechecking one recording is deterministic. Repeating a live clock capture is not.

The first handshake is a preset fixture with a 130 ms first-input deadline from time zero. The publisher emits a local synthetic intent with a changing numeric value and calculates its checksum. At review the broker checks the record and deadline. Local support is simulated as a continuous, positive clearance sample until its own expiry. No sensing, arbitration of competing tasks, upstream radio, braking estimate or physical output occurs. The child process receives synthetic time and slot fields only and reconstructs the known fixture value internally. The pipes are anonymous, with nonblocking writes. There is no configurable transport endpoint.

The file contains ordered sections. Times are integral nanoseconds since a shared host origin, with −1 for a missing sample.

| Tag | Contents |
| --- | --- |
| R | Broker slot, child receipt |
| D | Location, cadence ID, accepted before failure, first failed slot, preceding deadline in ms, reason code |
| P | Publisher slot, generation time, ready time, intent and sensor bit mask, drop bit |
| G | Slot, wake, issue, ready, most recent publisher slot, intent slot and stamp, clearance slot and stamp, veto latch, drop bit |
| E | Version, seconds, scenario, publisher count, broker count |

Receipt and local decision sections each have three D records. IDs 0, 1 and 2 are forward only, 50 Hz and 100 Hz. Failure codes 0–4 mean active to the end, expired before considering this input, rejected input, veto and insufficient coverage to reach the end. A retained deadline in the diagnostic record describes the last accepted write, even when an explicit veto preempted it. A new authorization is never inferred.

The [checker](../rover_lab/cadence_review.py) reconstructs the original sample bindings, tests time ordering and recomputes all six endpoint summaries. For each successive pair it measures the smaller of the previous and current deadlines against the observed time. Exactly zero remaining time counts as late. It locates lateness by broker wake, input drain, local computation or child handoff. Overlapping late intervals count once in total duration. A veto can supersede these timing opportunities. The initial deadline, identical integer issue ticks, missing terminal window and explicit veto also affect the endpoint. Summing late opportunities is not a count of live system failures.

## Short fault trials

In the two-second Apple arm64 pilot, fresh 20 Hz forwarding lost eligibility on its second write. The local 50 and 100 Hz views stayed current to the end of the clean trial. Both withheld eligibility on each of the six interrupted trials. During a receiving process stall the local ready views both reached two seconds, while both receiving views expired. Neither stop nor invalid records allowed further renewals. Fault injection checks semantics and is too short for a reliability estimate.

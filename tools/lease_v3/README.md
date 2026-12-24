# Disconnected command record experiment

The 17-byte Drive example on the v2 branch cannot convey the generation time of an unseen delayed command. This proposal is deliberately incompatible. Neither codec is connected to a transport here. Keep the separate v2 expiry fix for evaluation on its own branch. A deployment would need an explicit migration, peer authorization, reboot persistence, clock qualification, endpoint limits and one approved writer.

## Trace

1. The local fixture admits one task, selected source and non-reused session with a bounded, locally stored permission and clock mapping. It issues an OFFER. Session IDs identify a run only in this fixture. A real receiver must prevent their reuse across boots.
2. The selected peer echoes the tuple in an ACK. The receiver checks the interval and sequence. It then requires a DRIVE generated strictly after acknowledgement, conservatively accounting for clock error. A wrong version, handshake, order or identity consumes the grant. Sequence wrap requires a fresh grant.
3. A HEARTBEAT advances sequence only. A structurally valid STOP or RELEASE, even reordered, consumes the grant. Denial of service and sender authentication are outside this record experiment. No message can open a grant.
4. The [Python policy](../../ros2_ws/src/rover_replay/rover_replay/guard.py) checks task permission, link, fresh local coverage, turn and translation clearance after selection. A separate virtual device expires by the earliest source deadline, coverage deadline or 40 ms writer timeout. Readback is an applied **model** request. A public audit report is ineligible as a write.
5. Recovery requires a new local grant, session, acknowledgment and fresh input. A veto has no automatic resume. The model contains no physical cutoff, brakes or load support.

## Proposed bytes

Network byte order, 44 bytes, single record, no stream framing. The peer and session bind the task and epoch in local state. The mapping turns sender milliseconds into receiver milliseconds by adding a signed offset with a qualified error up to 2 ms. A command expires at the earliest of the low end of the source interval plus TTL, permit end and clock validity end. The high end must be no later than receipt. All deadlines are exclusive.

| Offset | Field | Width |
|---|---|---|
| 0 | ASCII RV, version 3, kind 1–6 | 4 |
| 4 | Session | 8 |
| 12 | Sender boot, grant generation, sender sequence | 3 × 4 |
| 24 | Generation time in ms | 8 |
| 32 | TTL 1–150 ms | 2 |
| 34 | Signed forward mm/s and yaw mrad/s, zero for other kinds | 2 × 2 |
| 38 | Source 1–3, reserved zero | 2 |
| 40 | CRC-32 of first 40 bytes | 4 |

Golden NAV drive record with −650 mm/s, +120 mrad/s, stamp 12345 and TTL 120 ms

```text
52560303123456789abcdef0000001c8000000030000000400000000000030390078fd7600780200a4e5d7ac
```

At 20 drives and five heartbeats per second the payload alone is 1,100 B/s, or 11,000 bit/s at ten serial bits per byte. That consumes 19.1% of an illustrative 57,600 bit/s link before framing, telemetry, turnaround, retries and interference. The run does not establish modem capabilities or band compatibility.

## Check it

From the repository root, use a C++17 compiler, CMake and Python 3.10+.

```sh
cmake -S tools/lease_v3 -B /tmp/rover-lease -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/rover-lease
ctest --test-dir /tmp/rover-lease --output-on-failure
/tmp/rover-lease/lease_check --bench
```

CTest exercises native boundaries and 25,000 Python/native comparisons. The microbenchmark includes encoding, checksum, decoding and the window calculation. The codec header covers only these operations. The Python package owns the upstream grant, task and coverage policy.

## Endpoint model

[device.hpp](include/device.hpp) models a second, independent expiry check. The token is an internal, already authorized policy result on a common timebase. Only a new local generation can arm the endpoint. Its first input must arrive before the acknowledgment expires. Issue, source and output times stay bounded by the arming instant, local grant, original intent and 40 ms refresh limit. Repeated decisions for one source sequence must keep the original deadline and both requests. An expired or rejected decision consumes the generation. Observation and application both check expiry before considering a refresh.

The optional 32-bit millisecond counter adapter extends rollover relative to a qualified local origin. Sampling must be more frequent than half a wrap. A reverse or ambiguous increment latches an invalid time. Whole missed wraps, clock rate errors, reset persistence and simultaneous callers are outside the model. Readback is computed on access. An actual board would need independent servicing and physical instrumentation of stop and load behavior.

CTest includes the endpoint boundaries and 5,000 deterministic sequences of writes, reads, re-grants, clock faults and inhibitions. The Python and C++ implementations compare every readback, including state, demand, deadline and grant. This is a host reference for co-review with the embedded team. It does not contain an interrupt routine, actuator driver, transport binding or electrical cutoff.

## Optional legacy trace

The team v2 implementation lives on a separate history. Point CMake at the `rover_control` directory from the local receiver-expiry branch, revision `706ab9f`. This compiles the original command client, protocol, status and controller implementation into an offline test executable. It has no transport adapters.

```sh
cmake -S tools/lease_v3 -B build/link -DROVER_V2_ROOT=/absolute/path/to/rover_control
cmake --build build/link --parallel
ctest --test-dir build/link --output-on-failure
build/link/legacy_trace
```

The exercise splits client packets and telemetry into chunks from 1 to 64 bytes. It checks normalized values, mode changes, heartbeat-only expiry, fresh-mode requirements and release behavior. The final diagnostic delays the whole input before the receiver sees it. v2 has no sender timestamp. Clearing old receiver state cannot establish when a newly arrived request was created. Compare this with v3's explicit generation time. Never substitute v2 normalized fields for v3 SI-scaled fields. A successful core test does not validate the team's actual radio, GUI, ROS graph or physical outputs.

## Compare CPU timing

A shorter function can still wake too late. The [timing experiment](../rover_lab/native_timing.py) separates release, job duration and wall time between writes. On macOS or Linux, install pybind11 and the offline lab dependencies, then build in Release mode.

```sh
cmake -S tools/lease_v3 -B build/pulse -DROVER_TIMING=ON -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python3)" -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"
cmake --build build/pulse
export PYTHONPATH="$PWD/build/pulse:$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception:$PWD/tools/rover_lab:$PYTHONPATH"
python3 tools/rover_lab/native_timing.py run/pulse --seconds 30 --backend python \
  --models "$WEIGHTS/edge-center" --guard "$WEIGHTS/surface-net"
python3 tools/rover_lab/native_timing.py run/pulse --verify --ring
```

Three isolated processes exercise a newly encoded ACK and DRIVE, window checks, one endpoint write and its expiry on each slot. They share one clock origin with four other processes (marker detection, preview compression and recording, route planning, grasp screening). The Python and C++ variants use 20 ms periods with staged sleeps. A second C++ variant uses 10 ms. The C++ clock must fall within the enclosing Python samples. Calibration is repeated at the end. There is no scheduler tuning, busy wait, serial port, motor, task selection or plant. Shared routes use Python above. For the optional native backend build [terrain_native](../terrain_native), add its module to `PYTHONPATH` and use `--backend native`.

Each job is independent. The offline reviewer separately models an uninterrupted grant on the recorded clock with in-order hypothetical delays of 0, 2 and 5 ms. Later elapsed intervals are diagnostic only once a timeout trips. Omit `--ring` for packaged traces without preview pages. The verifier reconstructs timing statistics and modeled outcomes. It cannot establish machine provenance or absolute hardware limits. Compare language variants within the same timed trial. The earlier Python-only workload included additional task and plant work.

## Read a missed deadline

Run `python3 tools/rover_lab/lease_gaps.py run/pulse --output run/gaps.json` with the same Python path. It also accepts `paired_timing.py` receipts. It recomputes the archived measurements and the first modeled rejection. The report splits each missed 40 ms interval into the previous job, the gap between jobs, the next job and the assumed delivery delay. These are wall times. They include time while a process may have been descheduled. For example, if `expired_by_next_dispatch` is nonzero, shortening that next job alone cannot recover the corresponding deadline.

For each arm, the recorded starts and completions bound an extra constant delivery delay. With an unknown millisecond clock phase, a 39 ms interval always spans at most 39 ticks. A 39.1 ms interval can span 40. `guaranteed_gap_budget_ns` is 39 ms minus the worst next completion time measured from the previous start, before adding delivery. A negative number means the observed intervals already exceed the phase-independent bound. Check `issue_separation_ns` independently. Less than 1 ms can create duplicate issue ticks at another clock phase. Neither budget checks source lifetime, startup, final silence or physical stopping.

The overlap table intersects inclusive integer intervals from expiry through late arrival. Equality at expiry is one failing tick. Multiple overlapping misses in one writer are counted once at that tick. Coincidence can reveal a shared timing problem but cannot establish its cause. After the first rejected update all subsequent pairs are hypothetical. None of these measurements permits re-arming.

## Import a passive timing capture

Run `python3 tools/rover_lab/receipt_timing.py capture.txt --strict --output timing.json` on a disconnected log. This checks a single uninterrupted grant from arm time zero. It never issues a command. No motion, position, stop distance, controller authorization or device output can be inferred from the file. The small example below is a timing fixture. All rows use ASCII with a terminating newline.

```text
{"format":"receipt-v1","run":"example","epoch":1,"period_ms":20,"duration_ms":60,"first_by_ms":100,"clock":"common","rate_ppm":0}
S,0,0,100,40
S,1,20000000,20000100,60
S,2,40000000,40000100,80
R,0,1000000
R,1,21000000
R,2,41000000
E,3,3,0
```

* `S,slot,issued_ns,ready_ns,expires_ms` records the sender immediately before policy work and immediately before handoff. Preserve the actual exclusive deadline, including shorter limits from sensors or intent. Its ceiling is the issue tick plus 40 ms. Slot zero starts at arming. Do not renumber skipped slots. One sender, strictly ordered, no overlapping work.
* `R,slot,observed_ns` records each observation in receiver order, including repeats. The timestamp belongs at the boundary under test. Keep missing and reordered events visible. A timestamp after parsing measures a different interval from the start of a serial transfer.
* `E,sends,observations,brackets` ends the file. Counts protect against truncation. Keep the original report digest with the test notes. Counts and a digest cannot establish provenance.
* Use `common` only for one shared monotonic clock and origin. Otherwise use `bracketed` and supply at least two `T,device_ns,host_earliest_ns,host_latest_ns` records spanning every receiver observation. The simultaneous host time for the device stamp must lie inside the given bounds. Include quantization and latch uncertainty. `rate_ppm` bounds the instantaneous host/device rate ratio around one. Obtain this bound independently. Equal path delays are unnecessary. The [clock envelope](../../ros2_ws/src/rover_replay/rover_replay/brackets.py) intersects constraints from both directions. It will not extrapolate. Start a separate capture on any reset, grant or discontinuity.

Arming has its own exclusive initial deadline `first_by_ms`. For each observed slot the review takes the earliest of the preceding expiry, its own expiry and the end of the requested interval. A reception that could reach the limit is ambiguous. A reception whose entire possible interval reaches or exceeds the limit is a miss. The admitted count stops at the first problem. All subsequent rows are diagnostics. Receipt upper bounds include time in transit and any receiving work up to the timestamp. The first receipt starts the covered interval and the last expiry must reach the requested end. A strict pass additionally requires every scheduled slot to be sent and seen once, in order, with no uncertainty crossing a deadline. Without `--strict` the program still reports problems, returning success for a well-formed diagnosis.

## Measure an actual host handoff

`pipe_capture` is a standalone C++17 POSIX benchmark. It times the same local [record and endpoint exercise](include/trial.hpp) as `pulse.cpp`, then writes only an integer slot index to a nonblocking anonymous pipe. A separate thread timestamps each index after a complete read. Captures stay in memory until both threads finish. A full pipe loses an observation. No actuator, device file, network or process priority change is involved.

```sh
cmake -S tools/lease_v3 -B build/lease -DCMAKE_BUILD_TYPE=Release
cmake --build build/lease --target pipe_capture
build/lease/pipe_capture 20 20 staged clean > capture.txt
export PYTHONPATH="$PWD/ros2_ws/src/rover_replay:$PWD/tools/rover_lab"
python3 tools/rover_lab/receipt_timing.py capture.txt --strict
python3 tools/rover_lab/pipe_compare.py run/handoff --exe build/lease/pipe_capture --seconds 60
python3 tools/rover_lab/pipe_compare.py run/handoff --verify
```

Use the offline lab dependencies. Each comparison launches three separate native processes on the same origin for one long sleep per 20 ms release, staged sleeps at 20 ms, and staged sleeps at 10 ms. The CPU work per scheduled update is identical. The comparison records host latency only. The `--fault drop` and `--fault stall` cases respectively withhold the sixth index and delay observing it by at least 65 ms. Run each in a fresh directory. Expect each to fail the strict test. A single loss can still arrive inside the preceding deadline at 100 Hz.

The measured interval excludes sensor acquisition, actual policy, bus arbitration, endpoint actuation and physical stopping. Each entry exercises an independent fixture. The passive analysis tests whether one hypothetical continuous grant could have stayed current. No step writes a real command or measures the physical behavior of an endpoint.

[Observed timing](TIMING.md) compares controlled writer intervals with a two-hour disconnected receiver run. [Pipe gap attribution](../rover_lab/pipe_gaps.py) recomputes the audits and separates delay before issue, during the local job and after handoff preparation.

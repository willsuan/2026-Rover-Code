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

CTest exercises native boundaries and 25,000 Python/native comparisons. The microbenchmark includes encoding, checksum, decoding and the window calculation. The C++ header covers only these operations. Peer negotiation, task logic and device expiry are tested separately in the Python package.

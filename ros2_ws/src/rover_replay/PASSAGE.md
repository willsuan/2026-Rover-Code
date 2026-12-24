# Reviewing the whole approach

`Passage` is a passive evidence check. The inputs are one expected trip, a sequence of event receipts from an independent monitor and a separately established terminal observation. It produces a time-limited review result. It cannot drive or light a status indicator. It does not infer a collision from a camera image.

A final pose and a stopped vehicle cannot rule out an earlier mechanical event. For example, in [the synthetic post task](../../../experiments/post_approach/PROTOCOL.md) the right rear suspension in combined case 43 encountered one positive force sample 5,708 ms into the approach. The next 20 ms endpoint was clear. The camera later observed the post within 13 mm of its simulated axis, and the final velocity passed the rest check. The complete trip still failed.

## Event contract

The expected run, source, generation, clock epoch, start and stop, and target ID are bound before reading the event stream. Each sequential 20 ms report has two eleven-bit fields. Bit zero is the first 2 ms integration evaluation in the window at offset zero, bits 1–9 cover the succeeding samples, and bit 10 covers an additional independent endpoint solve at offset 20 ms. This last evaluation can share the nominal time of the next integration evaluation. A full mask is 2047.

One field records which evaluations took place. The other retains **every** adverse event until its receipt. The first positive bit latches the trip failure. A health failure, a missing bit, a gap, an out-of-order report or any change to the trip binding also blocks confirmation. Clock uncertainty applies at receipt and consumption. A receipt must arrive before its 40 ms expiry, and the final result expires no later than the terminal observation, its original stamp plus that same limit, or the last event report. No retry can clear a latch. A subsequent trip needs new independent authorization and identity.

This contract assumes the monitor correctly reports events. Only a simulator supplies that high-rate information here. On the physical vehicle, define a measured event with mechanical and controls owners, qualify its sensing bandwidth and calibration, inject known faults, and compare to an independent reference. Missing samples must remain unknown. An endpoint-only source cannot set all the coverage bits. Firmware, clock, source health, sensor blind spots and cable failures all need independent checks. This is distinct from stopping a robot before contact.

## Audit the original drives

After generating `run/posts` as described in the [approach protocol](../../../experiments/post_approach/PROTOCOL.md), run the following in the same environment.

```sh
python -m post_approach.closeout run/posts run/post-events.json
python -m post_approach.closeout run/posts run/post-events.json --verify
```

The offline audit constructs an idealized monitor from the same independent solver forces used by scoring. Threshold each non-tire sample at greater than 1 N. Assume a healthy observer, 1 ms clock uncertainty and 8 ms receipt latency. The end-of-drive image decision is preserved, including any refusal. A mechanical event can withhold an incorrect indication. A missed pose, incorrect ID or wrong measured clearance can still fail despite full event evidence. Keep the original incorrect indications in the published comparison. This post hoc audit tests propagation of an observed event. Physical detection and closed-loop prevention require separate validation.

# How many contacts can a 20 ms trace miss?

Evaluate the [paired terrain comparison](../terrain_forecast/RESULTS.md) with higher-rate contact measurements. Keep the simulator, scene, initial state, command profile, measurement noise and motor response unchanged. An extra forward solve could change the solver's numerical continuation. Read existing contacts after each 2 ms step and perform exactly the forward solve used by the original observer at each 20 ms endpoint.

Build the [sampler](../../tools/contact_sampling/README.md) and regenerate the original terrain data as described in [the comparison protocol](../terrain_forecast/PROTOCOL.md). Let `R` point at the data directory. These commands compare a native run with a second Python implementation, including the per-trace hashes of positions, peak forces and geometry IDs.

```sh
python -m contact_study.impact "$R/terrain" combined "$R/impact.json"
python -m contact_study.impact "$R/terrain" combined "$R/impact.json" --serial-reference --verify
```

The [scorer](impact.py) requires the same stereo observation, past motion and controls. It checks every previously exported endpoint contact flag, pose and tilt. Each trial starts at the corresponding integration snapshot and retains both velocity queues. It reports whether any request was reclassified and how long the first positive endpoint lagged a positive solver sample. Delays exclude fully missed events, which are counted separately.

The fine trace includes the original 20 ms measurement as well as the ten substeps in every tick. This makes its hit set a superset by design. It still cannot observe contact between integration evaluations or diagnose unmodeled mechanical failures.

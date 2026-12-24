# Choosing a measurable stopping point

[Matched stop results](RESULTS.md) · [Comparison protocol](PROTOCOL.md) · [Post geometry and imaging](../post_approach/PROTOCOL.md) · [Projection bounds](../clearance_study/README.md)

## Reproduction

Use the post approach environment with the [fixed-goal models](../corridor_study/README.md). Set `R` to the directory containing the learned predictors. The native ground projection and path sweep must both be importable. Preserve the installed versions and use one thread for BLAS and OpenCV.

```sh
parts="test combined offset changed"
python -m terminal_margin.archive "$R/mobility/adaptive" "$R/wheels" "$R/response-models" "$R/hazards-models" "$R/terminal" $parts
python -m terminal_margin.score "$R/terminal" "$R/terminal-results.json"
```

Repeat both commands with `--verify`. The collector works in resumable groups of four. Different conditions can run independently. For a throwaway check, choose a separate path, add `--seed 744629 --count 2 --chunk 1` to both archive runs and `--pilot` to both scoring runs. The scorer requires all four full partitions for qualification.

## What is replayed

* Each policy gets the same original exposure. Only sighted policies can use a qualified preflight post location. Each tracks its own selected path with the same measured motion process, actuator model, command limits, frozen height network and hybrid predictor.
* The extension replays from the initialized simulator, with the same stationary history, original commands and an additional 20 zero ticks. It checks complete prefix equality including every measured contact, orientation, body position, wheel load, rate and chassis twist. It never clears a queued motor command.
* Each stop is evaluated in its own observation window. Identical exposure noise draws pair the two wait lengths. Timestamps and actual poses belong to the window being tested. The longer wait cannot reuse the earlier camera decision. The classifier checks three fresh receipts and independent high-rate passage evidence. A high-rate detector here is a simulator capability.
* The scoring pass independently reconstructs the path, hold state, later motion, mechanical distance to the post, tilt and earlier contact, then measures the recorded observation against the scene. Camera processing is repeated by full archive verification. Receipt hashes cannot establish the physical validity of an untrusted recording.

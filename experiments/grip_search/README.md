# Additional measured grips after a low-obstacle warning

[Results](RESULTS.md) · [Study design](PROTOCOL.md) · [Height and learned vetoes](../low_obstacles/README.md) · [Capture contract](../grasp_revisit/README.md#compare-one-stored-observation)

A height veto can eliminate a useful grasp along with an unsafe one. This experiment asks whether another **observed** section of the same handle helps. The only trigger is a flagged, originally proposed transfer. All alternatives still need a verified surface in both images. The search cannot obtain extra images, change the identity decision, relax the previous clearance checks or request motion.

**Important counterexamples.** In development scene 75045003 the two views together have just six fused returns within the footprint of a 5.1 × 8.3 mm block. The height statistic is 2.76 against a 4.41 cutoff. The right pad hits the block. In 75045006, the normal proposal triggers the height warning. Another section avoids pad overlap but the head of the load contacts the 5.6 mm high block during placement. The older [landing filter](../grip_depth/placement.py) retained zero obstacle points there. Investigate both stages before interpreting a successful inspection.

## Review a capture locally

Use the earlier [trained models and calibrated thresholds](../low_obstacles/README.md). In its shell environment `out` contains the two ONNX bundles, `r` is the study directory, `m` the low-obstacle weights and `t` the full calibration result.

```sh
capture="$r/grip-example"
python -m grasp_revisit.recording fixture "$capture" --seed 41370018 --style clear --case near
python -m grip_search.review "$capture" "$out/head-net" "$out/surface-net" "$m" "$t" "$r/grip-example.json"
```

Append `--verify` to repeat each operation and check the output. On this fixture the parent was vetoed, and the coarser candidate passed. In the diagnostic, read `status` first. A positive veto triggers `sections`, the counts for all 50 nominal view and section pairs. A single physical reading may account for several requests. The decision table gives the measured offset, chosen image pixel, contact score and number of tested landing configurations. It omits executable poses. No unseen or stationary-table assumption is certified for use on a real object.

## Reproduce the experiment

```sh
b="$r/grip-search"
python -m grip_search.archive "$out/head-net" "$out/surface-net" "$m" "$t" "$b" stress0 stress1 solid small negative
python -m grip_search.score "$out/head-net" "$out/surface-net" "$m" "$t" "$b" "$r/grip-search.json"
python -m pytest -q experiments/grip_search
```

Use `--pilot` with separate output paths for 60 development examples. Both sizes require the **full** earlier calibration. Use `--verify` for a complete mechanical replay and independent recomputation of the comparison. The scorer traces decisions to their original samples, checks the separate physical outcome and delivery witness, and counts adverse events independently of the number of completed transfers. See [selection](choose.py), [physical trials](archive.py) and [paired analysis](score.py).

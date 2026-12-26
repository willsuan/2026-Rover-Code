# Recalibrate confidence from recent stereo measurements

A high score can still hide a bad range estimate when dust, moving shadows and sensor faults occur together. The [follow-up protocol](PROTOCOL.md) fixes a new set of sites for this problem after observing that failure in the [appearance comparison](../README.md). All four methods assess the same original disparity. They never alter pose, support or measured history.

The [new-site results](RESULTS.md) show a drop in error with a substantial loss of coverage and a separate gain failure.

## Reproduce

Use `a` from the [appearance walkthrough](../README.md) after its fitting command. Keep the same CPU thread limits and Python paths. Run from the repository root.

```bash
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/augmentation/confidence
python -m stereo_mapping.augmentation.confidence.study fit "$a"
python -m stereo_mapping.augmentation.confidence.study compare "$a"
```

The first command after the tests writes `confidence/correction.json` under the appearance output directory. It identifies the original frozen model, training intervals, paired sample digests and selection losses. The comparison requires that exact model and source identity. Each held site gets a score file and a separate timing file. The decision file identifies the six score files.

## What changes

[The evidence pass](history.py) keeps measured depth from at most three preceding stereo pairs. After each accepted left-image motion estimate, compose it with each earlier relative pose. Project each **original measured** depth independently into the requested right view. At supported rays record the projected weight, clipped disparity difference from the recurrent forecast and a binary agreement within 6% of that forecast, clamped to 0.35–1 pixel. No supporting view gives three zeros. A refusal clears all older evidence before the next interval.

Nine frame features summarize left-image brightness, contrast, high frequencies, temporal difference, projected coverage, track count, inlier fraction, reprojection error and mean frozen confidence. No model receives the condition name, true motion, renderer depth or current right exposure. The scorer uses the renderer surface only after all estimates are ready.

[Confidence fitting](calibrate.py) clips the frozen probability to [0.00001, 0.99999] before taking log odds for the three new models. The frozen control retains its original score. Platt scaling fits a logistic slope and intercept. The two residual models start with a zero correction to the log odds and learn a pixel-specific adjustment. Both have the same 43 inputs. The local control masks the 18 new features after normalization. The temporal variant sees all 43. The local features already include image comparisons with the last stereo pair.

The held gain perturbation multiplies the left readout by `1 + 0.42 cos(2π × clip_index / 7)`, followed by clipping and rounding. It preserves the blackout and leaves the right exposure unchanged. It is a simple diagnostic of mismatch between cameras. It does not simulate a measured exposure controller.

Coverage always uses the full requested canvas. Reliability scores concern **supported** rays. Errors at a fixed confidence pool the accepted rays within a site and condition. The calibration set includes the severe faults, so success on the same disturbance family cannot establish deployment reliability.

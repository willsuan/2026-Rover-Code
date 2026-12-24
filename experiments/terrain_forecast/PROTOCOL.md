# What does a stereo observation buy?

**Decision.** Compare the cost and value of adding a terrain preview to a fixed action-conditioned mobility model. The experiment asks both whether the path moves closer to the simulated reference and whether choosing among candidate controls improves. The observer is advisory only. No recording is connected to rover motion.

## Design

Use the [matched corpus](README.md#build) and [local adaptive dynamics](../rover_dynamics/PROTOCOL.md) trained separately. Freeze that same model for all branches. Only the synthetic fit and development groups may affect model choice. There is no adaptation from the actual future. Measure the same paths for the following contenders.

1. Unmodified motion forecast.
2. Linear correction using requests and motion only.
3. Linear correction with measured stereo height and support.
4. Recurrent correction using motion only.
5. Recurrent correction with stereo, ordinary loss.
6. Recurrent correction with stereo, ordinary and paired losses.

All neural and linear corrections train on the same groups. Compare linearly corrected and recurrent predictions to their corresponding camera-blind versions. Measure tail behavior and CPU cost. Keep the simpler model if the learned model does not improve the outcomes that matter.

## Open-loop comparison

For each drive, compute the two-second Euclidean translation error, absolute wrapped heading error, average displacement error over 20 time steps and the 95th percentiles of endpoint errors. Report errors on flat and raised surfaces separately, along with the balanced average of all three branches. Each branch has equal weight, regardless of contact or how far the rover progressed.

For the left and right branches, subtract their flat sibling's endpoint. Measure how accurately each forecast predicts that *change* in translation and rotation. A camera-blind method predicts the same path for each sibling and therefore zero change. A small error in the average path does not by itself demonstrate sensitivity to the observed scene.

## Decision comparison

In the ranking and combined splits the target is 1.2 m straight ahead with unchanged heading. Use all seven action profiles, in their original order. Score a candidate by its two-second distance to that target in metres plus 0.4 m/rad times its absolute wrapped heading error. On an exact tie prefer the index nearest the centre, then the lower index. A retained level plan is a useful fixed comparator.

For each branch, choose by predicted cost only. Measure the cost using its own independently simulated outcome. Report regret relative to the minimum measured cost in the same seven, the frequency of selecting that best plan and the frequency within 2 cm of it. Include a count of selections with non-tire contact. Cost weights are a research choice. This evaluation intentionally omits the obstacle veto, braking and mission policy needed for actual planning. A low-cost collision is still a collision.

## Uncertainty in the comparison

Use paired bootstrap resampling over independent groups, keeping all siblings and plans in each draw. Report two-sided percentile intervals on differences. Absolute errors under taller obstacles, degraded stereo and their combination are separate stress results. Do not treat the number of simulated branches as the number of independent samples. Do not discard a group for poor coverage or an unsuccessful obstacle crossing. A negative result under degraded observations matters even when the ordinary score improves.

A secondary decision check uses targets at y = ±0.15 and ±0.30 m with the same x and heading. Report these together after averaging over goals within each drive. The aim is to check choices where the straight initial command no longer has an inherent advantage. Neither their inclusion nor their values depend on measured performance. Report differences for the primary target and the four offsets separately.

## Frozen comparison

A separate development pilot (384 fitting and 96 development groups using seed 9223 and a smaller motion training set) tested ridge penalties from 10⁻⁷ to 0.003. Keep a common penalty of 10⁻⁶ on the mean-square objective. It gave a 0.06807 development score for stereo and 0.11063 for motion on that pilot. Use one common architecture with a 64-dimensional hidden state and 12 features per wheel. Fix training at 64 epochs, learning rate 0.003 with cosine decay, 96 groups per batch, reflection augmentation and seed 521. Select the minimum development score for each variant. The score is two-second position error in metres plus heading error in radians plus 0.25 times mean displacement error over the forecast. Keep the paired weight at 0.5 when enabled. All variants use the same motion model and splits.

Use the [generated data](README.md#build) with the numerical libraries restricted to one thread each and two PyTorch training threads as in the mobility experiment. Run with fresh directories.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=run/wheels
python -m terrain_forecast.train run/preview "$d/paired" --width 64 --channels 12 --epochs 64
python -m terrain_forecast.train run/preview "$d/ordinary" --width 64 --channels 12 --epochs 64 --paired 0
python -m terrain_forecast.train run/preview "$d/blind" --width 64 --channels 12 --epochs 64 --blind
python -m terrain_forecast.evaluate run/terrain run/preview "$d" "$d/score"
python -m terrain_forecast.evaluate run/terrain run/preview "$d" "$d/score" --verify
```

[Evaluation](evaluate.py) cross-checks lineage and training histories before [scoring](decisions.py). It records per-plan paths, observation availability, peak tilt references and selections. The shared archive preserves the ordering of each source split. Report intervals from 4,000 paired group draws with seed 2731. Individual intervals describe one contrast each, without a simultaneous multiple-testing correction. No result from the five evaluation partitions can change the panel.

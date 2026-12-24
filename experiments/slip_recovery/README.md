# Train on rare failures without using simulator labels at inference

[Results](RESULTS.md) · [Study design](PROTOCOL.md) · [Original training recipe](../ground_motion/README.md) · [Example failure](../../tools/rover_lab/floor_motion.md)

The question is whether spending the same camera budget on less common drives improves motion estimation. [Search](screen.py) ranks physics-only runs on the amount of commanded wheel travel lost and time with almost no translation. [Rendering](render.py) gives each training drive one appearance, reproduces the original measured controls and checks pose agreement to 1 μm in the simulated coordinates. [Dataset construction](dataset.py) verifies group assignments, checks matching physical histories, strips wheel rates and keeps pose labels separate.

[Training](fit.py) reuses the small [ground network](../ground_motion/train.py). For each of three initializations and each sensor choice, train on the original fit set plus either 512 random drives (`random`) or 512 low-progress drives (`hard`). Repeat the low-progress training with 70% ordinary and 30% upper-fifth minibatch mean loss (`tail`). Keep the detached scale objective unchanged. Use deterministic CPU execution, 48 epochs and a batch size of 96. Select by endpoint error before the final evaluation. The three-seed averages in [scoring](evaluate.py) average prediction errors. A deployed observer would use a single checkpoint.

## Reproduce

Use the [ground experiment environment](../ground_motion/README.md). Generate `run/ground-motion` partitions `fit0 fit1 fit2 fit3 dev` with the original generator first. With `PYTHONPATH` and the numerical thread limits set as in that experiment, from the repository root run

```sh
s=run/slip-search
v=run/slip-views
g=run/ground-motion
m=run/slip-models
r=run/slip-results
seed=490611
for p in train0 train1 train2 train3 dev cal test0 test1
do
  python -m rover_dynamics.episodes "$s/$p" compound 4096 --seed "$seed" || exit 1
  python -m slip_recovery.screen "$s" "$p" || exit 1
  seed=$((seed+1))
done
for p in train0 train1 train2 train3
do
  python -m slip_recovery.render "$s" "$v" "$p-random" "$p-hard" || exit 1
done
for p in dev cal
do
  python -m slip_recovery.render "$s" "$v" "$p-normal" "$p-bands" "$p-dust" "$p-soft" || exit 1
done
python -m slip_recovery.fit "$s" "$v" "$g" "$m" mono-random mono-hard mono-tail dual-random dual-hard dual-tail
python -m slip_recovery.evaluate "$s" "$v" "$g" "$m" "$r"
for p in test0 test1
do
  python -m slip_recovery.render "$s" "$v" "$p-normal" "$p-bands" "$p-dust" "$p-soft" "$p-gap" "$p-pitch" "$p-raised" "$p-blind" || exit 1
done
python -m slip_recovery.render "$s" "$v" ordinary
python -m slip_recovery.evaluate "$s" "$v" "$g" "$m" "$r" --score
python -m pytest -q experiments/slip_recovery
```

Use `--verify` on each command producing an artifact to repeat without overwriting. With a fresh output tree, pilot generation starts at 490811 and uses 12 episodes per cohort. Apply `--pilot` to all commands except the original `rover_dynamics.episodes` and pytest. The original ground training and development observations must also use pilot mode. Pilot bins are intentionally too small for a grouped 95% cutoff.

## Inspect the output

* `choice.json` identifies the selected new single model, all training and development identities and development scores, including prior estimators. The final scorer reconstructs the choice and [separate calibration](bounds.py) before comparing the held-out drives.
* `calibration.json` describes the fixed, pooled and per-drive maximum ratio cutoffs. The last cutoff uses the larger of the two 95% order statistics from control and low-progress trajectories. It is unavailable if either group has fewer than 19 observations. The calibration cohort uses a specific synthetic sampling design. Classifying a future physical trial as exchangeable would require new evidence.
* `results.json` lists the predeclared paired effect in metres, distributions, coverage counts and per-seed effects. Negative differences favor the first method. The resampling interval reflects variability across the observed physical drives. Initialization variability is reported separately.
* `errors.npz` stores each combination as `group_method`. Rows run through the listed appearances, then drives in cohort order and within-cohort selection order. The last dimension contains endpoint error, average position error, integrated scale and number of missing intervals. All distances are in metres. A method with no scale reports zero in that column and receives no uncertainty claim. The six wheel channels never enter this comparison.

The driver has no access to a vehicle. Interpret this as a comparison between estimation strategies in a limited simulator. Camera calibration, nonplanar ground, time alignment and evidence from the actual chassis remain independent questions.

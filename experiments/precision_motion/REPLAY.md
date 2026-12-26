# Rebuild the camera comparison

[Predeclared decisions](PROTOCOL.md) · [Scale, timing and glare design](UNCERTAINTY.md) · [Sensor and fit commands](README.md)

These are passive simulations with a nominal flat-ground projection. The code never sends commands. Save each run to an empty directory. Exact reruns may share that run's directory. A changed output fails verification.

## Lock the pose reader

Start in Bash with the paths and CPU settings in [the setup](README.md). Use the original training and development inputs. Before opening the evaluation split, repeat the captures and fits in fresh processes, confirm the selected recipe and write down the returned selection hash. Every candidate is scored again on the development data when the selection is read. The three physics pools should also regenerate exactly using `--verify` after each pool command.

```bash
set -e
python -m precision_motion.control "$p" "$c" "${tests[@]}" --verify
python -m precision_motion.capture "${args[@]}" train{0,1,2,3} dev cal extra-train{0,1,2,3} extra-dev extra-cal --verify
python -m precision_motion.train "${args[@]}" "$m" instant memory residual stacked hold coarse --verify
python -m precision_motion.select "${args[@]}" "$m" --verify
```

The [scale model](radius.py) has its own weights and training history. It receives no test labels and cannot change pose estimates. Fit its shape on training data, pick the epoch by development loss and set its multiplier on the disjoint calibration split. Use the same three splits for the elapsed-time and fixed controls. `calibration.json` lists the number of physical motions, rank and score of each group.

```bash
u="$r/precision-scale"
o="$r/precision-score"
a="$r/precision-streams"
g="$r/precision-stress"
t="$r/precision-times"
python -m precision_motion.uncertainty "${args[@]}" "$m" "$u"
python -m precision_motion.uncertainty "${args[@]}" "$m" "$u" --verify
```

## Join the test archive

Run the final camera capture step in the setup now if it has not yet run. Use the first command below to regenerate the entire held set. The paired endpoints are evaluated at the physical-motion level. `report.json` gives both the original counts and comparisons by view, `index.json` maps every presentation to its simulation, and `predictions.npz` contains all 26 pose trajectories, the selected weights, residual and prediction, support flags, radii and independent truth. The recurrent radius uses only the available prefix at each update.

```bash
python -m precision_motion.capture "${args[@]}" "${tests[@]}" --verify
for pass in first repeat
do
  flags=()
  if [ "$pass" = repeat ]; then flags=(--verify); fi
  python -m precision_motion.evaluate "${args[@]}" "$m" "$u" "$o" "${flags[@]}"
  python -m precision_motion.audit "${args[@]}" "$m" "$o" "$a" "${flags[@]}"
  python -m precision_motion.glare "${args[@]}" "$m" "$u" "$o" "$g" "${flags[@]}"
done
```

The audit accepts a subset of candidate names after `"$a"` to split long computations. Run all names before consolidating. The selected filter also checks streaming positions, proposal weights, bounded residuals, predicted offsets and radii during evaluation. The glare outcome is diagnostic only. Its input digests refer to the unaltered and perturbed synthetic images separately.

## Run both instrumented passes

Use the same environment and machine. Give each latency output a fresh path. A verification run reverses the order and requires identical position traces. Durations are measured again. The console reports the hash of the common position record.

```bash
python -m precision_motion.timing "${args[@]}" "$m" "$o" "$t.json" "$t-a.json"
python -m precision_motion.timing "${args[@]}" "$m" "$o" "$t.json" "$t-b.json" --verify
python -m precision_motion.verdict "$o" "$a" "$g" "$t.json" "$t-a.json" "$t-b.json" "$r/precision-verdict.json"
python -m precision_motion.verdict "$o" "$a" "$g" "$t.json" "$t-a.json" "$t-b.json" "$r/precision-verdict.json" --verify
```

The consolidation rechecks the comparisons against saved positions, all 22 stream records, the identities of both timed passes, and the glare subset. An affirmative result only recommends a follow-up simulated controller comparison. A mount limitation remains visible even when the accuracy and time criteria pass. No latency here includes live capture, transport, the optional uncertainty overlay or command handling.

For a small wiring check use isolated pilot inputs and add `--pilot` to the capture, fit, selection, uncertainty, evaluation, audit, glare and timing programs. The consolidator reads the pilot flag and always refuses to advance a pilot result.

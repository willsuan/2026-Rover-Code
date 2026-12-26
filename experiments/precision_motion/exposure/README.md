# Recovering motion through a moving light

[Precommitted comparison](PROTOCOL.md) · [Pixel checks](optics.py) · [Streaming estimator](tracker.py) · [Matched replays](replay.py)

This is an independent **synthetic replay** experiment. A strong learned motion estimator can still confidently follow a patch of glare. The question is whether changing the image evidence alone is enough to recover useful estimates. The underlying recurrent models and calibration geometry stay fixed. All inputs come from an original simulated vehicle and procedural camera. There is no field recording, command output or live controller in this package.

## How the reader works

The [development record](DEVELOPMENT.md) explains the choices. The tracker accepts launch up and stereo, then an issued-request block, gyro interval and optional scheduled stereo. It never sees the intervening images. Each step uses only current and earlier observations.

1. Check the two calibrated grayscale images separately. A flat or nearly all-clipped lens makes a pair unusable. Record the delivery, skip optical evidence and keep the most recent usable anchors for up to 1.2 s. An absent pair and an intervening time step get distinct status. Invalid shape, type, calibration, timing or inertial data abort the stream.
2. For a degraded image subtract a Gaussian mean of sigma 3 pixels. Divide by the smoothed RMS of that detail with a 3-count floor in quadrature. Scale by 15 and attenuate near very dark regions before adding the 125-count offset. When either endpoint of a direct match is affected, use normalized pixels on both sides. The cache owns its pixels, so a reused camera buffer cannot alter an earlier observation.
3. Estimate broad displacement by correlation. Compensate for reduced visible area in this search alone with up to 2.5× contrast gain. Refine against the temporary ground geometry using unboosted detail. Check a long match during clipping against a complete chain of five intervening short displacements. If all available estimates of that match miss the short path by over 100 mm, withdraw the long edge. Leave gaps alone. Pass surviving evidence to the unchanged [recurrent filter](../online.py).
4. Report the horizontal radius from the [frozen uncertainty model](../radius.py) and a second value multiplied by the scale measured on separate calibration drives. The tracker defaults to multiplier 1.0. A missing observation still yields a motion estimate and can have a large error.

The protocol's `always` control uses the original unweighted normalization with an 8-count floor. The stronger `uniform` control uses the selected dark-region weight, 3-count floor and blank rejection on every received pair. Neither uses a disagreement veto. The `sticky` control switches permanently to the concurrently running keyframe estimate when the same pixel checks first indicate degradation or unusable images.

## Reproduce from the repository root

Use the [offline environment](../../../OFFLINE.md) and build [the native ground interpolation module](../../../tools/ground_alignment/README.md). Its import path, `experiments`, `ros2_ws/src/perception` and `ros2_ws/src/rover_replay` must be on `PYTHONPATH`. The two released sets of weights are already in the repository. The commands below use Bash and one CPU worker. Choose a new local directory outside the checkout for `run`. The full simulation is much longer than the small tests.

```bash
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'import _ground_alignment'
python -m pytest -q experiments/precision_motion/exposure
run="${run:?set the local exposure experiment directory}"
seeds=(813101 813107 813121 813143 813157)
for seed in "${seeds[@]}"
do
  python -m rover_dynamics.episodes "$run/pool/$seed" compound 1024 --seed "$seed"
done
python -m precision_motion.exposure.replay "$run" dev
python -m precision_motion.exposure.replay "$run" cal a b c
python -m precision_motion.exposure.score "$run"
python -m precision_motion.exposure.timing "$run" "$run/timing.json"
```

The archived paths use two motions per block and include every scheduled exposure digest. A resumed run reads completed blocks and validates their input identities and checksums. To also regenerate the data, add `--verify` to the generation, replay and score commands. A timing run recomputes positions and radii independently on its matched subset, recording fresh latencies in a new output file. Use the same software, machine and compiled module for byte comparisons. Changed code or a different binary produces a different experiment identity.

## Inspect a trajectory

```bash
python -m precision_motion.exposure.example "$run" a 0 glare "$run/example.npz"
```

Select a block (`a`, `b` or `c`), row 0–95 and one of `clean`, `glare`, `sweep`, `veil`, `obstruction`, `blank` or `gap`. Each block has 32 low-progress drives, 32 uniform controls and 32 ordinary drives in that order. This export is retrospective, with reference poses included for scoring. Never pass an inspection archive into the estimator.

* `seconds` contains 51 timestamps from launch to five seconds. `received`, `processed` and `direct` are 26 stereo pairs each at `seconds[::2]`, in left/right order. Respect `present` and `usable` before drawing pixels. Unavailable pairs have zero-filled slots. The processed view is the input to broad matching. A direct match can additionally normalize a nominal endpoint if its counterpart was affected.
* `closure_m` is the smaller discrepancy from the short path across the available one-second matches, or −1 when the check was unavailable or unnecessary. Values above `veto_m` mark rejected long edges.
* `poses` follows `methods` and `truth` is the reference. Both start at `seconds[1]`. Coordinates are forward and left in metres and yaw in radians, relative to launch. `scale_m` contains the original and adapted recurrent radii in `diagnostics` order. `adaptive_radius_m` includes the new calibration multiplier.
* `state` includes launch and uses the `states` labels. `reason` starts at the first estimate and uses the `reasons` labels. Each `quality` field is the larger per-lens fraction of near-rail pixels or extreme-brightness cells in the diagnostic region. None of those fields indicates a successful maneuver.

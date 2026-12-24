# Recover horizontal position after a camera outage

[Saved recording](../../../tools/rover_lab/gap_review.md) · [Results](RESULTS.md) · [Displacement test](PROTOCOL.md) · [Driving test](DRIVING.md) · [Wider search](WIDE.md) · [Competing matches](COMPETING.md) · [Timing](ACCELERATION.md)

Start with [one recorded drive](../../../tools/rover_lab/gap_review.md) for a self-contained example. The review uses the numeric camera profiles in the repository. The full experiment below trains, evaluates and replays the model independently. Use a new folder outside the checkout, Python 3.11 and the [full offline build](../../../tools/offline/README.md). Include the native extension directories on `PYTHONPATH`, along with `experiments`, `ros2_ws/src/perception` and `ros2_ws/src/rover_replay`. Use the same versions for an exact repeat. Each subcommand runs in its own process.

## Learn how much of a measured shift to use

The data generator simulates both endpoint images on one physical trajectory. It stores the unobserved displacement separately. The [prefix reader](prefix.py) accepts commands, gyro, initial up, two images and sample indices. It cannot see the true endpoint. For a bounded outage the [online observer](observer.py) forms the same query after the second exposure. The estimate is a one-time adjustment in position, rotated into the launch frame. It does not change any previous velocity estimate, integrate a correction twice or replace a missing image.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=run
d="$r/reacquire-data"
c="$r/reacquire-cache"
m="$r/reacquire-models"
e="$r/reacquire-results"
python -m visual_motion.reacquire.data "$d" fit dev
python -m visual_motion.reacquire.cache "$d" "$c" fit dev
python -m visual_motion.reacquire.train "$d" "$c" "$m"
python -m visual_motion.reacquire.bundle "$m" experiments/visual_motion/reacquire/camera-gap-1.json --verify
python -m visual_motion.reacquire.data "$d" test dust bands soft mount blank short long
python -m visual_motion.reacquire.cache "$d" "$c" test dust bands soft mount blank short long
python -m visual_motion.reacquire.evaluate "$d" "$c" "$m" "$e"
python -m visual_motion.reacquire.wide_replay "$d" "$c" "$m" "$e" "$r/reacquire-wide.json"
```

The [features](features.py) include support, contrast, agreement, peak strengths, alternative peaks and position shifts. The second feature set adds motion context. The [spectral matcher](spectrum.py) suppresses large periodic modes. [Alternative projection](alignment.py) estimates a temporary plane from a pair of stereo alignments. This is a per-query hypothesis. It never writes a new calibration. The [network](model.py) can attenuate the shift but cannot point it in a different direction.

## Evaluate rare errors independently

These commands reproduce the screening of 8,192 physical motions, the selected and random groups, and then the further paired texture experiment. Retain the same prefix for the two pool directories and stress reports. In the first step the final directory is `wide-pool/0` or `wide-pool/1`. Seed choice and the sample count are checked.

```sh
python -m rover_dynamics.episodes "$r/wide-pool/0" compound 4096 --seed 627431
python -m rover_dynamics.episodes "$r/wide-pool/1" compound 4096 --seed 627443
for i in 0 1
do
  python -m visual_motion.reacquire.stress "$r/wide-pool" "$i" "$m" "$r/wide-$i.json"
done
python -m visual_motion.reacquire.compare_wide "$r/wide" "$m" "$r/wide-score.json"
for i in 0 1
do
  python -m visual_motion.reacquire.periodic "$m" "$r/periodic" "$i"
done
python -m visual_motion.reacquire.competing_score "$r/wide" "$r/periodic" "$m" "$r/periodic.json"
```

## Check the cost

Use the [ground registration extension](../../../tools/ground_alignment/README.md) built from this version for the last three commands. The audit includes the development regression in addition to all 4,608 held-out observations. Its recorded native file identity depends on the build. The portable reference is available without that extension.

```sh
python -m visual_motion.reacquire.timing "$d" "$m" "$r/reacquire-serial.json" "$r/reacquire-ms-1.json"
python -m visual_motion.reacquire.timing "$d" "$m" "$r/reacquire-serial.json" "$r/reacquire-ms-2.json" --verify
python -m visual_motion.reacquire.fast_audit "$d" "$r/return-audit.json"
python -m visual_motion.reacquire.fast_timing "$d" "$r/return-checks.json" "$r/return-time-1.json"
python -m visual_motion.reacquire.fast_timing "$d" "$r/return-checks.json" "$r/return-time-2.json" --verify
```

The timing runs save observations independently of durations. Repeating a timing with `--verify` requires identical observations and a new filename for the fresh timing. A completed audit can still report a disagreement. Inspect `equivalent` and every item under `differences`.

## Test steering, including an independent control

[Arrival counts, paired changes and contact investigation](ARRIVALS.md)

Keep the base [raw stereo survey](../../stereo_height/README.md) and [single-depth survey](../../single_survey/README.md) model directories. These runs use the tuned geometric departure survey and the identified response. Only the correction method and the time of its release vary across arms. The wide and vetoed matches are excluded. Each arm has a distinct directory and can run separately. The original baseline also reruns the earlier controller to check the harness. The [extra geometric control](FOLLOWUP.md) does not change the primary comparison.

```sh
h="$r/height-models"
s="$r/survey-models"
a="$r/reacquire-drives"
python -m visual_motion.reacquire.drive "$h" "$s" "$m" "$a" prior spectral guarded selected late
python -m visual_motion.reacquire.score "$h" "$s" "$m" "$a" "$r/reacquire-drive.json"
python -m visual_motion.reacquire.projected "$h" "$s" "$m" "$a"
python -m visual_motion.reacquire.score_projected "$h" "$s" "$m" "$a" "$r/reacquire-drive.json" "$r/reacquire-projected.json"
python -m pytest -q experiments/visual_motion/reacquire tools/rover_lab/test_gap_review.py
```

For all non-timing calculations append `--verify` to regenerate and compare against saved bytes. The pinned camera export already uses this option. Distinct physics populations and fresh optics are identified by their generator settings. Keep baseline archives immutable. Any change to the experiment, numerical stack or image calibration warrants a separate directory and a fresh comparison.

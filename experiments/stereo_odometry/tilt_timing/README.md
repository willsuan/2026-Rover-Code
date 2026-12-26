# Why horizontal accuracy can hide height drift

[Protocol](PROTOCOL.md) · [Clock and pitch](METHODS.md) · [History failure and drift alternatives](DRIFT.md) · [Frozen decisions](SELECTION.md) · [Results](RESULTS.md) · [All evaluation cases](comparisons.csv)

A small pitch error can persist for hundreds of metres, moving a camera trajectory uphill or downhill in the estimate. An inclinometer provides an independent gravity observation, but travel and vibration can disturb that observation. This experiment tests the effective timing of the tilt measurements, a constant calibration, a recent history carried by visual rotations and several separate drift observers. The unchanged [Steady observer](../sky/estimator.py) remains the reference. All methods use the same [distance correction](../path_fit/SELECTION.md). The [new camera-only bearing](../distant/README.md) appears in a second, separate comparison.

## What each observer can use

The public estimator interface takes an exposure timestamp, an accepted camera motion and a batch of already delivered sun or tilt unit vectors with measurement timestamps. A missing camera step breaks the visual chain. A nonmonotonic stream aborts. The clock candidate transports a physically earlier observation forward with a short camera rotation history. If the inferred physical timestamp would be later, it queues the event and waits for that time. An originally stale arrival stays stale. A missing tilt never becomes a zero-angle measurement.

The measured launch and the astronomical sun model are fixed across direction scenarios. At each exposure Steady first processes camera turns and observations. Its updated orientation applies only to future displacements. The [history and calibration reader](observer.py) may compose an additional small rotation on the right of this orientation. Applying the current correction and cancelling the preceding one on consecutive camera increments preserves each delivered local translation. A constant pitch is used only when the reference has accepted tilt within five seconds. For the histories transport readings into a shared local frame, reject strong disagreement and iterate a normalized robust directional average four times. Weight each reading by the reciprocal of one plus its squared chord disagreement in units of four degrees. Blend the correction by total weight divided by total weight plus twelve and cap the history adjustment at 3°.

The [drift reader](drift.py) keeps an independent gravity estimate, with either a separate earlier tilt-only filter or a camera-frame pitch drift model. Let `g` be gravity in camera coordinates, `b` the small rotation rate per metre, `d` the observed travel, `x` the camera right axis and `R` the next camera turn. Predict `Rᵀ exp(−x b d) g`, normalize and propagate the tangent covariance. Compare a measured unit direction to the prediction on its tangent plane. This observer does not estimate heading. Only a minimal gravity alignment can affect Steady's orientation. Applied corrections do not edit earlier positions.

## Reproduce

Run `python experiments/stereo_odometry/tilt_timing/check.py` with standard Python to check the public table. It verifies the previous Scalar controls, sensor accounting, missing-tilt equality and horizontal, vertical and spatial error identities. The underlying sensor replay requires the private inputs.

Use the same one-worker Python and native environment as [the bearing study](../distant/README.md#reproduce-locally) and [the earlier direction experiment](../direction_faults/README.md). The prior sealed camera and direction outputs must match. Run from the repository root. The archives and private directories remain local.

```bash
set -e
root="${root:?set the local Devon archive directory}"
prior="${prior:?set the exposure observations directory}"
bearings="${bearings:?set the distant bearing output directory}"
archive="${archive:?set the direction_faults output directory}"
work="${work:?set a new private directory}"
s=stereo_odometry.tilt_timing
python -m pytest -q experiments/stereo_odometry/tilt_timing
tilt_receipt() {
  python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"
}
python -m "$s.clocks" "$root" "$prior" "$work"
python -m "$s.clocks" "$root" "$prior" "$work" --verify
clock="$(tilt_receipt "$work/clock.json")"
python -m "$s.calibration" "$root" "$prior" "$work" --clock "$clock"
python -m "$s.calibration" "$root" "$prior" "$work" --clock "$clock" --verify
fit="$(tilt_receipt "$work/calibration.json")"
python -m "$s.validation" "$root" "$prior" "$work" --calibration "$fit"
python -m "$s.validation" "$root" "$prior" "$work" --calibration "$fit" --verify
selection="$(tilt_receipt "$work/drift.json")"
choice="$(tilt_receipt "$bearings/choice.json")"
control="$(tilt_receipt "$archive/manifest.json")"
for verify in '' --verify
do
  python -m "$s.study" "$root" "$prior" "$bearings" "$archive" "$work" \
    --choice "$choice" --control-key "$control" --selection "$selection" $verify
done
key="$(tilt_receipt "$work/manifest.json")"
table=experiments/stereo_odometry/tilt_timing/comparisons.csv
python -m "$s.score" "$root" "$work" "$work/table.csv" --expected "$key"
python -m "$s.score" "$root" "$work" "$table" --expected "$key" --verify
python -m "$s.bench" "$root" "$prior" "$bearings" "$work" "$work/latency.json" --expected "$key"
```

Both calibration stages use only the original development sections. The survey reader for 12 and 20 runs in a separate scoring command after checking every forecast identity. The previous Scalar control for all matching direction cases must reproduce the exact earlier positions and update counts. The missing-angle and missing-tilt cases test every alternative against the corresponding frozen control. Only the aggregates are public. Keep camera archives, positions, per-frame events, individual motions and sensor logs private.

The table uses metres for position and height, degrees for bearings and millimetres for chord errors. A signed `end_z_m` is the estimated height minus the reference. The `p95_z_m` column uses absolute height error. The `rms_xyz_m` column includes all three components. `stale` counts original expired arrivals separately from `unsupported` samples outside the timing history. `used`, `rejected` and `downweighted` describe the Steady path, with additional counts for independent gravity observers.

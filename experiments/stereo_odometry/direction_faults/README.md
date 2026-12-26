# Direction sensors under simultaneous disturbances

[Protocol](PROTOCOL.md) · [Results](RESULTS.md) · [Paired measurements](comparisons.csv) · [Original filter](../sky/SELECTION.md)

A dedicated sun sensor and inclinometer supply independent direction measurements on the [University of Toronto Devon Island traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). These recordings come from a pushcart. The exposure and direction interventions are controlled changes to those observations. They do not measure how often a fault happens. The starting camera orientation is held fixed. It uses the original measured launch reference, so this experiment does not test acquiring that reference during a fault.

### What is compared

Each of the two previously studied sections contributes four image conditions. The original recording, shared glare, unequal exposure and veil use the [same camera histories](../exposure_transfer/README.md) as before. For each, compare the camera at factory calibration, the fixed distance multiplier, the learned scale-only Response and the [chosen angular model](../path_fit/SELECTION.md). The last one is Joint, called Learned here. All retain identical clocks and accepted interval identities.

Replay each of these through three direction readers under nine cases. Vision receives camera motion alone. Anchored uses the older inclination and sun method. Steady is the [fixed direction observer](../sky/estimator.py). Each reader starts from the same measured launch orientation. The direction algorithms have no survey position, correction label or unmodified twin. Their translations must equal the camera input exactly.

[The delivery code](arrivals.py) calls the existing observers. For the earlier interventions it uses their original replay function. Delayed messages keep their source timestamp. Each sensor queue preserves arrival order and delivers to the first available camera step. An already expired sample cannot revise an earlier orientation. Scheduled clean delivery must produce byte-identical forecasts to the original implementation.

Before any direction scoring, the [recorder](study.py) verifies the frozen camera fit and camera-only forecasts, requires equal direction inputs across camera conditions and checks the unaltered camera and clean direction outputs against the earlier reduced reader. It also checks the same direct Vision result across all direction faults. The blind control with no angle readings uses all original observers and the independent [rounded-matrix comparison](../sky/CONTROL.md).

## Reproduce

Use the previous [camera geometry setup](../path_fit/README.md#reproduce) in the same one-worker numerical environment, including both camera manifests. Set `root` to the local authorized archives, `prior` to the exposure observations, `reduced` to the reduced Trails records used by that experiment, `work` to the path fit and prediction directory, `fit` to its exact fit SHA-256 and `out` to a new private output directory. The original archived direction traces for 12 and 20 are an optional extra check. Supply their development directory with `--archive` when available. No additional traverse sections are required.

```bash
set -e
root="${root:?set the local archive directory}"
prior="${prior:?set the earlier exposure observations}"
reduced="${reduced:?set the reduced Trails records}"
work="${work:?set the path fit directory}"
fit="${fit:?set the previous fit SHA-256}"
out="${out:?set a private destination}"
python -m pytest -q experiments/stereo_odometry/direction_faults
python -m stereo_odometry.direction_faults.study "$root" "$prior" "$reduced" "$work" "$out" --expected "$fit"
manifest="$(python -c 'from hashlib import sha256
from pathlib import Path
import sys
print(sha256(Path(sys.argv[1]).read_bytes()).hexdigest())' "$out/manifest.json")"
s=stereo_odometry.direction_faults.score
python -m "$s" "$root" "$out" --expected "$manifest"
python -m "$s" "$root" "$out" --expected "$manifest" --out experiments/stereo_odometry/direction_faults/comparisons.csv --verify
python -m stereo_odometry.direction_faults.bench "$root" "$prior" "$reduced" "$work" "$out" "$out/latency.json" --expected "$manifest"
```

For an independent replay of all forecast files, repeat the study command with `--verify` and the same archive flag used in the first pass. Capture resumes from complete cases and refuses conflicts. The separate scoring command verifies every forecast before opening survey references. For a fresh table, supply a different `--out` path and omit the final `--verify`. All images, sensor histories and individual predictions stay private.

In the table, `available` counts direction readings delivered to that condition, including stale readings. A camera-only reader ignores them. `expired` counts stale readings rejected by Steady. The older reader reports its combined stale count in `old_both`. A zero update count can mean no messages, expiry, geometric rejection or a reader without that direction input. Use the adjacent counts to distinguish them. The field `missing_vectors_peak_um` shows the maximum numerical distance in micrometres between direct Vision and the blind rotation round trip. Empty cells mean that control does not apply.

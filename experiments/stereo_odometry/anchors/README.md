# Register a local track to delayed positions

[Results](RESULTS.md) · [Test design](PROTOCOL.md) · [Correction selected on route 22](SELECTION.md) · [Stereo input](../window/README.md)

An additive translation can place the latest observation on a map. It leaves the direction of subsequent motion unchanged. The [recursive estimator](alignment.py) also adjusts the heading and scale used to map subsequent displacement. Its state holds horizontal position, heading correction and log scale at the last accepted capture. Process variance grows with elapsed time and distance. A large residual compared with predicted uncertainty reduces the gain or rejects the fix. Its covariances and limits are experimental assumptions. This is an offline position comparison. Keep local velocities and motion control independent of the map corrections.

## Use a measured local trajectory

[The stream](stream.py) accepts monotonically indexed observations of one point in a local horizontal plane. Supply horizontal coordinates in metres and times in integer **microseconds** on the same clock. The initial axes and rotation into the map must be determined independently. Each fix refers to the same physical point at its capture time. Convert a receiver position to the camera center or other chosen reference at that time using a measured lever arm and orientation. Never set the lever arm to zero just because its value is unknown.

```python
from stereo_odometry.anchors.stream import Point, Register, Source

source = Source(epoch=1, frame="left_optical_center", datum="site_enu", receiver="base_01")
track = Register("recursive", source, start_us=0)
track.push(1, 100_000, 0.05 + 0.001j)
fix = Point(source, 1, 100_000, 187_000, 0.055, 0.002, 0.08)
reading = track.push(2, 200_000, 0.10 + 0.002j, (fix,))
print(reading.estimated, reading.reasons, reading.displaced_m)
```

The real component is east and the imaginary component is north after horizontal frame conversion. The example assumes a measured starting position of zero. Pass an independent `target` and `sigma_m` for another measured origin. Feed only fixes that have arrived, ordered by receipt. Unknown source, out-of-order, future, expired, invalid-scale or unmatched captures cannot replace a good fix. The filter retains up to six seconds and 1,024 local samples. It requires exact index and capture time and rejects 2 s transport delay or longer. A broken local track terminates that reader. Do not bridge it by resetting the index and keeping the old transform.

## Reproduce the controlled experiment

Use the public data attribution and directory layout from [the five-frame comparison](../window/README.md). First create the original-measurement rolling stereo traces on 22, 20 and 12. Set `d` to the research data directory and `r` to the run directory containing `window-input`. Keep the unaltered filenames shown below. Starting from the checkout with the offline Python paths set, run

```sh
set -e
a="$r/anchor-v2"
for i in 22 20 12
do
  python -m stereo_odometry.anchors.present "$d" "$i" "$r/window-input" \
    "$r/window-$i-4-0.1-6-original.json" "$a"
  python -m stereo_odometry.anchors.trials "$a" "$i"
  python -m stereo_odometry.anchors.score "$a" "$i"
  python -m stereo_odometry.anchors.outage "$a" "$i"
done
python -m pytest -q experiments/stereo_odometry/anchors
```

[Presentation](present.py) separates permitted anchors and other positions. [Trials](trials.py) makes the messages and seals the trajectories using only the former. [Scoring](score.py) and the [outage check](outage.py) validate the histories before using the remaining positions. Repeat each command with `--verify` to compare its bytes. Keep the two phases separate when adapting these tests. In particular, do not use the designated anchors again as held-out position targets. A repeated simulated presentation is still the same recorded path.

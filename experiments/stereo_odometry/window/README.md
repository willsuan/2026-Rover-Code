# Rolling stereo odometry

[Protocol](PROTOCOL.md) · [Frozen choice](DECISION.md) · [Performance checks](PERFORMANCE.md) · [Position fixes](../anchors/RESULTS.md) · [Recording reader](../../../tools/rover_lab/window_review.md)

The four-increment adjustment improved horizontal terminal error on both reserved [Devon Island traverses](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). Local accuracy regressed slightly on section 12. Keep the original reference under the predeclared decision rule. These are 512 × 384 research cart recordings. The results do not establish CU rover performance.

| Section | Distance | 10 m chord error, median (mm) | 95th percentile (mm) | Horizontal terminal error (m) |
| --- | ---: | ---: | ---: | ---: |
| 20 | 290.63 m | 74.60 → 73.69 | 117.45 → 116.67 | 17.25 → 10.70 |
| 12 | 557.10 m | 49.175 → 49.249 | 84.83 → 85.06 | 99.335 → 56.907 |

The arrows compare the pair estimator with the frozen rolling readout. No covered intervals were lost on either reserved section. In two paired runs of 320 updates on a busy laptop, the matching and native solver optimizations reduced median time from 132.98 to 97.96 ms and 132.18 to 97.90 ms. Both runs improved all 20 clip times. Respectively 146 and 138 updates still took at least 100 ms. This does not establish a 10 Hz deadline.

## Reproduce the chosen comparison

With the offline environment ready and `experiments` on the import path, set `d` to the dataset root and `r` to a writable results directory. Sections 22, 21 and 8 were used for development. Keep 20 and 12 separate.

```bash
set -e
for i in 22 21 8 20 12
do
  python -m stereo_odometry.window.capture "$d" "$i" "$r/window-input" "$r/window-elapsed-$i.json"
  out="$r/window-$i-4-0.1-6-original.json"
  python -m stereo_odometry.window.replay "$d" "$i" "$r/window-input" "$out" "$r/window-time-$i-4-0.1-6-original.json" 4 --ratio 0.1 --iterations 6 --measurement original
  python -m stereo_odometry.window.score "$d" "$i" "$r/window-input" "$out" "$r/window-score-$i-4-0.1-6-original.json"
done
```

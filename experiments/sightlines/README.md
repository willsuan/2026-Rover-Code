# How much would moving the camera help?

Test a **design limit** after a completed simulated transfer. How much ink on a missing 36 mm reference would still be behind the load or a barrier if the optical center could move anywhere in a horizontal disk? The scene stays frozen. Simulated detection, physical visibility and the final placement decision are three different measurements.

[Question and criteria](PROTOCOL.md) · [Findings](RESULTS.md) · [Original paired trials](../witness_layout/README.md) · [Solver](shadow.py)

## Try the solver

Run at the repository root with the same CPython 3.11 environment as [the original study](../active_grasp/requirements.txt). The compact archive contains all 46 settled placements with missing detections. It includes the actual poses of the tool boxes and barriers. Those values exist for scoring only.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q experiments/sightlines
d=experiments/sightlines/data
r="$(mktemp -d)"
python -m sightlines.limit "$d/geometry.json" "$r/limits.json"
python -m sightlines.bench "$r/timing.json"
```

Inspect one optical opportunity with the Python API. Distances are millimetres and the result is a fraction of black print area. The optimizer returns camera motion in the original table axes. A zero distance here indicates a fixed lens, regardless of the tool's endpoint error.

```python
import json
from pathlib import Path
from sightlines.shadow import Sight

records = json.loads(Path("experiments/sightlines/data/geometry.json").read_bytes())
row = next(r for r in records["items"] if r["part"] == "matched" and r["index"] == 122)
for check in row["tests"]:
    m = Sight.build(row["boxes"], check["camera"], check["corners"], check["code"])
    print(check["eye"], m.fixed(), m.optimize(200))
```

## How it works

1. Clip each of the three rigid tool boxes and the barrier at the higher of the printed plane and table surface. Keep each surviving corner and edge crossing. A camera must be above the entire foreground.
2. Let `c` be the camera center, `h` the print height and `x` a retained vertex. Its projection onto the print plane has horizontal coordinates `x.xy + (h − x.z) / (c.z − x.z) × (c.xy − x.xy)`. At fixed height this is affine in horizontal camera shift. Positive perspective depths make the projected shadow a convex hull of the projected vertices.
3. Clip each hull to the 36 mm square. Combine up to four shadows by inclusion and exclusion. Subtract the white cells from each intersection area. This counts every hidden part of the black print once. It does not assume that a pixel center shares the visibility of an entire 6 mm cell.
4. For a rectangular set of camera positions, intersect the shadows of a **single solid** at its four corners. A point in this intersection stays covered throughout the rectangle. To see why, take a fixed printed point and two eye positions. Their rays hit the same convex solid at positive fractions `t₁` and `t₂` along the segments from the printed point. For a camera interpolated with weights `α` and `1 − α`, combine the hit points with weights proportional to `α / t₁` and `(1 − α) / t₂`. This yields another hit on the interpolated ray. Apply twice for the four corners. Points already in the solid at the print plane stay in its closed shadow. Tangencies on polygon boundaries have zero area.
5. Union the guaranteed regions of the individual solids, then compute covered ink. This is a lower estimate of unavoidable overlap throughout the rectangle. Intersecting the **union** of shadows at the corners instead could incorrectly join different blockers.
6. Start with the bounding square of the disk. Sample feasible candidates, including zero, 16 directions and the original depth proposal when available. Keep the best observed area as an upper estimate. Consider tiles in increasing order of their lower estimate. Discard empty tiles, trim each rectangle against the disk's coordinate extrema, and subdivide potential improvements into four. Candidate points are projected back onto the disk. Seed 200 mm with the best 50 mm result.
7. Keep the earlier [whole-cell guarantees](../witness_layout/OCCLUSION.md) as additional lower bounds. Apply lower bounds from a larger disk to smaller disks. Save the gap, probe count, tiles and best displacement even if the numerical budget runs out.

The code uses double precision with a small outward allowance for roundoff. It is a numerical geometry study with independent checks, without formal interval arithmetic. An independent [slab test](limit.py) samples 32 × 32 evenly spaced points in each black cell at each returned pose. These samples check the projection and area calculation. They cannot independently prove the continuous optimum. Unit tests also check overlapping blockers, white holes, nearly flat contacts, invalid inputs, axis changes and interior queries in bounded tiles.

## Reproduce the exposures

Regenerate the full [paired placement study](../witness_layout/README.md) including its `occlusion.json`. Set `LAYOUT_STUDY` to that output directory. Use a fresh directory for a new run, or compare the archived files below without overwriting them. Exact hashes require the reference numerical environment.

```sh
d=experiments/sightlines/data
python -m sightlines.scenes "$LAYOUT_STUDY" "$d/geometry.json" --verify
python -m sightlines.limit "$d/geometry.json" "$d/limits.json" --verify
python -m sightlines.decode "$LAYOUT_STUDY" "$d/limits.json" "$d/decode.json" --verify
(cd "$d" && shasum -a 256 -c SHA256SUMS)
```

The [snapshot reader](scenes.py) checks the source archive identities, exact planner, transfer, witness, timestamps and truth. It also repeats every original cell certificate. The [extra exposure replay](decode.py) checks the two archived extra readings before adding a third with the original noise draw. It keeps the chosen camera and requested mark fixed. The direction search is allowed access to evaluator-only truth, which makes this an optimistic design calculation. None of the counterfactual exposures change a command, registration or score.

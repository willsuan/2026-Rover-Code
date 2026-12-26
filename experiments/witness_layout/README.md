# Choose where to put two surveyed marks

The receiving camera can lose an otherwise useful calibration check when the load covers a base marker. This offline design study moves the same two 36 mm squares. It keeps the two lenses, eight plate tags, gripper telemetry and mechanical release unchanged.

[Registered design and pilot choices](PROTOCOL.md) · [Issued survey](layout.json) · [Held results](RESULTS.md)

## Try a paired observation

From the repository root with CPython 3.11, generate a separate software-pilot case. An 8 mm registration shift affects both lenses. A partially obscured mark prevents the original independent check.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m witness_layout.example "$r/example"
for mode in native relocated; do
  clip="$r/example/example-$mode"
  python -m witness_layout.reader "$clip" "$clip/review.json" --marker-mm 6.330061472023599 5.304055497294228 --verify
  python -m witness_layout.single "$clip" "$clip/single.json" --marker-mm 6.330061472023599 5.304055497294228 --verify --maps
done
```

The first command runs a single synthetic release. The next commands remeasure the resulting observations from files. The two `capture.json` files have the same digest. Open `eye0.png` and `eye1.png` under both directories to see the paired mark images. The native independent reviewer withholds. With the issued pair it confirms the same physical placement.

## Understand the surveys

Coordinates in [layout.json](layout.json) are millimetres in the surveyed table axes. The simulated table origin is at (500, 83, 260) mm in the arm base frame. These coordinates serve a different purpose from `--marker-mm`, which is the requested handle center relative to the destination. Native IDs 48 and 49 sit at (−100, 40) and (100, −40) mm. Their proposed centers are (−100, 180) and (180, 60) mm. Orientation, size and code stay fixed.

The [placement search](placement.py) can see only binary table visibility, the surveyed camera geometry and the regular grid. It uses the 24 earlier software-pilot requests, of which 19 had final observations. For each eligible square it computes a visibility bit set, the summed blocked fractions and the least clearance over all views. A bitwise intersection gives a pair’s jointly unobstructed starts. The search saves the entire objective surface in `grid.json`. Its chosen pair and the grid digest are pinned before the [new held comparison](PROTOCOL.md#new-paired-physical-starts).

The [reader](reader.py) accepts synthetic records only. It checks the original [receiving-depth contract](../optical_release/README.md), a `witness.json` binding to the issued survey, its matching two timestamped `eye*.gray` exposures and the same [referenced joints](../release_reference/README.md#read-the-observation). The reported layout determines the independent physical centers. The plate fit uses no base witnesses. The method named `independent` requires both marks in both views plus the original geometric and arm checks.

The [single-method reader](single.py) chooses a reference before solving the tool pose. It uses at most one [prefix search](../pose_runtime/) and can also use `--maps`. The `--method` option selects Independent, Partial, Occlusion or Adaptive by lowercase name. Extra methods relax the available evidence in [different ways](PROTOCOL.md#diagnose-hidden-marks-and-alternative-readers). A refusal to check the reference yields no computed handle location in the single-method reader. The full multi-method reader also evaluates weaker controls for comparison. All outputs have `approval=false`.

## Reproduce the study

```sh
python -m pytest -q experiments/witness_layout
python -m witness_layout.placement "$r"
cmp "$r/layout.json" experiments/witness_layout/layout.json
python -m witness_layout.trial "$r" matched appearance negative
python -m witness_layout.score "$r" "$r/report.json"
python -m witness_layout.demo "$r" "$r/demo"
python -m witness_layout.bench "$r" "$r/timing.json"
```

Use `--pilot` on the final four commands in a fresh directory for 12 starts per group. The search itself always uses only the earlier reference software pilot. Changing the released layout or the placement algorithm invalidates the trial identity. Neither the demonstration selection nor the fresh held windows affect the search.

The demo index names paired captures. Its episode files retain the original trace, subsequent physical states, requested marker, measured windows and scoring labels. Check `observations.native` and `observations.relocated`. The original depth bytes are identical. `nominal_hidden_ink` uses evaluator-only geometry to name the actual foreground solids on missing printed pixels in the nominal views. `additional` records a separate fixed-scene lens experiment. The two preview PNGs compare repeat noise with a hypothetical 50 mm lateral camera translation. Neither additional image contributes to the reported release decision. The simulated sensors are rigid bench cameras. No wrist movement, released-tool movement or real mount feasibility is implied.

## Separate stopped and completed camera opportunities

The [post-hoc geometric check](OCCLUSION.md) examines rays only after scoring, with stopped motions separated from real releases. To reproduce this analysis and the selected horizontal-view diagnostic cases on a full run, use

```sh
python -m witness_layout.occlusion "$r" "$r/occlusion.json"
python -m witness_layout.demo "$r" "$r/stop" --index 49 --condition nominal
python -m witness_layout.demo "$r" "$r/side" --part appearance --index 83 --condition nominal
```

The first selected case is a stopped arm. A different hypothetical camera can read a tag there, but a mechanical failure cannot become a release. Only the second case contains a completed placement and a newly visible mark. Its detection is a single-lens observation.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/witness_layout/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.

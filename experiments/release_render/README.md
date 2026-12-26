# Check the depth renderer against the simulated solids

The original optical studies used bulk ray casting. Some rays passed through the nearest surface of a box. This sensitivity check reconstructs each physical state and each original depth buffer, then repeats the camera exposure with a separate ray implementation. [Registered protocol](PROTOCOL.md) · [Results](RESULTS.md)

## Rebuild the observations

Use CPython 3.11 and the pinned dependencies. Run the following from the repository root. If the two full archives already exist, point `opt` and `mix` to them and skip the first two trial commands.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
opt="$r/old-optical"
mix="$r/old-mixed"
python -m optical_release.trial "$opt" calibration matched appearance negative
python -m release_mixture.trial "$mix" matched appearance negative
python -m release_render.check "$r/check.json"
python -m release_render.trial "$r" "$opt" "$mix"
python -m release_render.fit "$r"
python -m release_render.score "$r" "$r/report.json"
python -m release_render.demo "$r" "$r/demo"
python -m pytest -q experiments/release_render
```

Use `--pilot` on the three trial commands plus the fit, score and demo commands in a separate directory for a reduced run. The analytic check always uses the fixed development scenes. The full trial requires the exact published optical and mixed-force manifests. It checks each planner selection, transfer, final label, slide reading, camera transform, impulse, timestamp and original depth digest. An altered claim aborts the comparison.

The [slab check](check.py) independently intersects each camera ray with the oriented boxes in the original sensor scene. A nearer non-box may hide a box. A reported box must match the analytically nearest box. The scalar and analytic paths run only in this offline comparison and new simulated sensing studies. Neither is part of the physical planner or a real camera driver.

## Inspect a difficult recorded simulation

The output index preserves the previously selected episodes. The separate paired episode files list both depth hashes, evidence and classifications for the original and rerendered observations. The `changed-0.png` and `changed-1.png` previews contain 51 gray levels per changed exposure. A white pixel means that all five samples changed validity or depth by over 1 mm. The captures themselves preserve exact float depth in metres.

To replay the shifted 5 mm boundary case after a full study, run

```sh
python -m release_render.reader "$r/demo/rays-appearance-67-boundary_false-blind" "$r/review.json" --scalar --marker-mm -6.007450193742916 9.024433654953745
```

The [original capture format](../optical_release/README.md) distinguishes recorded and synthetic inputs without identifying the ray method. The reader requires an explicit `--scalar` declaration before using the [new profile](scalar.json) on a synthetic record. Leave it off when ray provenance is unknown. Recorded files never receive synthetic radii or empirical scores. A geometric classification alone cannot establish a physical transfer. All outputs set `approval=false`.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/release_render/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.

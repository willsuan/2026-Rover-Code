# Is the whole line of sight supported?

From a new viewpoint, the original cameras might agree on a distant wall while missing the rock in front of it. A surface check alone cannot detect every displaced or hidden surface. This [experiment](PROTOCOL.md) asks two separate questions.

1. Can the earlier measurements help rank the reliability of one **fixed** robust depth map? Test the suggested surface and six locations between it and the requested camera.
2. Can those observations improve the surface depth itself? Try a single bounded correction using the camera transform and the measured local disparity slope. Score this on the same candidate pixels with no rejection.

Both tasks use original procedural rocks and a retrospective cloud from a completed stereo sequence. There is no input from a live vehicle. See the [measured comparison](RESULTS.md) before choosing any overlay.

## Run locally

From the repository root, first complete the serial CPU [surface fit](../README.md#reproduce), [view fit](../views/README.md#reproduce) and [close-surface fit](../consensus/README.md#run-the-comparison). Use the same `s` directory, `_surface_checks` build and interpreter throughout. The following independently builds one C++17 module for ray checks. The numerical models and study artifacts stay outside the checkout.

```bash
v="$s/visibility"
mkdir "$v"
cmake -S experiments/stereo_mapping/surfaces/visibility -B "$v/build" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$v/build" --parallel 1
export PYTHONPATH="$v/build:$s/build:$PYTHONPATH"
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/surfaces/visibility
python -m stereo_mapping.surfaces.visibility.fit "$s"
python -m stereo_mapping.surfaces.visibility.compare "$s"
python -m stereo_mapping.surfaces.visibility.compare "$s" --verify
```

The fit checks both prior models, saves their hashes and the new source and binary identities, and records the selected weights, validation losses and sample counts. Comparison stores per-site outcomes and separate timing data. Verification recalculates each summary, quota count and decision and checks which measurement each timing belongs to. Run in a fresh directory to repeat a fit or comparison.

## Geometry

The [survey](survey.py) keeps the unmerged points, merged 4 cm cloud, per-camera measured stereo disparity, measurement weights and estimated rigid transforms. Reference poses place the inspection cameras in the simulator. True source depth is held separately to assess prior visibility after prediction. Only the estimated transforms and measured data enter the [inference code](evidence.py).

At every original voxel hit with estimated axial depth up to 3 m, start from the [robust guarded surface](../consensus/README.md). Include the original fallback even if too few source disks qualify. A ray that points through a missed rock to a much farther estimate may fail this candidate definition. Report correct close coverage against **all** reference pixels within 2 m, including those omitted by this screen.

The [native scan](visibility.cpp) projects the estimated endpoint into each source left camera. Compare its expected source disparity to the actual measured stereo disparity. The tolerance is 1.8% of expected disparity clamped to 0.35–0.90 px. A farther measurement votes for free space. A closer measurement indicates occlusion. A missing measurement gives no evidence. For the endpoint, bilinear interpolation and a slope estimate require four valid values spanning at most 1.4 px. The nearest valid central sample still casts its vote at a discontinuity.

Repeat the free-space test at 17%, 33%, 50%, 68%, 82% and 93% of the proposed distance along the query ray. Use the nearest recorded pixel at each probe. Keep the minimum, mean and final confidence-weighted counts of free observations, the fraction of probes with none, the largest occluded fraction and the largest agreement count with an intervening surface. Sampling can miss thin obstacles. Failure to see free space does not imply a solid object. A free-space vote may itself be erroneous.

## Why the slope matters

Let `q` be disparity in the query camera and `F` its focal length times baseline. With a unit-axial query ray rotated into a source frame as `(a,b,c)`, the expected source disparity is `s = F / (c F / q + t_z)`. Thus `ds/dq = c (s/q)²`. The source lookup pixel `(u,v)` also varies with `q`. For measured disparity image `D`, the derivative of the discrepancy `s - D(u,v)` is

```
J = c (s/q)² - D_u du/dq - D_v dv/dq
```

Accumulate a damped one-step least-squares update `sum(w J (D-s)) / (0.04 + sum(w J²))`. Use only smooth patches with residual at most 1.5 px. The weight combines measured support, a 0.38 px Cauchy residual scale, and a penalty for steep slopes or a large derivative. Require three qualifying observations and cap the update at 2.5 px. The sum of weighted squared derivatives indicates local sensitivity. Common pose bias and correlated source frames mean it is **not** a calibrated inverse variance.

The [analytic tests](test_trace.py) include a tilted plane under lateral translation, a foreground stripe invisible to the endpoint check, an entirely unmeasured volume and invalid rotations.

## Fixed ranking comparison

Each method ranks the same robust estimate. Neither the old adaptive mixture nor the bounded correction replaces that estimate when ranking. Candidate masks are frozen before rendering the reference. Ties are broken with the same seeded order. A quota takes the top 30% or 70% within each request. The 0.95 threshold can accept nothing.

| Method | Evidence |
| --- | --- |
| Prior and view | Original disk confidence or original query-specific score, both trained on the original map |
| Agreement | Fraction of source intersections within 1 px, discounted for weak weight and disagreement with the coarse surface |
| Physical | Source support and derivative strength, discounted for poor free-space evidence, crossings and residuals |
| Refit | Earlier view features fitted to close cameras and the new fixed robust target |
| Frames | Per-frame evidence, candidate discrepancies and original view score |
| Endpoint | Frame summary, earlier score, measured support and local source slope evidence |
| Path | Same first 13 inputs as endpoint. Replace its last six endpoint statistics with six line-of-sight checks |

The four refits use the same 19-channel budget, the same sample IDs and the original logistic and two-layer [model family](../reliability.py). Choose architecture and epoch by validation Brier loss. The comparison tests which evidence works within a fixed budget. It cannot attribute differences to adding six inputs while everything else remains unchanged.

## Matched display export

After generating the [six original close examples](../consensus/README.md#inspect-the-six-development-views), run the following.

```bash
python -m stereo_mapping.surfaces.visibility.illustrate "$s" "$v/demo"
```

Verify `visibility.json` against `surfaces.json` and `consensus.json` by the supplied hashes. Use `queries[].index` to align views. These are 84-frame development illustrations with original supports and references verified during export. Their numerical outcomes are kept separate from the eight test sites.

- `candidates` is the only domain for these overlays. Pixels outside it are zero. A black region can mean missing evidence.
- `*_score` stores a score times 255 rounded to uint8. The `*_p30`, `*_p70` and `*_t95` masks are made before rounding.
- `minimum`, `average` and `crossings` show weighted free counts or peak crossing count divided by 84 and scaled to 255. `unknown` and `blocked` show fractions scaled to 255.
- `corrected_disparity` is measured in pixels times 256 as uint16, saturating at 65535. `robust_wrong` and `corrected_wrong` are full-precision error masks on the same candidates. All ranking scores refer to the robust prediction.


## Recreate the best and worst test contrasts

These optional commands inspect existing scores after evaluation. They do not change the model, decisions or primary population.

```bash
python -m stereo_mapping.surfaces.visibility.diagnose "$s"
python -m stereo_mapping.surfaces.visibility.cases "$s" "$v/cases" --scenes
```

`diagnostic.json` counts reference pixels beyond the direct stereo disparity cap and closer than the rasterizer's 0.10 m near limit. It also records medians and the range of means obtained by omitting each site in turn. The direct stereo limit applies in the source camera. A surface can be closer in an inspection view than when measured.

`cases.json` identifies the largest and smallest difference between the frames-only and path failure rates at 30% retention, across individual test cameras. A positive gain means fewer failures with the path model. These extreme examples are selected **after** seeing performance. They are not representative averages. Their recomputed counts and unrounded depth errors must agree with the original test record before export.

The `high` and `low` subdirectories each hold a reference rendering, the original measured cloud intensity, masks, estimates and wrong-pixel overlays. Read the reference and support over the whole image. All method-specific disparity and acceptance rasters are restricted to `candidates`. At very close surfaces, 16-bit PNGs can saturate. The numerical comparisons use original floating-point data. With `--scenes`, matching color clouds and all 64 source pairs use the existing [scene format](../../SCENE.md). Cloud geometry must match the measured trial byte for byte. Left camera poses in `sources` are estimated. Each requested camera pose `T_world_query` follows the synthetic camera placement rule.

Each case's `profiles` selects up to six pixels from specific types of success and failure. Among switched decisions it uses the largest score contrast in the appropriate direction. It picks the highest path score among remaining high-confidence errors and accepted unseen errors. The [independent check](profiles.py) recomputes all six probe summaries before writing their underlying frame observations. Each `points_m` row gives the probe position in the map frame. The corresponding `observations` row contains one status code per measured left camera. Look the code up in `status`. These labels describe evidence from the stereo matcher alone. Compare the separately named reference disparity to decide whether the prediction was actually correct.


## Transfer to camera requests along the measured track

A [separate frozen check](TRANSFER.md) uses two source anchors per map and opposing side views at modest offsets on six more sites. The target is requested relative to the estimated pose at each anchor. Only the withheld label uses its true counterpart. The experiment also checks the arithmetic mean and minimum of the two earlier fitted scores. It needs the original close-up comparison and no extra training.

```bash
python -m stereo_mapping.surfaces.visibility.transfer "$s"
python -m stereo_mapping.surfaces.visibility.transfer "$s" --verify
```

See the [bounded transfer results](BOUNDED.md). Inspect `$v/transfer.json` for the per-site, pooled and equal-site measurements and `$v/transfer-time.json` for processing costs. This comparison changes both camera placement and terrain. A change in failure rate cannot be attributed to the placement policy alone.

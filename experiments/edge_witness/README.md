# Could seeing the worktop boundary help?

This optional experiment needs genuine outer pixels. The [original simulated cameras](../static_witness/FIELD.md) see only the interior of the support during the tested rotations. Resizing or sharpening those images cannot reveal a hidden edge. We keep every original observation and physical outcome fixed, then add a **hypothetical** outer depth stream. No claim is made about the native optics, image processor or available bandwidth of a CU camera.

[Registered comparison](PROTOCOL.md) · [Measured survey](survey.json) · [Independent geometric check](audit.json) · [Results](RESULTS.md)

## What each part knows

| Component | Available information |
| --- | --- |
| Source and evaluator | Synthetic geometry, camera interventions, terminal snapshots and the original sealed study |
| Empty-fixture survey | Reported camera poses and measured depths, the table plane and an assumption that the straight sides align with the local axes |
| Peripheral reviewer | Survey limits, selected ray IDs, five depth values per ray, the admitted change and the prior static vote |
| Scoring and overlay | All locked decisions, actual physical outcomes and the sensing interventions |

The primary grouped test uses no static vote. That vote participates only in the combination tests and the check that active cases have a valid prior measurement. The reviewer cannot promote a withheld observation, change its pose or command the arm.

### Geometry

Use sensor widths 160, 192, 208, 224 and 256. The original focal length, angular pixel spacing, centered optical axis and exposure times are fixed. The synthetic pixels occupy two 256 × 256 index grids. Widths select centered subsets. In every case the native 160 × 160 square is excluded from this stream. Every new ray retains a fixed identity across hypotheses.

An independent [aperture calculation](aperture.py) uses the true synthetic support geometry to find the first even width whose outer boundaries or extreme pixel centers could reach an edge. For each corner **p** and outward normal **n**, the yaw-dependent coordinate is a cos θ + b sin θ, with a = **n** · **p** and b = **n** · (−p_y, p_x). The maximum on the closed yaw interval occurs at an endpoint or the included peak at atan2(b, a). Because the support plane is in front of every pixel, the projected image is a convex quadrilateral. Each linear coordinate reaches its maximum at a corner. This gives an exact bound for each tested width under the stated pinhole geometry. It does not establish sufficient sampling for a useful survey.

For a reported ray with local origin **o** and unnormalized direction **r** corresponding to one metre of axial depth, the support plane is at z = 0. The expected range is −o_z / r_z. A positive return requires at least two of five readings within 7 mm of that range and a strict majority of available readings in that band. Use the ray's plane intersection for x and y. A missing return, a hole or a depth discontinuity cannot establish an empty area.

1. [Survey](calibrate.py) the empty support using separate outer depth frames. For each outward normal take the largest measured positive plane coordinate. Require at least six distinct 20 mm tangent groups and 100 mm span within 4 mm of that limit and at least four pixels inside the image boundary. Unsupported sides remain unknown. The fixture dimensions are used only to [audit](audit.json) the survey after fitting.
2. Preselect a [sparse strip](support.py) within 16 mm of each eligible limit. A ray near a corner belongs to its nearest eligible side. Retain the same rays for each subsequent reading at that width.
3. Compare positive returns in reported coordinates and after applying the proposed in-plane transform. An outward excess over 1.5 mm contradicts a side. Points 0 to 4 mm inside a side count as agreement. Merge each side and 20 mm tangent interval across both eyes. Repeated rays in a group cannot multiply its vote.
4. Only a previously accepted correction larger than 1 mm on the 250 mm survey disk enters the test. All outputs describe withdrawals of that earlier reading. A false value in a withdrawal field confers no authorization.

| Review | When it withdraws |
| --- | --- |
| Single point | Any positive return contradicts the candidate |
| Grouped | At least three distinct groups contradict the candidate |
| Strict | Grouped conflict, fewer than three groups close inside the candidate boundary, or fewer than three groups contradicting the original pose |
| Hybrid | Grouped conflict or the [static ranker](../static_witness/README.md) favors the original pose |
| Strict hybrid | Hybrid withdrawal, or neither the strict peripheral test nor the static ranker supports the candidate |

In the strict and hybrid rules, absent evidence can cause a hold. A shared reference can still mislead all eyes. These synthetic distances are engineering choices for this fixture. They are not measured sensor tolerances.

### Controls

[Source simulation](source.py) replays the same physical transfer and checks the plan, pre-pickup camera history, servo feedback, motion and witness records, measured jaw, follow-up force, contact, times and physical outcome against the original study. It then renders fresh **outer pixels only** from the five recorded terminal instants. Each ray uses the scalar intersection API. A separate analytic box check covers the empty calibration and all selected rays in the pilot.

Use the same disparity noise model as the original experiment. The nominal standard deviation is 0.23 px with 4.5% independent loss. The holes style uses 0.50 px with 28% loss and a spatial loss field. Frame bias has 1.2 mm standard deviation. This extra stream has its own random draws. They are identical across angular widths and all counterfactuals at a given pixel, eye and instant. No camera processor is emulated.

* `first` and `second` keep only the named outer eye. `blind` drops both.
* `u` and `v` substitute the next column or row while leaving the reported indices fixed. If the substitution leaves the additional field, report a missing value.
* `moving` reuses the earlier displaced-obstacle control, including the corresponding central images.
* `skirt` changes only the outline of the synthetic support after the transfer. Its sensing copy rotates with the actual lens yaw on moved, or with the marks on common. The original [field check](../static_witness/FIELD.md) keeps every central ray's plane intersection on the interior in both cases. There is no movement of a physical bench or destination.

## Reproduce

Use the same local CPython 3.11 environment and single-thread settings as [static registration](../static_witness/README.md). Start from a completed original trial folder in `r`. The original model and synthetic calibration are supplied.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q experiments/edge_witness
e="$(mktemp -d)"
python -m edge_witness.aperture experiments/edge_witness/aperture.json --verify
python -m edge_witness.calibrate experiments/edge_witness/survey.json experiments/edge_witness/audit.json --verify
python -m edge_witness.trial "$r" "$e" matched appearance negative
python -m edge_witness.score "$r" "$e" "$e/report.json"
python -m edge_witness.demo "$r" "$e" "$e/demo"
python -m edge_witness.reader "$e/demo/common" "$e/demo/common/decision.json" --verify
python -m edge_witness.bench "$e/demo" "$e/timing.json"
```

Append `--verify` to the trial, score or demo to check its outputs independently. For a pilot, use the completed static pilot directory in place of `r` and append `--pilot --model "$p/model.json"` to each trial, score and demo invocation. The reader verifies the supplied survey and operates on either blinded packet. The optional timing command accepts `--quick` and needs a fresh output path.

### Packet and overlay

Each demo subfolder contains `packet.json`, `pixels.i32`, `depth.f32` and `decision.json`. The little-endian signed 32-bit IDs encode eye × 65,536 + row × 256 + column. The little-endian float depths in axial metres have shape 5 × K, where K is the number of selected rays across both eyes. A NaN means no measurement. The central and peripheral exposure lists must be identical, strictly ordered and separated by 8 to 40 ms. The reader checks the expected order, byte counts and digests. File checks prevent accidental substitutions. They do not authenticate the sensor.

The separate `example.json` is for replay and includes evaluation truth. It stores eligible ray IDs, local plane points under both candidate poses, signed distance to the measured limit, side and spatial group. Add `local_origin_m` to millimetre coordinates converted to metres to obtain base coordinates. `--index N --part appearance` selects another observed release. `--width` and `--conditions` select its views.

The [separate indexing experiment](../edge_index/PROTOCOL.md) tests whether a bounded angular error changes the decisions on these same requests.

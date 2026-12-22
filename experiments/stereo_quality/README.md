# Which stereo matches can we trust?

This is an offline alternative to compare with recorded, registered device depth. It learns **which estimates to reject**. Every metric depth still comes from calibrated rectified geometry. Only positive calibrated denominators are eligible. It cannot observe a blind spot, restore scale, estimate motion, or authorize navigation.

## Recreate the evidence

Use Python 3.11 outside ROS, an empty working directory outside the checkout and `bsdtar` with 7z support. Download only the four archives named in [archives.py](archives.py) from the [Middlebury training releases](https://vision.middlebury.edu/stereo/submit3/) and [ETH3D low-resolution two-view training releases](https://www.eth3d.net/datasets). Set `ROOT` to this checkout and `DATA` to the archive directory. Each output must be new.

```sh
export PYTHONPATH="$ROOT/experiments"
python3.11 -m venv .score
.score/bin/python -m pip install -r "$ROOT/tools/rover_lab/requirements.txt" pytest
.score/bin/python -m pytest -q "$ROOT/experiments/stereo_quality"
.score/bin/python -m stereo_quality.archives "$DATA" pairs
.score/bin/python -m stereo_quality.baselines pairs conventional.json

python3.11 -m venv .train
.train/bin/python -m pip install -r "$ROOT/experiments/grip_depth/requirements.txt"
.train/bin/python -m stereo_quality.train pairs model
for split in tune held transfer
do
  .score/bin/python -m stereo_quality.evaluate pairs model "$split" "$split.json"
done
```

The importer verifies the archives, extracts only the training files and binds them to a manifest. It ignores withheld challenge tests. Retain the complete manifest alongside both model files and the metrics. Use trusted local models only. Archive hashes bind content, without attesting to device identity. No recordings, trained files or third-party pictures belong in source control.

## Design and falsification

* All participants use rectified grayscale, the native pixel grid, horizontal search, a maximum 192 candidate disparities and the same left/right matching convention. Only the suggested range in `calib.txt` can lower that cap. The right view is reversed for the consistency check. Block matching uses adaptive histogram equalization. Three-path semi-global matching uses local contrast at 7 pixels. [Development comparison](baselines.py) covers 2 matchers × 6 normalizations on 11 pairs. In the dim PianoL case, the fraction of visible labels delivered correctly with a 1 px consistency check rose from 42.6% to 59.0% for the semi-global matcher. Selection also considered error among accepted pixels.
* Training uses eight Middlebury quarter-resolution pairs. A 16/8 hidden-unit network predicts the chance of disparity error at most 1 px from [18 cues](features.py). Sample 24,000 matches per pair per matcher. Fit a binary loss for 24 epochs. Keep the lowest tuning loss on three separate pairs. Set one static cutoff per matcher using the 30th percentile of its tuning probabilities. The local 384,000-sample fit selected epoch 23. Export ONNX opset 17. The maximum probability difference vs PyTorch was 5.1e-7 and the threshold decisions agreed on the 144,000 tuning samples.
* Exposure and lighting variants stay together. Four held Middlebury pairs span three arrangements. Transfer uses all 27 ETH3D training pairs grouped into seven areas, with **no further fitting**. Evaluation compares absolute disparity to the published float samples, read bottom-up with sign-selected byte order, without intensity normalization. For horizontal disparity `d = u_left - u_right`, axial metres are `f_px × baseline_m / (d + cx_right - cx_left)`. Reciprocal lookup uses `d` alone. The denominator excludes absent truth, negative disparity and nonpositive calibrated disparity. A separate view uses the non-occluded mask.
* For ranking, keep 70% of valid predictions at labeled pixels within **each pair**, averaging percentages across pairs. This use of labels fixes a comparison denominator and is unavailable at inference. Report 50% and 90% as sensitivity checks. Cycle ranking uses intensity residual to break ties. The second reference combines cycle, correlation, invalid fraction, disparity scatter and local detail error. The fixed-threshold experiment separately reports fraction of all labels covered, errors among those accepted, axial depth error and calibration. It never forces a minimum survival count.
* Bootstrap the mean of paired reductions by area, with 10,000 draws. Three or seven groups offer limited support for extrapolation. Neighboring pixels, exposures and baselines are correlated. These are custom sparse-match comparisons on public research data. Neither an official leaderboard result nor a measurement of the team's camera follows from these tests.

### Bad disparity over 1 px at matched 70% retention

| Unseen set | Matcher | Cycle | Geometry | Learned | Areas improved vs geometry |
| --- | --- | ---: | ---: | ---: | ---: |
| Middlebury Q | Block | 18.29% | 15.91% | 14.00% | 3/3 |
| Middlebury Q | Semi-global | 16.66% | 12.99% | 11.83% | 2/3 |
| ETH3D | Block | 6.03% | 4.98% | 3.99% | 7/7 |
| ETH3D | Semi-global | 12.90% | 11.19% | 9.98% | 7/7 |

On ETH3D the area-weighted block improvement was 0.84 percentage points with a descriptive 95% interval from 0.42 to 1.21. At its fixed cutoff, block matching covered 59.0% of labels. Of retained points 3.39% missed by over 1 px and **7.85% missed by over 10% in axial depth**. One pixel can carry a large metric error far from the camera. A high score is inadequate evidence of clear space. Check range, independent geometry, pose and coverage. Compare recorded device depth under glare, rocks, holes, motion and occlusion with an independent distance or terrain survey. Include the intervals when both systems decline.

## Sources

* [Middlebury data and citations](https://vision.middlebury.edu/stereo/data/) and [calibration notes](https://vision.middlebury.edu/stereo/data/scenes2014/). D. Scharstein and R. Szeliski, *High-accuracy stereo depth maps using structured light*, CVPR 2003. D. Scharstein and C. Pal, *Learning conditional random fields for stereo*, CVPR 2007. D. Scharstein et al., *High-resolution stereo datasets with subpixel-accurate ground truth*, GCPR 2014.
* [ETH3D benchmark and licensing](https://www.eth3d.net/) and [record conventions](https://www.eth3d.net/documentation). T. Schöps et al., *A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos*, CVPR 2017. ETH3D data are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The confidence model is fit and tuned on Middlebury only.

## Exercise a recorded pair

The converter uses the same image files as the [post replay](../../tools/rover_lab/README.md) downstream. The optional model can **veto** additional points after the 1 px reciprocal check. The conventional path runs with no model argument. The second pass on ETH3D is a diagnostic on already inspected scenes. Intersecting the block confidence and consistency checks yielded 56.83% coverage, 2.81% bad disparity and 7.08% bad relative depth (over 10%).

```sh
export PYTHONPATH="$ROOT/experiments:$ROOT/tools/rover_lab:$ROOT/ros2_ws/src/perception"
.score/bin/python "$ROOT/tools/rover_lab/make_stereo_fixture.py" plane
.score/bin/python "$ROOT/tools/rover_lab/stereo_replay.py" plane direct
.score/bin/python "$ROOT/tools/rover_lab/stereo_replay.py" plane filtered --model model
.score/bin/python "$ROOT/tools/rover_lab/post_replay.py" filtered
.score/bin/python -m pytest -q "$ROOT/tools/rover_lab/test_stereo_replay.py"
```

The plane contains a practice marker at 1.68 m. Expect two observations and eight refusals, including a visible wrong ID, incorrect baseline-to-print scale and a latched clock reset. No observations confer arrival status. A synthetic recording retains `origin=synthetic` in `run.json`. Keep it with any exported receipt.

For recorded data use a fresh `run.json` following the generated structure. Set `origin=recorded`, replace every identity and calibration, and omit both board fields if no marker task is intended. Each local `.npz` must contain exactly matching 2D uint8 `left` and `right` grayscale arrays, already rectified to a common focal length and y principal point. `offset_px` is right minus left principal x. `span` is the positive disparity search span before the matcher cap. Never reuse a calibration across a changed sensor mode, binning, resize or crop. Set all exposure and recorder-ready stamps in an independently mapped monotonic domain. Supply the total timing uncertainty in nanoseconds, including synchronization. Refuse skew plus uncertainty over 2 ms or oldest age including uncertainty of 200 ms or more. Clock reversal or a changed epoch latches a rejection through the end. These are provisional screening limits. Rejected measurements retain all-NaN depth. Structural errors abort the conversion without a partial recording.

The replay propagates the earlier exposure for depth, preserves the original left image, and records input and output digests. `ready_ns` becomes the recorder check time, **excluding** offline inference. Separate wall-clock timings in `benchmark.json` cannot establish capture-to-actuation latency. Compare both replays and the device depth against a survey tied to the same original samples. Keep unobservable pixels, rejected pairs, unknown poses and unmeasured delays explicit.

## Optional CPU acceleration

The C++17 module [stereo_native](../../tools/stereo_native) consumes the three weight/bias pairs exposed by the loaded OpenCV network. It packs reciprocal candidates into tiles of 64, checks the graph signature, verifies a probe against OpenCV, then rescores values within 0.00002 of the cutoff through the reference. Any missing module or unsupported network requested explicitly is an error. Use the default path to compare another network. `--parallel` also lets the second matching direction overlap the first. These are offline options. Bound host concurrency and remeasure queue delay, calibration and reliability on the target.

```sh
.score/bin/python -m pip install pybind11==2.13.6
cmake -S "$ROOT/tools/stereo_native" -B native -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PWD/.score/bin/python" \
  -Dpybind11_DIR="$(.score/bin/python -m pybind11 --cmakedir)"
cmake --build native
export PYTHONPATH="$PWD/native:$PYTHONPATH"
.score/bin/python -m pytest -q "$ROOT/experiments/stereo_quality"
.score/bin/python -m stereo_quality.speed pairs model speed.json
.score/bin/python "$ROOT/tools/rover_lab/stereo_replay.py" plane fast --model model --compact --parallel
```

On a shared ARM laptop the benchmark ran each of 42 pairs three times per method in randomized order. A timed call includes normalization, both directions, metric depth, selection and confidence. File decoding, setup, transport and the initial warm-up are separate. OpenCV 4.11 reported 10 threads despite a request for 1. Each trial compared the final validity mask and depth, including missing pixels, to the OpenCV path. The 60,080,475 reciprocal pixel comparisons include repeats. No output depths differed. Maximum score difference was below 0.00000057.

| Matcher | Reference p50 / p95 | Compact p50 / p95 | Compact + parallel p50 / p95 | Parallel calls over 50 ms |
| --- | ---: | ---: | ---: | ---: |
| Block | 67.5 / 102.6 ms | 54.2 / 81.9 ms | 36.4 / 54.9 ms | 32/126 |
| Semi-global | 128.1 / 194.0 ms | 115.0 / 173.4 ms | 67.8 / 102.9 ms | 91/126 |

The 50 ms comparison is a workload screen. Measured latency depends on image size, disparity range, texture, host contention and library build. No guarantee of end-to-end rate follows.

### Block-only strip option

Pass `--strips --compact --model model` to `stereo_replay.py` to process two image bands in both directions. Three auxiliary workers and the caller share a frame. Each band reads ten extra rows across the seam. Both origins are even. A preliminary odd-origin split changed some disparities near the boundary on this OpenCV build. This decomposition applies only to local block matching. Semi-global costs propagate across rows.

Repeat `stereo_quality.speed` with `--strips --seed 99740 --repeats 5` and a fresh output. In 210 timed calls per option on the same shared host, median / p95 times were 67.4 / 111.3 ms (reference), 36.5 / 60.4 ms (compact + two directions) and 30.9 / 48.3 ms (compact + strips). The strip path was faster than two directions alone in 200/210 comparisons. All accepted depths and all validity masks matched. Nine strip calls exceeded 50 ms and one took 171 ms. The extra workers can compete with other tasks. Always measure contention, check the current capture age, and reject missed frames.

# Conditional view synthesis

Test a small visual world model on real rocky terrain. Given **one** calibrated rectified stereo pair and a candidate camera movement, estimate where textured source points land and what intensity the camera will see there. Learn from discrepancies with the next exposure, with no mesh, dense range labels or manual annotations. Preserve explicit holes and track the fraction of the image that can be predicted. A scene model can be useful for replay and motion estimation even when a rover cannot forecast the actual motion.

The platform in these recordings is a pushcart. The experiment tests image formation, with no access to motor requests, applied effort or wheel slip. The [action model](../terrain_forecast/README.md) is a separate experiment on a simulated chassis. Do not infer a camera-to-body transform or connect these outputs to navigation from this study.

## Experimental boundary

* Use [U. Toronto's Devon Island traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html), rectified grayscale at 512 × 384 with the [pinned camera and archive checks](../stereo_odometry/devon.py). Fit on section 21, develop on 22, reserve 08 for evaluation. The first two were used in earlier camera-motion work. All three share a traverse and rig. Keep images and intermediate feature caches outside version control and distribution archives.
* [Conditions](conditions.py) computes one camera transform per accepted adjacent pair, right and left images at both times, with the continuous descriptor and stereo adjustment methods from [the motion experiment](../stereo_odometry/README.md). It consumes no position survey. Use the result in the **conditional** test only. The query pose contains information from future images, and pose error is part of the score. This is a reconstruction check, not a forecast of how the vehicle will move.
* Also run a **causal** one-exposure prediction using the previous increment unchanged. It sees no future images or elapsed time. Treat acquisition gaps over three seconds as breaks and never carry a transform across them. Exposures occur at irregular intervals. Show availability and accuracy together.
* [Samples](samples.py) requires reciprocal disparity support, bounds the disparity search and constructs horizontal correlation and texture features independently of the query. [Projection](projection.py) maps left-optical points into query-optical coordinates, x right, y down, z forward, in metres. It keeps exactly the same eligible set for all corrections up to ±1 disparity pixel. Projectability alone does not establish visibility or traversability.
* [Supervision](dataset.py) records bilinearly sampled query intensities at nine positions along each admissible epipolar segment. Training can interpolate these rapidly. Evaluation should use direct projection and the original image at the predicted subpixel coordinate. An appearance optimum need not yield a physically correct displacement.

The recording authors request citation of P. Furgale, P. Carle, J. Enright and T. D. Barfoot, [The Devon Island rover navigation dataset](https://doi.org/10.1177/0278364911433135), International Journal of Robotics Research, 2012.

## Reproduce the training cache

From a checkout with the [numerical dependencies](../rover_dynamics/README.md), use a directory `DATA` containing the original log and image archives and a fresh external directory `R`. On a CPU, restrict numerical libraries to a single thread before starting. Use the same NumPy and OpenCV builds to compare file digests. Verify by recomputing every observation and requiring exact agreement, including the pinned software versions.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m view_synthesis.conditions "$DATA" "$R/conditions" fit dev
python -m view_synthesis.dataset "$DATA" "$R/conditions" "$R/points" fit dev
python -m view_synthesis.conditions "$DATA" "$R/conditions" fit dev --verify
python -m view_synthesis.dataset "$DATA" "$R/conditions" "$R/points" fit dev --verify
```

See the [learning, export and evaluation protocol](PROTOCOL.md) for the remaining commands. Run `python -m pytest -q experiments/view_synthesis` in the training environment to exercise all comparisons.

The [transfer results](RESULTS.md) compare both image formation and [odometry](ALIGNMENT.md). To reduce sensitivity to occlusion, the renderer distributes source samples onto a target grid and applies a hard near-layer test. For related background see Niklaus and Liu, [Softmax Splatting for Video Frame Interpolation](https://arxiv.org/abs/2003.05534). Here the renderer uses one stereo exposure and an explicit pose, with no second temporal image for hole filling.

# Inspect a stereo pair in a simulated quarry

Open the generated `stereo.html` in a desktop or mobile browser. It contains all of its images, code and measurements. No server, internet connection or map file is required. The [fixed design](PLAN.md) uses original simulated images throughout. The [separate camera transfer study](../README.md) reports measurements from a recorded pushcart.

## What to try

1. **Compare the two eyes.** Unequal exposure opens where their measured brightness differs most in the centre band. Raw displays the delivered images. The second row is a preview of the pixels used by the selected reader. Compare Adaptive, CLAHE, Uniform, Local and Switch on the same frame. Dots indicate matches that passed a geometric consistency test.
2. **Inspect a match.** Select either image to find its nearest displayed match. A dashed line highlights the corresponding row. The magnifiers show the camera crops and horizontal coordinates. Select Next point to walk through the measured set.
3. **Try a calibration change.** On a small disparity, a given shift error can produce a large depth error. Move the baseline slider and observe the trial depth. Reset returns to the simulated rig. This calculation changes no measurements. In the actual replay both cameras have a fixed baseline of 239.977002 mm and a rectified focal length of 387.599884033 pixels.
4. **Look at losses.** Choose Outages to compare a delivered white right eye against a missing pair. Next loss advances to the next interval rejected by either reader. Both events require the next usable pair to initialize tracking again. No step estimate spans those gaps.
5. **Review every step.** Use the timeline or the arrow keys. Play advances at nominal 5 Hz, with half and double speed options. Peak returns to a frame selected by the image or outage condition, independently of estimator accuracy. Check Keep frame on scene change to compare the same geometry across different lighting conditions. Changing the reader always keeps the current frame.

## How to read a result

* The scene is a prescribed 8.4 s dolly on the original [quarry surface](../../../stereo_mapping/quarry.py). Each ray intersects terrain, a rock or the sky. Both views are rendered separately. No model was trained for this illustration.
* Every method runs independently through all 43 exposures. The [camera code](../reader.py) does not receive pose, depth, lighting labels or any missing data replacement. Its accepted steps use identical camera geometry, stereo patch search, metric solver and time checks.
* The count above a pair is the number of current stereo matches passing the [adjacent-pair test](../../motion.py). Each accepted interval must agree with the count from the reader. The support test uses the two-frame estimate. Step error uses the final rolling translation, compared in 3D with the simulated displacement in the preceding optical frame. A high match count can coexist with a poor motion estimate.
* The measured horizontal shift is left x minus right x. For this rig, optical depth in metres is focal length in pixels times camera spacing in metres divided by the shift in pixels. The example compares with the nearest left pixel of the renderer. A point near a silhouette may correspond to a different surface. The display stores coordinates and disparity to 0.001 px. A missing reference depth appears as a dash.
* Median, p95 and worst translation errors use each reader's own accepted steps. A lost interval has no measured error and stays in the denominator of 42. Compare support as well as error. These figures describe one previously illustrated terrain, without independent physical validation.

## Measured illustration

Each cell is **accepted intervals out of 42 · p95 step error in mm**. Each reader starts fresh for each condition. Every rejected frame remains visible in the viewer.

|Condition|Raw|Uniform|CLAHE|Local|Switch|Adaptive|
|---|---:|---:|---:|---:|---:|---:|
|Original|42 · 1.673|42 · 1.835|42 · 1.573|42 · 1.929|42 · 1.673|42 · 1.673|
|Glare|42 · 2.656|42 · 2.866|42 · 2.482|42 · 2.772|42 · 2.656|42 · 2.656|
|Unequal exposure|37 · 4.530|28 · 3.942|42 · 2.080|42 · 2.082|42 · 2.080|42 · 2.217|
|Veil|42 · 2.208|42 · 2.001|42 · 1.635|42 · 2.243|42 · 1.953|42 · 2.154|
|Outages|34 · 1.683|34 · 1.658|34 · 1.466|34 · 2.026|34 · 1.683|34 · 1.683|

**Frame 15, unequal exposure.** The central band of the received left image averages 25.5 counts and the right averages 202.3 on a 0–255 scale. Raw has too few tracks. Adaptive has 181 stereo inliers and about 0.9 mm step error. The bright area remains featureless. Recovery uses the surrounding texture.

Raw rejects frames 13 through 17. Uniform rejects frames 10 through 21 and 41 through 42. CLAHE, Local and Switch also keep every interval and have lower p95 error than Adaptive on this condition. In the outage example all six readers reject frames 11 through 14 and 26 through 29, including the two restart transitions.

## Rebuild from source

Use the [offline environment and two native modules](../README.md#reproduce-locally). No camera archives, survey files or network requests are needed. From the repository root in Bash, choose an empty directory outside the checkout.

```bash
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception:${PYTHONPATH:-}"
python -c 'import _stereo_patch, _stereo_window'
out="${out:?set a directory for simulation outputs}"
demo=stereo_odometry.exposure_transfer.demo
python -m pytest -q experiments/stereo_odometry/exposure_transfer/demo
python -u -m "$demo.generate" "$out/scene"
python -u -m "$demo.generate" "$out/scene" --verify
python -m "$demo.review" "$out/scene" "$out/stereo.html"
python -m "$demo.review" "$out/scene" "$out/stereo.html" --verify
python -m "$demo.review" "$out/scene" "$out/compact.html" --compact
python -m "$demo.review" "$out/scene" "$out/compact.html" --compact --verify
```

`scene.json` contains the JPEG display copies, observations for the viewer and calibration. Full-resolution uncompressed grayscale pixels go into the estimators. The display encoder hashes the input to deduplicate identical pictures. It checks the reader's retained input against an independently repeated image treatment. `manifest.json` binds the complete scene, method totals, rejected frame indices and per-reader prediction digests. Generation compares all bytes on a second replay. Environment and native module identities can differ on other builds. Regenerate in a fresh directory for a changed setup. Only the HTML is needed for viewing.

The optional compact page transcodes only the JPEG previews to WebP quality 43 at 512 × 384. Its visual detail is lower. The pixel coordinates, results and calibration remain identical. The tested full and compact pages were 110.2 and 36.7 MiB. Use the larger version for close inspection.

For the offline browser test, install the pinned [drive review test dependencies](../../../../tools/drive_review/package.json) in their own directory and use an installed Chrome or Chromium browser. Set `CHROME_PATH` if needed. The screenshot directory is optional.

```bash
node experiments/stereo_odometry/exposure_transfer/demo/preview.mjs "$out/stereo.html" "$out/screens"
node experiments/stereo_odometry/exposure_transfer/demo/preview.mjs "$out/compact.html" "$out/compact-screens"
```

The checks exercise all six readers, five conditions, measured point selection, a 10% spacing perturbation, chart changes, rejections, restarts, playback and rapid seeks. They verify offline loading, the absence of page errors and layout widths from 320 to 1440 pixels. Browser checks cover Chromium emulating different viewport widths. They provide no physical phone or rover validation.

### Tested exports

The complete scene and predictions reproduced byte for byte. Both pages passed generation checks and offline browser tests at widths of 320, 390, 820, 1180 and 1440 pixels. The following SHA-256 values identify this build.

|Artifact|SHA-256|
|---|---|
|Synthetic scene|`13f1697dd034fce871f884efec8f433e7c2b9bae3840e961b9b49a851e667c63`|
|Manifest|`95e7141ab89ac72659f80bd3c510e01d6d9693c09ad49bdffa0ba6066124b07a`|
|JPEG review|`8cd5af684858ec56c3334097c7c8df584fba80469f4171010194d4b8af16f05e`|
|WebP review|`a00abb8ac3ac53ab571d6267893ca32f8e79abb9dceed84bc21bc308cb9aa03b`|

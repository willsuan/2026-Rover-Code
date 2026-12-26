# Sightlines

**Can two cameras confirm a release within 5 mm?** Rotate the recorded 3D fixture, inspect the two camera images, compare optical estimates against the settled handle center and test how the answer changes when evidence disagrees. A 50.2 s captioned simulation film is built into the same file. The viewer runs locally without a network connection or a robot interface.

[Placement trials](../../../../experiments/witness_layout/RESULTS.md) · [Continuous travel analysis](../../../../experiments/sightlines/RESULTS.md) · [Held command test](../../../../experiments/servo_witness/RESULTS.md) · [Earlier release film](../wrist/README.md)

## Build and use

From `tools/drive_review` with Node 22 or later, install the pinned dependencies, build the single-file viewer and run the checks. The browser test uses a local Chromium executable. Set `CHROME_PATH` for a location outside the [known paths](../../tests/browser.mjs).

```sh
npm ci
npm run check
npm run sight:build
npm run sight:test
```

Open `build/sightlines.html` with a WebGL 2 browser supporting native deflate and gzip. Select **Watch film** or **Explore cases**. Jump between shots, seek, set playback speed or go full screen. Left and right arrow keys on the canvas change the viewing angle or step through the film. Space on the film canvas toggles playback. To render a silent 1920 × 1080 MP4 with FFmpeg and x264, choose an unused destination.

```sh
npm run film:render -- build/sightlines.html build/sightlines.mp4 --width 1920
```

The renderer captures 1,506 exact playhead times at 30 fps. A companion JSON file records the evidence, viewer and movie digests and shot boundaries.

## Six selected cases

- **M122**. Select lens 01 and mark 49. Toggle the cutaway to locate the print under the head. Try any horizontal displacement up to 200 mm. The entire print stays covered. Move the marks and both cameras can read them. Compare the raw 9.622 mm estimate with the registered 1.633 mm and the physical 1.629 mm.
- **M118**. Switch to the moved marks and **Target**. The optical system falsely confirms a miss when the encoder and survey share a yaw error.
- **M070**. When only the marks shift, the gripper disagrees with an apparently successful optical check. The result is withheld.
- **M127**. Open **Extra exposure**. Even the translated camera misses mark 49. These separate renderings use the same new noise draw.
- **A083**. The extra view reads mark 48. Compare the repeat and shifted images at increasing magnification. In **Move lens**, inspect the remaining print area at the best 50 mm position. This is a geometric result, independent of the decoder.
- **M143**. Under **Shared bias**, the command log exposes a mismatch. Choose **Log biased too**. The same pixels and measured yaw samples now pass, wrongly. This example comes from a separate study.

The full reports contain the denominators. The episodes illustrate outcomes chosen after scoring. A command log that inherits a calibration error cannot serve as an independent reference.

## Evidence

[Preparation](prepare.py) checks the two indexed studies, the placement and tracking archives, camera metadata, depth and grayscale digests, image times, preview pixels and review results. The 30 distinct exposures are stored as losslessly compressed 640 × 640 monochrome images with optional XOR differences against a base exposure from the same start and lens. Both the builder and the browser recompute every raw frame hash. The uncompressed scene digest is `f70c14cfcdad1d0e91aaa45e583eec93ffb25df725186c0a2305ad2fdffd17ce`.

The 3D view uses the final box transforms, projected printed corners and simulated optical centers. The arm links use the final joint centers sampled 700 ms before the optical snapshot. The bridge center agrees within 0.001 mm. The tabletop has the dimensions of the simulated tool fixture. Camera icons, housing, light, rig detail, markings and cutaways are explanatory. A beam traces the center of one square. Its center ray cannot measure how much ink remains exposed. In the image, gold brackets use the simulator's projected center. Colored polygons come from recorded detections when available.

**Move lens** projects the three tool solids and barrier onto the print plane. A browser-side polygon splitter subtracts their shadows from each black cell. [Independent tests](proof.test.mjs) compare it to the [Python calculation](../../../../experiments/sightlines/shadow.py) at 264 positions, with an absolute fraction tolerance of 10⁻⁸. The best-view presets use archived continuous searches on the original missed marks only. The geometry ignores arm occlusion, lens crop and mount feasibility. No estimated view substitutes for a captured image.

## Regenerate the asset

Follow the [paired placement instructions](../../../../experiments/witness_layout/README.md) including the `demo`, `side` and `occlusion.json` outputs, and [ordered tracking instructions](../../../../experiments/servo_witness/README.md) including the demo. Set `LAYOUT_STUDY` and `SERVO_STUDY` to their respective output folders. Keep the project Python paths and reference packages. With the [three visibility archives](../../../../experiments/sightlines/data/) from this revision and a fresh destination, run from `tools/drive_review`.

```sh
python film/sightlines/prepare.py "$LAYOUT_STUDY" "$SERVO_STUDY" build/eyes.json.gz
python film/sightlines/prepare.py "$LAYOUT_STUDY" "$SERVO_STUDY" film/sightlines/eyes.json.gz --verify
npm run sight:build -- build/eyes.json.gz build/rebuilt.html
cmp build/rebuilt.html build/sightlines.html
```

Exact regenerated bytes require the same numerical and compression libraries. The stored bundle runs independently of Python.

# Before the wheels turn

This film follows four decisions in different simulated environments. Which pixels can the rover predict from a second viewpoint? Where might the suspension strike a step? Which detour clears it? Is a grip still credible when depth measurements disagree?

The examples were chosen for explanation. Do not count clips as successes or treat a scene change as a continuous mission. The production file is silent, labeled **Simulation**, and intended for engineering review. A competition cut still needs evidence from the actual integrated machine.

## Watch or export

Open the built HTML file directly in a current browser with WebGL 2 and native gzip decompression. It makes no network requests. Use the scene buttons to jump, Space to play, left and right to step by a frame, Shift and arrows to step by a second, Home or End to reach a boundary, and F to enter full screen. The information button shows the input fingerprints and scope. Use the MP4 for machines without WebGL.

To render from the single file, install the locked [drive review](../README.md) dependencies in `tools/drive_review`. A local Chromium browser and FFmpeg with the x264 encoder are required. Set `CHROME_PATH` when needed. From that directory run

```sh
npm run check
REEL_FILE=build/valley.html npm run film:test
npm run film:render -- build/valley.html build/inspection --width 1280 --stills 0,4400,18000
npm run film:render -- build/valley.html build/clip.mp4 --width 1920 --from 4400 --to 11000
npm run film:render -- build/valley.html build/full.mp4
```

The exporter steps the same player at 30 fps. Times are milliseconds on the complete film timeline. An interval includes the first frame at or after its start and excludes the first frame at or after its end. Use fresh filenames for videos. A JSON report beside each MP4 records the first frame of every scene, input digests, output dimensions, frame count and the hashes of the player and movie. Rendering is independent of playback speed on the local computer. Fonts, browser, GPU driver and encoder can change the bytes. The browser test compares scene pixels when revisiting them on one machine and checks narrow screens, controls and offline execution.

## Build the player from synthetic evidence

Generate each experiment in a separate directory. The selection file names inputs relative to its own directory. Each named path and its resolved files must stay beneath that directory. Select only the original simulated rock valley. Research recordings and field imagery are excluded. The optional `map` member can be omitted for a smaller two-subject cut.

1. Export the paired development drives with `swept_clearance.replay`. Use a rear suspension strike and a parked alternative on the same road, then an arrival after a different failed start. The optional road fan contains actual sampled proposals.
2. Export `active_grasp.demo <directory> --development`. Use a verified recovery and a second trial where no grasp was accepted.
3. Export `stereo_mapping.demo <directory> --quarry --frames 84`. Use `--model` only with a verified procedural model. The selected frame index is zero-based.

Example selection for a December 2026 development run

```json
{
  "kind": "development",
  "month": "Dec 2026",
  "drive": {
    "source": "roads/development.json",
    "strike": ["devB", 165],
    "arrival": ["devA", 225]
  },
  "grip": {
    "index": "grip/index.json",
    "pickup": "pilot-small0-3",
    "hold": "pilot-stress-3"
  },
  "map": {
    "manifest": "quarry/scene.json",
    "confidence": 0.3,
    "frame": 47
  }
}
```

Run `npm run film:build -- /path/to/selection.json build/valley.html`. The build checks paired initial poses, sample clocks, strike identity, pickup and release, both stability decisions, image sizes and recorded image hashes where supplied. At startup the player recomputes the hidden-camera mean absolute error from the decoded pixels. Before substituting a new trial inspect its framed shots and captions. The lens paths were chosen for these scenes.

## Read the pictures

- **Map**. A programmed virtual stereo rig moves through an original procedural landscape. Surfels are shown by first observation, using the final fused reconstruction. Both color and position can include later measurements. Coordinates use a 2 mm storage grid, radii a 1 mm grid and normals signed bytes. The confidence threshold is a display choice. The warm line interpolates the estimated camera positions. The moving inset is the original synthetic camera.
- **Prediction**. Only earlier pairs and the current left image can inform the right prediction. The wipe shows the true withheld view. Error brightness saturates at 32 gray levels. The reported mean includes all pixels at the original 512 × 384 resolution. Prediction and reconstruction have different inputs.
- **Road**. Each drive is an 8.2 s physical simulation. The first impact comes from a 2 ms contact trace with a force threshold of 1 N. The rendered body states interpolate 20 ms measurements. A near wheel is faded to expose a contact, and estimated overlap at the requested goal is a planning quantity. It differs from simulated penetration at the time of impact. The fan illustrates planning order using a saved subset of the search, without claiming that every other curve failed. The two route colors after launch show plan and measured travel. The straddle scene moves fixed link capsules and tire footprints along the estimated track in the parked camera frame. It uses path stations, independent of drive time. Minimum planned gap is the smallest sampled clearance across the checked paths. Neither this number nor the score from one frozen posture can certify physical clearance.
- **Arm**. The five-frame and nine-frame markers refer to one stationary tool. The fault affects only the final four depth frames. The comparison displays the worse of the two camera scores and shows difference maps at 2.2× display gain. The pickup follows captured joints and tool boxes. The height chart records the lowest tool surface relative to the table. A separate release test supplies placement error.
- **Appearance**. Terrain outside the physical fixtures, highlights, shadows, arm finishes, camera orbits, lines and labels are presentation details. The rover uses the mechanical transforms in the [diagnostic viewer](../README.md). The arm is a simplified model. No pixels from these presentation layers are fed to a planner.

Use the independent full comparisons to judge each technique, including refusals, unintended contacts and losses. A compelling example alone is insufficient to change the deployed software.

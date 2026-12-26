# Five millimetres

[How releases were chosen](../../../../experiments/wrist_search/README.md) · [All starts](../../../../experiments/wrist_search/RESULTS.md) · [Camera confirmation](../../../../experiments/release_reference/RESULTS.md) · [Drive reviews](../../README.md)

The handle center of a simulated hammer should land within a 5 mm radius. The final yaw can vary. Choose among five release methods, scrub through a common pickup and compare two executions from the **same** grip. **Watch film** opens a 50.4 s captioned cut. **Explore cases** returns to the current trial. There is no command interface.

## Build and play

In `tools/drive_review` use Node 22 or later, npm and a WebGL 2 browser with native gzip support. The first install needs access to the pinned packages or a populated cache. Set `CHROME_PATH` if your Chromium executable lies outside the [known locations](../../tests/browser.mjs).

```bash
npm ci
npm run check
npm run wrist:build
npm run wrist:test
```

Open `build/wrist.html` directly. The file includes the data, geometry and player. The offline tests exercise the six examples, each active policy, the five views, playback, event jumps, heading inspection, a refusal without a motion trace, score integrity and phone layouts. To make a silent 1920 × 1080 MP4 with FFmpeg and x264, choose an unused path. The exporter captures 1,512 exact playhead times at 30 fps and writes a companion file with the input hashes and frame ranges.

```bash
npm run film:render -- build/wrist.html build/five-millimetres.mp4 --width 1920
```

## Checks to try

1. **M057**. Pick **Side by side** and jump to **Branch**. Both runs share the same recorded poses through 3.710 s. Play through release. The fixed landing is 31.43 mm from the marker. The guarded one is 2.56 mm away and takes 162 ms longer. The gripper disappears in the final cutaway so both handle centers are visible. The tiny circle is the target at the final center height.
2. Open **Release map**. The yellow cross is the desired offset after compensating the estimated landing error. The white point is a selected feasible offset. The cyan area satisfies the two command disks outside the shaded exclusions. The two frames rotate with the wrist. The base exclusion geometry is shown before any extra inset. On this case, **Guarded** and **Small turn** select the same angle but different offsets.
3. **M133**. Compare **9 angles** with **Guarded**. The coarse search finds a 4.56 mm landing, but it takes 3.596 s longer than fixed. The guard keeps the original miss. Its optional veto would decline the release. On **M061** all five selectors keep the same command. **M001** never transfers a tool. The images are simulated observations and there is no invented motion.
4. Inspect the 41 ticks with the pointer or arrow keys. Each reports the first offset screen at one angle, including rejections. Home and End move to the extremes. The guarded option may use an inset beyond the first screen. Only the five selected release policies have measured execution outcomes here. The chart is **not** a set of 41 measured landings.

## Provenance

The [original generator](../../../../experiments/wrist_search/demo.py) selected examples after observing outcomes. They illustrate differences. Use the 192 matched and 192 changed-appearance requests in the [complete report](../../../../experiments/wrist_search/RESULTS.md) for frequencies. Do not use the heading trick for tasks requiring a specific orientation without a new admissibility test.

The pinned gzip contains only selected synthetic camera evidence, command geometry, poses and aggregate counts. To regenerate it, follow [the study instructions](../../../../experiments/wrist_search/README.md#recreate-the-paired-experiment), export `WRIST_STUDY` pointing to the output folder containing `report.json` and `demo`, then run from `tools/drive_review`.

```bash
node film/wrist/prepare.mjs "$WRIST_STUDY" build/moves.json.gz
node film/wrist/prepare.mjs "$WRIST_STUDY" build/moves.json.gz --verify
npm run wrist:build -- build/moves.json.gz build/verified-wrist.html
cmp build/verified-wrist.html build/wrist.html
```

[Extraction](prepare.mjs) verifies the original report, index, each trial and camera preview. It stores each common pickup once. Every pose keeps its original integer time. The gaps range from 10 to 28 ms. Numeric pose fields are rounded to eight decimal places. The scene uses the recorded load and joint centers and rigid body transforms, with interpolation and decorative link covers. Cameras, lighting and locator rings are explanatory. They never enter the estimator. The [checker](check.mjs) recomputes the final marker distance within 0.00001 mm. It allows 10⁻¹² mm of numerical roundoff on the reconstructed rectangle edge, including M061. This is a display check on an already chosen command.

| Record             | SHA-256                                                            |
| ------------------ | ------------------------------------------------------------------ |
| Full wrist study   | `69ae7ec1c5ce22e45e9dc8cff517bafd328cd26191d4cfede711999a9cd831e0` |
| Example index      | `10f96255244c8f44b1a1c4065f7e2a4aa484dba024d93c4075652c81f91a885a` |
| Uncompressed scene | `f9d351cc97fe72fda6261c81f2847d2c49fdcc9d3f88cca3f48a030f6cb79a07` |

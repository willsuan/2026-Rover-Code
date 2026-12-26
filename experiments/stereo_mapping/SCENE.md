# Reading a reconstructed clip

The exporter creates one new directory with `scene.json` and relative filenames. Check `kind` before use. Only `procedural` is the original simulated fixture. Recordings marked `research` contain third-party imagery and derived data for local review only.

## Scene coordinates

The world origin and axes match the first estimated left optical frame. Use metres, +x right, +y down and +z forward. Camera matrices are flat, row-major, homogeneous 4 × 4 transforms acting on column vectors. Each `T_world_left` takes a left-camera point into the world. To place the right camera, translate by `baseline_m` along the left camera's local +x axis. Transform normals with the rotation alone. In a y-up viewer looking down −z, flip both y and z exactly once.

Use `width`, `height`, `fx`, `fy`, `cx` and `cy` at native pixel resolution, with integer-centred pixel coordinates. For positive rectified disparity in pixels, axial distance is `fx × baseline_m / disparity`. The far sky has no finite surface.

## Point data

`cloud` is a headerless file of `count` rows, each containing `stride_f32` little-endian float32 values. The order is repeated in `columns`. Each row is one locally oriented surface sample after retrospective world-voxel aggregation.

| Columns | Interpretation |
| --- | --- |
| `x y z` | Weighted position in world metres |
| `gray` | Observed left intensity, 0–255 |
| `confidence` | Accumulated stereo support and projected resolution heuristic, 0–1 |
| `radius_m` | Suggested display radius in metres |
| `first last` | Inclusive local frame indices of the earliest and latest contributing observation |
| `nx ny nz` | Unit world normal from a local disparity gradient, facing the observing camera |

The `cloud_rgb` file, when present, has exactly three unsigned bytes per row in red, green, blue order. Its samples come from the original procedural renderer. Clouds are reconstructed from measured stereo estimates. The simulator's depth and reference poses are excluded.

A confidence cutoff such as 0.30 can remove many isolated distant returns. Label any display filter. This heuristic differs from the trained per-pixel reliability signal and cannot certify a point. A voxel revealed at `first` already includes later contributing measurements. Describe that animation as a retrospective reconstruction.

## Frames

Each frame has a zero-based `index`, original `source_id`, seconds from clip origin `t_s`, pose and native-size PNGs. The first frame has no prediction. All real and rendered stereo inputs are grayscale 8-bit. The optional procedural RGB view represents scene color before the grayscale lens and read-noise model.

| Field | Values |
| --- | --- |
| `left`, `right` | Actual camera pair for this instant. Only the left enters prediction |
| `baseline`, `pred` | One-pair geometry and selected prediction, rounded to 8-bit grayscale for display |
| `support` | 255 on predicted rays with a current-left correspondence, 0 on pixels carried from the older right |
| `scale` | Learned absolute image-error scale in grayscale units, uint16 divided by 256, zero unsupported |
| `rgb`, `T_world_left_reference` | Original procedural color and true pose relative to the first camera |
| `disparity`, `right_disparity` | Procedural true left and right disparities |
| `measured_disparity` | Left stereo estimate obtained after the right view is revealed |
| `projected_disparity` | Projected depth memory on the current right grid before seeing the target |
| `corrected_disparity` | Auxiliary learned right-grid estimate, never fed back |
| `geometry_confidence` | 8-bit score divided by 255 for the *uncorrected* projected geometry, only with the procedural model |

All disparity PNGs store uint16 values divided by the top-level `fixed_point_scale` of 256. Zero means absent or sky. Use a 16-bit reader. Color-management conversion or an 8-bit canvas will discard precision.

`stats` includes baseline and prediction MAE on the rounded images, observed fractions, tracks, inliers and median accepted reprojection residual in pixels. With the procedural model, `geometry_coverage` is the canvas fraction whose original floating-point score reached 0.95. `geometry_failure` is the observed failure fraction among those accepted when any exist. The primary research comparison scores the unrounded predictions. Use its separate measurements for benchmark claims.

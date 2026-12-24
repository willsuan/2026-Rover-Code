# Stationary prism comparison

This is an isolated image test. Capture-time association, repeated confirmation, rest, body clearance and controller success are separate questions. No accuracy or latency guarantee for a physical camera follows from these images.

## Preregistered comparison

Compare the [existing prism observer](../../ros2_ws/src/perception/perception/post_prism.py) and a [joint fit](../../ros2_ws/src/perception/perception/post_fit.py) on exactly the same input in each case. Use 1,024 independent placements, seed 895843. Development used seed 161309, and command checks use 217913. Neither detector receives the true placement. Both receive the expected ID, measured grayscale, measured axial depth, rectified intrinsics and specified target dimensions. The joint fit assumes 0.12 m stereo separation. Four-by-four tags, 0.20 m faces, 0.15 m black squares, upright equilateral construction and 0.5 to 1.5 m center heights are the fixture interpretation of [2027 rule 1.e.xii](https://drive.google.com/file/d/1rsKkkrWkLyB8JmJG5VgD8T7EQ4WewH5A/view).

The primary outcome is the fraction of all ordinary long-range images producing an identified location with horizontal error at most **50 mm**. A refusal is a miss. Report the corresponding close views, the full error distributions of accepted views, comparisons under tilt, negative controls and smaller range drift. For a negative, the requested outcome is refusal, even if a second identical ID is placed outside a detector's effective field. Resample the paired outcomes, 4,000 draws with replacement using seed 2731, independently per camera and intervention. Never add the correlated cases together to estimate sample size. Report adverse results unconditionally.

| View | Intrinsics | Post axis in horizontal body coordinates |
| --- | --- | --- |
| Wide | 640 × 400, focal lengths 318 px | 1.18 to 1.34 m ahead, lateral within 0.12 m |
| Crop | Calibrated central 960 × 540 region, focal lengths 954 px | 3.95 to 4.55 m ahead, lateral within 0.40 m |

Both virtual readouts have a shared nominal optical center 40 mm forward, 35 mm left and 1.0 m high. The crop represents denser source sampling. It cannot recover detail from a wide frame by upscaling. Neither mode has been measured on CU equipment. The renderer uses a tilted, surveyed mount, projective texture integration, a depth buffer, binocular visibility of each face, missing disparities, quantization, blur and correlated disparity bias. The estimator levels each view with a separately noisy gravity observation and a transform fitted to grouped numeric panels. Score in the horizontal base frame, before adding map or odometry error. Lens distortion, solar exposure, motion, competing terrain, chassis occlusion and real stereo matching artifacts are absent.

Ordinary roll and pitch are each within ±0.035 rad. Tilt trials increase both limits to 0.145 rad and double the disparity noise, common bias scale, missing proportion, blur and gravity noise. Eight negative controls change the ID, add a second matching or conflicting ID, scale depth by 1.035 or 0.965, use a 190 or 210 mm face, or increase every third depth column by 16%. A separate +1% depth change measures sensitivity within the scale tolerance.

## Why a different estimator?

Fit one 3-D axis and yaw to one or two faces simultaneously. Perspective corner residuals and inverse-depth plane residuals share the same four variables. Limit per-sample influence and the effective number of independent stereo samples. Use all interior pixels to avoid aliasing regular missing or corrupted returns. Before fitting, compare the measured heights of the two vertical edges with the values predicted by inverse depth. The mean must agree within 1.4%. This check assumes the complete geometric and calibration model. A common scale error or a copied, geometrically consistent view can defeat it.

Preserve the original luminance during edge fitting. An earlier version amplified dim regions and sometimes saturated the white cells, shifting estimated heights by a pixel. A second detection window can expose a conflicting marker. Require agreement for each decoded location. Small, monocular, glancing secondary faces can still constrain the corner fit. A local inverse-Hessian scale is a numerical diagnostic only. It does not bound systematic error.

## Replay

In the [simulator environment](../rover_dynamics/PROTOCOL.md), put `experiments`, `ros2_ws/src/perception` and `ros2_ws/src/rover_replay` on `PYTHONPATH`. Use one BLAS thread.

```sh
python -m post_approach.camera_trial run/eyes wide crop
python -m post_approach.camera_trial run/eyes wide crop --verify
```

The camera recipe stores the source and calibration identities. Independent replay regenerates every observation and compares the per-placement records and aggregate statistics byte for byte.

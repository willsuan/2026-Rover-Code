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

## Frozen first result

Both observations and reports reproduced byte for byte. Each row uses 1,024 placements. The number is the count producing an axis within 50 mm. The percentiles apply to accepted observations only. The difference in all-request success uses the same placements, in percentage points with a paired 95% interval.

| Case | Original | Joint | Original p95 | Joint p95 | Difference |
| --- | ---: | ---: | ---: | ---: | --- |
| Crop, ordinary | 119 | **1,017** | 13.80 mm | 10.72 mm | +87.70 [85.64, 89.65] |
| Wide, ordinary | 999 | **1,020** | 5.10 mm | 4.26 mm | +2.05 [1.17, 3.03] |
| Crop, tilt and noise | 1 | 952 | 13.74 mm | 21.96 mm | +92.87 [91.31, 94.43] |
| Wide, tilt and noise | 514 | 996 | 8.89 mm | 8.49 mm | +47.07 [44.04, 50.00] |
| Crop, +1% drift | 109 | 946 | 50.90 mm | 51.23 mm | +81.74 [79.39, 84.08] |
| Wide, +1% drift | 998 | 1,016 | 15.84 mm | 14.55 mm | +1.76 [0.88, 2.73] |

The long-range improvement comes with a cost. There were **six** accepted repeated-ID images on the crop versus one with the original method. Four picked the wrong post about 0.49 m away. With a different second ID the joint fit accepted three images versus one. It also accepted one +3.5% depth shift with a 141 mm error, versus four for the original method. In the +1% drift case 69 of 1,015 accepted crop results exceeded 50 mm. A check on residuals alone cannot rule out a common scale error.

The joint fit refused all eight negative controls on the wide view. The original method accepted one repeated ID, one conflicting ID and 11 positive depth shifts. Neither method accepted a wrong single ID, the negative depth shift, either wrong face width or striped corruption on either camera. These cases share geometry and cannot be treated as independent safety trials.

The wide report SHA-256 is `d35a73c488dd65f5199338976e26ffc16ba87db1db8009b21c5210e4b81dd7f6`. The crop report is `922163b3938494540c4f583e7f74f9cbe4f9be73dad3621bcebe2eb4bcb7bb4e`.

## Second experiment

Keep the preceding study intact. An [additional image check](../../ros2_ws/src/perception/perception/post_check.py) can only withhold an estimate. It looks for an unexplained square with a bright quiet zone, dark rim and plausible interior even if the detector never decoded a second ID. It separately remeasures the upper and lower contrast steps on the projected dominant face. The ten adverse crop results above are now **development regressions**.

Repeat the paired comparison with 1,024 unseen placements, seed 753499. Compare the frozen joint estimate with the same result after the veto. Count all refusals, recovered negative controls and lost ordinary matches. In addition to the eleven cases above, test a single target, an additional identical ID, an additional distinct ID and an additional partially obscured same-ID marker over a measured brightness pattern. The second post can have an independent yaw, depth offset and 0.34–0.65 m lateral separation. Partial occlusion removes 42% of the extra post's visible horizontal extent on the left. Count the whole ambiguous scene as a desired refusal even if the reported coordinate belongs to the original.

Use one left image per placement from [Devon Island section 08](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html), spanning the sequence. Source verification uses [the pinned archive digest](../stereo_odometry/devon.py). Development used section 22 with seed 670427. Images in this one traverse are correlated. The background tests visual distraction only. Its texture is resized into sensor coordinates before leveling, without background depth, measured scene illumination at the marker or physically matched camera geometry. All post imagery and depth remain synthetic. Do not redistribute the source frames. The partially visible case was difficult on development and is retained.

```sh
python -m post_approach.guard_trial "$DEVON" run/screen wide crop
python -m post_approach.guard_trial "$DEVON" run/screen wide crop --verify
```

### Fresh screening result

Each cell counts accepted images out of 1,024. The high counts in the last row are failures of the requested ambiguity veto. The measured landscape is a distractor throughout the background rows.

| Input | Crop fit | Crop checked | Wide fit | Wide checked |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 1,018 | 1,018 | 1,016 | 1,013 |
| Tilt and noise | 948 | 948 | 990 | 989 |
| +1% common drift | 1,018 | 992 | 1,017 | 994 |
| Repeated ID | 8 | 0 | 0 | 0 |
| Other second ID | 3 | 0 | 0 | 0 |
| Background with one post | 1,016 | 1,016 | 1,018 | 1,017 |
| Background with repeated ID | 8 | 0 | 0 | 0 |
| Background with other second ID | 4 | 0 | 2 | 0 |
| Background with partially hidden repeat | **816** | **626** | **806** | **653** |

The observers rejected all other negative cases. The check removed three estimates of the wrong post beyond 50 mm from the repeated-ID crop in each background condition. All accepted partial-repeat estimates were within 50 mm of the intended post. These successes at localization do not establish uniqueness. Require additional sight lines when the scene can contain duplicate IDs, and retain the absolute location check. Repeated observations with the same occlusion cannot resolve that ambiguity.

Accepted ordinary p95 errors were 10.69 mm on the crop and 4.17 mm on the wide view with the extra checks. Under +1% drift, 941 checked crops met the 50 mm requirement versus 949 before screening. Fifty-one retained crop estimates still exceeded 50 mm. Both runs and reports reproduced exactly, including background selection. SHA-256 for the wide report is `bd7484847b46cb12dfc3a25bc27cfb6f3cfcddc4d7bf308bbf2b233c7a2e6e11`. For the crop it is `d941baff98b5e9e55423770940d7951a9f60beb0aae7e4f2cc64b17d1daff3c4`.

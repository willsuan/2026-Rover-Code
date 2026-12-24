# When the same terrain looks different

[Design](PROTOCOL.md) · [Earlier stereo study](../RESULTS.md) · [Reproduce the base inputs](../README.md)

Changing the training images helped when the simulated objects lost their distinctive material and shading. **It cost accuracy on ordinary images.** On the 1,536 new unshaded layouts, mixed training improved intersection over union (IoU) by 3.48 percentage points compared with the original image-agreement model (paired 95% interval 2.67 to 4.28). It detected at least part of 65 additional raised regions in aggregate, with 37 more false alarms on layouts containing no raised targets. On those same 1,536 layouts with ordinary appearance, IoU fell 2.17 points (−2.84 to −1.53). This failed the 1.5 point preservation test. Keep the existing model for comparison.

## What changed

The [first study](../PROTOCOL.md) supplied the same 6,144 training layouts, 768 development layouts and initial exposures for all models. The four new recipes had the same number of presentations and updates. The two paired versions see the ordinary and unshaded appearance of each training scene in the same minibatch. Consistency penalizes disagreement at corresponding cells when a plane was measured in both views.

| Recipe | Selected epoch | Cutoff % | Smaller development IoU % |
|---|---:|---:|---:|
| Mixed, depth only | 15 | 75 | 62.44 |
| Mixed, depth and appearance | 18 | 70 | 64.00 |
| Paired | 20 | 80 | 64.37 |
| Paired with consistency | 20 | 80 | 64.40 |

Development selected consistency by a very small margin. Its difference from the paired control was +0.15 points (−0.04 to +0.34) on the new unshaded set. Seeing each scene both ways already recovered most of the gain. There is little evidence here that the extra penalty is worth maintaining. A threshold is a score cutoff for segmentation. It has no direct interpretation as probability of mechanical contact.

## Held-out observations

IoU in percent. Each exposure has its own registered support and remains in the calculation if the plane fit failed. The first two columns are the frozen original networks.

| Appearance | Layouts | No plane | Depth | Agreement | Mixed depth | Mixed | Paired | Consistent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 1,536 | 3 | 63.43 | **68.18** | 63.39 | 66.01 | 65.93 | 66.16 |
| Unshaded repeat | 1,536 | 3 | 64.20 | 61.53 | 64.21 | **65.01** | 64.74 | 64.88 |
| Weak shading repeat | 768 | 3 | 63.94 | 63.20 | 63.72 | 65.06 | **65.39** | 65.27 |
| Oblique | 768 | 2 | 55.82 | **60.07** | 55.93 | 57.87 | 58.66 | 58.37 |
| Oblique unshaded repeat | 768 | 2 | 57.16 | 54.27 | 57.34 | 57.82 | **58.53** | 58.24 |
| Degraded | 768 | 385 | 14.84 | 17.50 | 14.99 | **17.83** | 16.61 | 16.53 |

Weak shading is a blend of the two rendered images on the first 768 ordinary layouts. It is only an intermediate test of dependence on appearance. For mixed minus agreement, the change on these layouts was +1.85 points (0.87 to 2.89). The two oblique rows showed opposite changes of −2.20 (−3.11 to −1.30) and +3.55 (2.29 to 4.88). Degraded changed by +0.32 (−0.52 to +1.15). None of the new methods repairs a camera unable to recover the plane.

The table below gives **cell recall / precision in percent**, followed by the number of entirely missed regions and the number of negative layouts triggering at least one false alarm. A scene can have several regions.

| Set | Recipe | Recall / precision | Missed regions | False alarms |
|---|---|---:|---:|---:|
| Ordinary | Agreement | 82.70 / 79.52 | 77 / 1,263 | 74 / 558 |
| Ordinary | Mixed | 85.68 / 74.19 | 64 / 1,263 | 103 / 558 |
| Ordinary | Consistent | 83.74 / 75.90 | 84 / 1,263 | 85 / 558 |
| Unshaded | Agreement | 71.94 / 80.96 | 179 / 1,263 | 42 / 558 |
| Unshaded | Mixed | 81.00 / 76.70 | 114 / 1,263 | 79 / 558 |
| Unshaded | Consistent | 79.77 / 77.66 | 121 / 1,263 | 68 / 558 |
| Degraded | Agreement | 19.32 / 65.12 | 438 / 628 | 26 / 284 |
| Degraded | Mixed | 21.64 / 50.29 | 423 / 628 | 64 / 284 |
| Degraded | Consistent | 19.39 / 52.80 | 434 / 628 | 58 / 284 |

## Run it

Use a fresh directory alongside the [base study](../README.md). Preserve `height-cache` and `height-models`. Use the same module path, OpenCV version and numerical environment. Each study writes new files. Append `--verify` to repeat against the original bytes.

```sh
python -m stereo_height.light.data "$r/light-data" fit dev
for arm in mixed_depth mixed paired consistent
do
  python -m stereo_height.light.train "$r/height-cache" "$r/light-data" "$r/light-models" "$arm"
done
python -m stereo_height.light.select "$r/height-cache" "$r/light-data" "$r/light-models"
python -m stereo_height.light.data "$r/light-data" test plain weak oblique plain_oblique degraded
python -m stereo_height.light.evaluate "$r/light-data" "$r/light-models" "$r/height-models" "$r/light-results"
```

The paired input rebuild, all four independent 20-epoch refits, selection and scoring reproduced the original bytes on this build. Selection SHA-256 `4b037b54dacb1798bb6592015925ab6d06f89e2485a1d0bcf47993d6463c3955`. Scoring `4264339dd33c0d1c59386030bdf2d3e6648bc20519519bdb60e5abf048432a7d`. The full report includes the cell counts, matched intervals, missed regions and height errors for all 36 condition and method combinations. This is a test of a single synthetic image pair per input. The changed networks did not steer the rover.

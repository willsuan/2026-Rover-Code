# Faster stereo, with a direction tradeoff

[Decision rules](PROTOCOL.md) · [Discarded designs](TUNING.md) · [Try a new camera pair](../../../tools/rover_lab/trails_review.md)

**Keep the reduced reader as an offline candidate.** On two new research traverses it preserved 3,738 of 3,738 available accepted intervals. The median error in the distance between endpoints about 10 m apart improved from 48.29 to 39.70 mm on 04 and from 50.57 to 43.67 mm on 18. Across seven sections its median CPU time fell by 54.35% and 54.90% in opposite orders. It met all [registered requirements](PROTOCOL.md) for a follow-up. The software records `approval=false`. No rover controller consumes this result.

The improvement has two important limits.

1. **Position was worse in the horizontal plane.** Both new traverses were interrupted. At the end of the connected launch prefix, horizontal errors grew from 13.76 to 15.41 m over 268 m and from 0.47 to 0.79 m over 96 m. The continuous endpoint requirement was inapplicable to both. Section 04's cross-track component alone was 15.41 m. For navigation compare the whole track before deciding which detector to ship.
2. **Scale explains much of the apparent gain.** With the two optional development-only corrections, the reference had the smaller median 10 m errors on both new routes. They were 20.39 vs 21.51 mm on 04 and 18.00 vs 18.53 mm on 18. Avoid borrowing these corrections for a different camera.

The source is the [University of Toronto Devon Island Rover Navigation Dataset](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) by Furgale, Carle, Enright and Barfoot, 2012. This is a separate physical pushcart. Sections 04 and 18 are new tests for this experiment. Sections 12 and 20 are retrospective. Sections 22, 21 and 08 are development data. Only those three informed the detector and optional calibration.

## Coverage and landmarks

Both methods have the same accepted times and longest connected run in each section. The reduced method triggered zero retries or substitutions. The retry code therefore needs other difficult imagery for validation. F and R denote full-size and reduced detection. Landmark counts show median / p95. The last column compares the absolute differences between estimated and measured step lengths. Even a single accepted step can be off by 168 mm on a new route or 213 mm on historical section 12.

| Section | m | Kept / all | Longest | Landmarks F | Landmarks R | Largest step error F / R (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 | 401.78 | 2054 / 2057 | 1353 | 1052.0 / 1135.0 | 609.0 / 678.0 | 168.1 / 167.7 |
| 18 | 338.27 | 1684 / 1693 | 532 | 909.0 / 1054.0 | 540.0 / 652.0 | 143.8 / 143.9 |
| 12 | 557.1 | 2765 / 2765 | 2765 | 753.0 / 883.8 | 418.0 / 507.0 | 212.9 / 213.2 |
| 20 | 290.63 | 1442 / 1442 | 1442 | 781.0 / 953.0 | 457.5 / 555.0 | 111.0 / 111.1 |
| 22 | 124.74 | 432 / 432 | 432 | 559.0 / 784.0 | 374.0 / 519.5 | 197.5 / 198.4 |
| 21 | 170.46 | 850 / 853 | 850 | 677.0 / 813.0 | 413.0 / 480.5 | 121.5 / 121.4 |
| 08 | 439.98 | 1715 / 1718 | 1451 | 680.0 / 994.0 | 452.0 / 541.0 | 77.8 / 77.2 |

Both readers reset at these incoming frame numbers. No motion is estimated across the missing intervals.

- 04 — 11562, 12051, 12077
- 18 — 43902, 44189, 44190, 44296, 44318, 44851, 45046, 45055, 45112
- 21 — 48125, 48976, 48977
- 08 — 20030, 20056, 20057

## Short-distance accuracy

For each connected pair of surveyed positions at least the stated travel apart, compare the measured 3D endpoint separation to the estimated separation. Use the first qualifying endpoint. Errors are absolute millimeters, median / p95. Adjacent windows overlap. The last two columns apply the respective single scale factors selected on 22, 21 and 08 to exactly the same windows. F denotes full-size detection and R denotes reduced detection.

| Section | m | Paired / possible | F | R | R wins / losses | Adjusted F | Adjusted R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 | 1 | 2034 / 2052 | 17.46 / 63.08 | 17.22 / 63.22 | 1170 / 864 | 16.80 / 62.32 | 16.68 / 62.45 |
| 04 | 5 | 1953 / 2031 | 27.43 / 73.57 | 24.49 / 69.44 | 1536 / 417 | 18.79 / 63.39 | 18.81 / 65.26 |
| 04 | 10 | 1876 / 2005 | 48.29 / 95.99 | 39.70 / 87.24 | 1724 / 152 | 20.39 / 69.61 | 21.51 / 73.16 |
| 04 | 25 | 1642 / 1926 | 117.27 / 174.69 | 95.82 / 151.37 | 1627 / 15 | 32.21 / 80.85 | 39.56 / 89.73 |
| 18 | 1 | 1634 / 1688 | 13.79 / 50.08 | 13.66 / 49.95 | 941 / 693 | 13.16 / 47.38 | 13.08 / 46.88 |
| 18 | 5 | 1496 / 1668 | 26.37 / 70.01 | 23.64 / 66.66 | 1144 / 352 | 15.98 / 53.86 | 16.27 / 54.40 |
| 18 | 10 | 1349 / 1643 | 50.57 / 98.05 | 43.67 / 87.96 | 1190 / 159 | 18.00 / 56.27 | 18.53 / 56.31 |
| 18 | 25 | 990 / 1565 | 128.98 / 183.05 | 110.71 / 159.70 | 942 / 48 | 26.96 / 75.60 | 28.58 / 72.99 |
| 12 | 1 | 2760 / 2760 | 12.45 / 40.27 | 12.22 / 39.68 | 1548 / 1212 | 12.07 / 38.61 | 12.05 / 38.56 |
| 12 | 5 | 2740 / 2740 | 25.57 / 58.68 | 22.11 / 53.77 | 2247 / 493 | 12.85 / 42.30 | 13.62 / 42.72 |
| 12 | 10 | 2714 / 2714 | 49.25 / 85.06 | 40.72 / 76.85 | 2496 / 218 | 16.02 / 47.43 | 17.79 / 49.91 |
| 12 | 25 | 2639 / 2639 | 119.39 / 158.97 | 99.80 / 139.47 | 2482 / 157 | 30.15 / 69.52 | 36.85 / 74.17 |
| 20 | 1 | 1260 / 1260 | 16.46 / 59.71 | 16.21 / 59.69 | 681 / 579 | 15.97 / 57.20 | 15.79 / 57.14 |
| 20 | 5 | 1241 / 1241 | 37.41 / 79.10 | 34.49 / 77.50 | 952 / 289 | 17.24 / 57.89 | 17.20 / 58.49 |
| 20 | 10 | 1220 / 1220 | 73.69 / 116.67 | 67.06 / 111.63 | 1065 / 155 | 20.49 / 59.00 | 19.76 / 60.44 |
| 20 | 25 | 1155 / 1155 | 182.64 / 228.47 | 165.13 / 212.32 | 1150 / 5 | 34.66 / 79.27 | 30.06 / 76.05 |
| 22 | 1 | 370 / 370 | 16.46 / 53.76 | 16.27 / 54.84 | 199 / 171 | 16.62 / 59.72 | 16.23 / 60.46 |
| 22 | 5 | 361 / 361 | 35.01 / 77.17 | 29.95 / 70.53 | 238 / 123 | 18.40 / 53.07 | 19.22 / 55.38 |
| 22 | 10 | 349 / 349 | 66.63 / 117.44 | 56.28 / 112.82 | 294 / 55 | 15.95 / 58.73 | 20.71 / 58.93 |
| 22 | 25 | 313 / 313 | 164.90 / 227.38 | 140.56 / 204.66 | 296 / 17 | 20.83 / 76.51 | 25.05 / 66.77 |
| 21 | 1 | 643 / 645 | 16.83 / 56.96 | 16.62 / 56.82 | 320 / 323 | 14.71 / 57.49 | 14.70 / 57.99 |
| 21 | 5 | 628 / 629 | 31.16 / 75.39 | 30.35 / 73.57 | 380 / 248 | 16.43 / 54.42 | 16.78 / 54.95 |
| 21 | 10 | 609 / 611 | 61.06 / 110.72 | 57.73 / 104.34 | 415 / 194 | 18.59 / 59.10 | 19.11 / 57.01 |
| 21 | 25 | 543 / 545 | 141.02 / 210.10 | 139.37 / 193.23 | 389 / 154 | 22.97 / 70.18 | 23.03 / 68.03 |
| 08 | 1 | 1444 / 1711 | 11.12 / 35.67 | 10.73 / 35.79 | 766 / 678 | 9.11 / 35.05 | 9.42 / 39.72 |
| 08 | 5 | 1430 / 1697 | 30.33 / 57.95 | 26.73 / 55.82 | 1080 / 350 | 10.91 / 35.60 | 11.37 / 41.19 |
| 08 | 10 | 1414 / 1681 | 60.88 / 90.48 | 52.46 / 84.99 | 1196 / 218 | 11.34 / 37.08 | 13.57 / 40.28 |
| 08 | 25 | 1371 / 1638 | 143.06 / 184.80 | 126.61 / 169.78 | 1207 / 164 | 15.50 / 46.20 | 21.22 / 57.66 |

## Direction and drift

Use the surveyed orientation at launch. Integrate without later registration or corrections until the first gap. All magnitudes are in meters. An empty launch prefix yields no endpoint measurement. The post-study bearing diagnostic uses 10 m windows on the connected launch prefix, in degrees. Adjusting scale cannot fix a heading error.

| Section | Travel | Scope | Horizontal F / R | 3D F / R | Adjusted horiz. F / R | Adjusted 3D F / R | Bearing F | Bearing R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 | 268.412 | partial | 13.764 / 15.412 | 16.772 / 16.092 | 13.728 / 15.408 | 16.749 / 16.099 | 2.806 / 5.771 | 3.316 / 6.668 |
| 18 | 96.275 | partial | 0.470 / 0.787 | 2.293 / 1.224 | 0.104 / 0.708 | 2.251 / 1.185 | 0.263 / 0.633 | 0.562 / 1.341 |
| 12 | 557.096 | complete | 56.907 / 43.941 | 103.257 / 57.206 | 56.812 / 43.528 | 102.818 / 56.790 | 6.982 / 12.347 | 5.635 / 9.747 |
| 20 | 290.627 | complete | 10.705 / 12.395 | 11.030 / 12.563 | 10.483 / 12.239 | 10.819 / 12.412 | 2.300 / 2.677 | 2.543 / 3.575 |
| 22 | 124.739 | complete | 1.270 / 0.791 | 3.095 / 2.381 | 1.183 / 0.694 | 2.978 / 2.276 | 0.401 / 1.003 | 0.248 / 0.524 |
| 21 | 0.000 | partial | — | — | — | — | — | — |
| 08 | 0.768 | partial | 0.004 / 0.003 | 0.045 / 0.044 | 0.004 / 0.003 | 0.045 / 0.044 | — | — |

The larger lateral errors in the two new prefixes motivated a [new heading check](../sky/PROTOCOL.md) on separate sections. Neither prefix qualified for the continuous-route endpoint gate. On retrospective section 20 the reduced method **would fail** that gate, even with its smaller chord errors. Section 12 also has considerable vertical drift. Magnitudes at the last available frame do not bound errors during a drive.

## Streaming time

This was an offline CPU run on a shared Apple M4 laptop with one thread per numerical library. Four clips of 16 successive intervals per section give 448 observations per reader per order. The first interval includes reader construction and the first image. The clock covers the reader, feature detection, stereo search, pose, window refinement and bookkeeping. It excludes archive I/O, decoding and scoring. Both orders returned exactly the same numerical outputs. The columns give median / p95, maximum, mean and counts at or above 100 ms. Neither reader reached 200 ms.

| First reader | Section | F (ms) | R (ms) | Max F / R | Mean F / R | ≥100 ms F / R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F | 04 | 81.92 / 124.18 | 35.88 / 47.49 | 155.91 / 58.73 | 85.51 / 36.69 | 5 / 0 |
| F | 18 | 79.02 / 103.05 | 36.47 / 54.56 | 141.79 / 59.78 | 80.03 / 37.58 | 4 / 0 |
| F | 12 | 70.73 / 106.61 | 33.32 / 43.26 | 120.16 / 57.39 | 73.39 / 34.19 | 4 / 0 |
| F | 20 | 84.39 / 123.61 | 36.86 / 56.88 | 165.01 / 71.78 | 87.42 / 38.86 | 4 / 0 |
| F | 22 | 69.34 / 104.82 | 32.42 / 47.19 | 128.47 / 61.72 | 72.20 / 33.96 | 5 / 0 |
| F | 21 | 81.98 / 117.27 | 38.01 / 56.55 | 153.11 / 74.10 | 81.32 / 38.00 | 5 / 0 |
| F | 08 | 78.71 / 117.25 | 37.21 / 52.49 | 156.59 / 78.26 | 82.18 / 38.44 | 11 / 0 |
| F | All | 78.59 / 115.81 | 35.88 / 52.39 | 165.01 / 78.26 | 80.29 / 36.82 | 38 / 0 |
| R | 04 | 81.50 / 115.59 | 35.03 / 52.41 | 138.27 / 61.52 | 82.60 / 37.11 | 4 / 0 |
| R | 18 | 82.75 / 119.88 | 36.46 / 52.11 | 145.13 / 60.67 | 83.53 / 37.29 | 5 / 0 |
| R | 12 | 70.26 / 97.47 | 30.44 / 45.70 | 111.32 / 53.20 | 72.25 / 32.22 | 3 / 0 |
| R | 20 | 77.46 / 113.63 | 35.43 / 46.48 | 129.07 / 57.46 | 80.39 / 36.30 | 4 / 0 |
| R | 22 | 65.27 / 107.12 | 31.50 / 49.02 | 146.00 / 57.56 | 71.34 / 32.71 | 7 / 0 |
| R | 21 | 69.83 / 109.25 | 34.03 / 48.70 | 148.27 / 65.77 | 70.72 / 34.23 | 4 / 0 |
| R | 08 | 73.71 / 106.61 | 32.95 / 48.83 | 124.20 / 65.99 | 74.11 / 34.62 | 4 / 0 |
| R | All | 75.48 / 110.53 | 34.05 / 50.83 | 148.27 / 65.99 | 76.42 / 34.93 | 31 / 0 |

## Run it again

From the repository root, follow the [native build and environment setup](../../../tools/rover_lab/trails_review.md#check-the-build). Set `RAW` to a directory containing the original `rover-traverse-logs.zip` and `grey-rectified-512x384-sNN.zip` archives for all seven sections. Keep them zipped. Section identities are checked in [source.py](../window/source.py) and [record.py](record.py). Each recording pass uses only camera inputs and timestamps. Survey data enter the separate measurement pass. An exact replay can take hours on a laptop.

```bash
set -e
: "${RAW:?point RAW at the original archives}"
T="$(mktemp -d)"
prefix=stereo_odometry.trails
key=98a5780007edff9285d774489b6817f919a0c8a7c72ee67d746e4bf2ace5477d
for check in "" --verify
do
    python -m "$prefix.record" "$RAW" "$T/obs" 22 21 8 $check
    python -m "$prefix.measure" "$RAW" "$T/obs" "$T/scale.json" $check
    cmp "$T/scale.json" experiments/stereo_odometry/trails/development.json
done
for check in "" --verify
do
    python -m "$prefix.record" "$RAW" "$T/obs" 4 18 12 20 $check
    python -m "$prefix.measure" "$RAW" "$T/obs" "$T/scale.json" \
        --score "$T/reports" --digest "$key" --numbers 4 18 12 20 22 21 8 $check
    python -m "$prefix.drift" "$RAW" "$T/obs" "$T/drift.json" $check
done
python -m "$prefix.timing" "$RAW" "$T/clips.json" "$T/a.json" reference
python -m "$prefix.timing" "$RAW" "$T/clips.json" "$T/b.json" reduced --verify
for check in "" --verify
do
    python -m "$prefix.verdict" "$RAW" "$T/obs" "$T/scale.json" "$T/reports" \
        "$T/clips.json" "$T/a.json" "$T/b.json" "$T/verdict.json" --expected "$key" $check
done
```

The development comparison is intentionally exact. A different OpenCV build, compiler or processor may change floating-point results. Preserve disagreements as a separate run. Never replace the pinned selection to clear a check. Here the two timing orders shared output identity `657c79601536eb0d4e6df5045bce60d074b5235e9ff3f11b4d641799769bc0d1`. The original verdict including those wall times was `6f6a5b830d52eda09e85781e54734697057ae0f264fde8159151b5cb7470e6e2`. New timings should differ.

# What the faster terrain detector changes

[Protocol](PROTOCOL.md) · [Reproduction](README.md) · [What was trained](../../experiments/single_survey/README.md)

**The fast path is suitable for offline comparison. Keep a reference implementation and budget time for rechecks.** These wall times start at an already decoded 192 × 120 disparity array. They end at two masks. They exclude stereo correspondence, camera and bus latency, planning, actuation and watchdogs. The hardware was a shared Apple M4 laptop running other experiments. Measure the entire chain on the intended computer.

## One image to two masks

Each entry is median / 95th percentile milliseconds for 256 consecutive ordinary test cases. The repeat uses the same cases and a separate clock measurement. The first two columns use NumPy to evaluate the networks. The graph column uses OpenCV 4.11 on CPU and the C++ feature extractor. The timing code requested one thread. On this build, Apple's GCD backend reported ten. This does not measure how many actually ran. See the [serial repeat](../../experiments/study_io/CAMERA.md). Each timing includes both support and obstacle masks, even for rejected images.

| Method | Python | C++ projection | C++ and graph | Graph repeat |
|---|---:|---:|---:|---:|
| Existing geometry | 3.12 / 4.73 | 0.32 / 0.81 | — | — |
| Tuned geometry | 6.16 / 8.76 | 0.52 / 1.03 | — | — |
| Measured context | 11.22 / 14.77 | 5.69 / 8.29 | 1.76 / 2.98 | 1.68 / 3.00 |
| Ray context | 11.34 / 15.09 | 5.83 / 8.21 | 1.93 / 3.18 | 1.94 / 3.14 |
| Local | 7.41 / 9.89 | 1.88 / 2.92 | 0.88 / 1.48 | 0.87 / 1.58 |

Across all 4,096 original scenes the C++ features produced **identical** half-precision inputs, abstentions, measured masks and NumPy decisions. Two graph predictions each added one false cell. The changes were on ordinary image 1635 for ray context and corrupted image 76 for local. The third model had no changes. Neither affected image fell inside the 256 timing cases. The largest graph score shift was about 0.000012. Small absolute error alone cannot certify a thresholded result.

## A second pass when scores are close

When any graph score is within 0.0001 of the model's cutoff, rerun the whole reference from the input. This empirical rule followed the original comparison. The raw and checked versions were both evaluated on another 4,096 scenes, across all three models. The recheck produced zero changed decisions and zero changes in support on both sets. Even the unchecked graphs had no changes on the second set. This provides a useful replication, with limited evidence on rarer disagreements or other processors.

| Model | Rechecks on original / 4,096 | On fresh / 4,096 | Fresh ordinary time | Repeat | Median when triggered, both runs |
|---|---:|---:|---:|---:|---:|
| Measured context | 21 | 20 | 2.26 / 5.21 | 2.19 / 3.89 | 19.54 and 18.23 |
| Ray context | 23 | 20 | 2.10 / 5.29 | 2.01 / 3.64 | 18.91 and 19.06 |
| Local | 24 | 23 | 1.09 / 1.98 | 1.07 / 2.03 | 11.27 and 12.28 |

Only three measured-context cases activated during the two identical 256-image timing sequences. No ray-context or local case activated there. The last column therefore comes from a separate diagnostic measuring **every triggered case** in the full fresh set, each preceded by a reference comparison. The slowest observed ray-context call across these two targeted runs took 30.94 ms. Twenty cases cannot establish a hard maximum. A missed deadline or unavailable image should stay unavailable to downstream review.

The unmodified full comparison has SHA-256 `433837b4f1bc0ed12f5a9027db2b1ea5f84d790317b5cd76d5d84961856e3a9e`. The original and fresh recheck files have identities `a459fe771fc4df26ea4dd2a2cf93c577a1cda2a04603d1a347149db777173d04` and `2ca92daf8b803be169b403a341341ba30fdfcd4216bd1badfc84e265d3639f43`.

# The receiving search gave identical results with less CPU work

Both alternatives reproduced **117 complete optical measurements byte for byte**, including every optical response, slide decision and measured uncertainty. On the [registered matched windows](PROTOCOL.md) the prefix implementation saved a mean 20.79 ms of CPU time per review [20.18, 21.42]. The optional interpolation cache saved 24.80 ms [24.20, 25.47]. The reference and both alternatives ran in rotating order on one host thread, starting from the same decoded inputs. Intervals use 4,000 paired resamples of whole starts.

## Runtime and memory

Each cell gives median / 95th percentile milliseconds. The stress checks are excluded from timing.

| Group and clock | Original | Prefix | Cached maps |
| --- | ---: | ---: | ---: |
| Matched CPU, 30 bursts | 111.49 / 114.01 | 91.08 / 92.42 | 86.69 / 88.77 |
| Matched wall | 112.19 / 114.89 | 91.68 / 93.18 | 87.33 / 89.47 |
| Shifted CPU, 39 bursts | 112.78 / 162.40 | 92.11 / 126.37 | 88.33 / 121.96 |
| Shifted wall | 113.58 / 163.64 | 92.87 / 127.87 | 88.97 / 123.72 |

Mean paired CPU savings in shifted imagery were 24.01 ms [21.13, 27.37] for the prefix and 28.43 ms [26.00, 31.14] for cached maps. Each alternative used less CPU than the original on all 69 measured bursts. Absolute timings varied, particularly in the shifted group. Neither capture latency nor the physical wait for the release is included.

The original 301 × 301 rotation became 296 × 224. The prefix stores 4,320 bytes of transforms and took 0.29 ms of CPU preparation. All 90 cached transforms passed the probe. Their maps and transforms require 35,808,480 bytes and took 121.96 ms of CPU preparation. Array sizes exclude runtime objects and transient scratch space. The prefix is a practical default for a memory-constrained processor. The additional roughly 4 ms saved per warm review by cached maps could matter in a long-lived process. Use a target-device measurement to decide.

## Exact agreement includes failures

Of 48 fresh matched requests, 18 stayed held and 30 verified transfers produced 16 hits within 5 mm. The nominal observer confirmed 15 hits with zero false confirmations. Of 48 shifted requests, nine stayed held and 39 verified transfers produced 29 hits. The observer confirmed all 29 with zero false confirmations. The 24 non-targets stayed held. There were no mechanical refusals, unintended contacts, grip losses, wrong-tool proposals or other transfer failures.

The other 48 comparisons reused the first eight available bursts per target group, three ways each. A one-camera shift produced 16 disagreements. A missing second eye produced 16 unavailable estimates. A shared 8 mm shift left 16 available measurements including **one false confirmation**. On matched index 3 the actual distance was 6.143 mm and the shared shift produced 4.029 ± 0.646 mm. All implementations reproduced that error. Independent [reference evidence](../release_reference/RESULTS.md) remains important.

The deterministic report binds the optical thresholds, depth, poses, search and tool geometry to this simulation. Successful equality on this OpenCV 4.11.0 build is a local result. Repeat the [tests and paired check](README.md#reproduce) after library or device changes.

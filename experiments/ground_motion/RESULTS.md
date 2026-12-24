# A reliable improvement on stripes needs both sources

[Protocol](PROTOCOL.md) · [Replay](README.md) · [Recorded example](../../tools/rover_lab/floor_motion.md) · [Rare-event study](../slip_recovery/PROTOCOL.md)

The geometric hypothesis did not hold up in the primary comparison. On 256 new striped drives the mean five-second endpoint error of direct alignment was **19.2 mm higher** than that of the earlier stereo model (paired 95% interval −7.0 to +49.4 mm). It made 162 endpoints better and 94 worse. A few very large errors matter. Median error was 67.2 mm, p95 was 501 mm and the worst reached 1.55 m. Good results on the earlier 15 selected failures did not predict that tail.

The development-selected dual model combined both sources and reduced the mean by **65.6 mm** against stereo on the same drives (paired 95% interval 57.6 to 73.7 mm of improvement). The gap narrowed on other surfaces and reversed with a changed mount. Keep both baseline comparisons visible and require an independent calibration and pose check. The [selected failure](../../tools/rover_lab/floor_motion.md) is an example where the combined model still underperforms direct alignment.

## Endpoints

Mean endpoint error in mm. Ordinary uses 384 new commands. Every other row repeats the same 256 combined drives under a different observation condition. No encoder feedback. All missing intervals and bad matches are included. The last columns describe the dual model.

| Exposure | Local | Stereo | Ground | Mono | Dual | Dual p95 | Dual over 80 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 31.9 | 9.4 | 20.4 | 14.4 | 8.5 | 19.6 | 0 |
| Combined | 110.4 | 10.4 | 27.7 | 24.4 | 10.5 | 21.7 | 0 |
| Stripes | 110.4 | 109.7 | 128.8 | 48.1 | 44.1 | 109.9 | 31 |
| Weak contrast | 110.4 | 21.9 | 75.4 | 41.4 | 19.4 | 60.6 | 8 |
| Blur and misregistration | 110.4 | 47.8 | 133.6 | 56.4 | 38.2 | 104.2 | 25 |
| Missing eight pairs | 110.4 | 42.1 | 43.6 | 42.7 | 40.7 | 92.2 | 23 |
| No images | 110.4 | 110.4 | 110.4 | 110.4 | 110.4 | 185.1 | 149 |
| Raised mount | 110.4 | 10.9 | 113.5 | 108.0 | 19.3 | 33.0 | 0 |
| Pitched mount | 110.4 | 21.9 | 123.0 | 103.0 | 35.1 | 54.3 | 5 |
| Stripes and raised | 110.4 | 107.6 | 174.6 | 117.6 | 104.8 | 177.9 | 176 |
| Stripes and pitched | 110.4 | 105.9 | 227.2 | 72.9 | 82.2 | 169.4 | 111 |

For stripes the old stereo model had 152 misses above 80 mm, direct geometry 103 and the mono model 32. None of the 12,800 ground intervals on these drives was marked unavailable. A returned displacement can still be wrong. In 663 intervals the stereo path lacked an estimate. With eight consecutive image losses both sources fell back together for nine intervals per drive. With total camera loss they both reproduced the local trajectory.

Differences against stereo are small on nominal gravel. On the ordinary set dual improved the mean by 0.92 mm (interval 0.47 to 1.36 mm). In the combined mechanical challenge its difference was +0.08 mm (interval −0.66 to +0.79 mm). A 50 mm hidden camera lift on stripes gave a difference of −2.8 mm (interval −11.5 to +5.9 mm), yet increased the count over 80 mm from 152 to 176. Report the threshold and the mean separately. These distances are for a five-second simulation with a nominal height and flat ground.

## Scale estimates

The fixed radius for dual was 65.1 mm. The pooled ratio scales each predicted error independently. The conditional ratio is chosen by the observed image loss and texture group. The table counts endpoints within each radius. The last column counts actual errors above 80 mm among conditional radii no larger than 80 mm.

| Exposure | Fixed | Pooled | Conditional | Conditional mean radius | Narrow misses / narrow |
|---|---:|---:|---:|---:|---:|
| Ordinary (384) | 384 | 378 | 378 | 25.7 mm | 0 / 384 |
| Combined (256) | 256 | 255 | 255 | 36.5 mm | 0 / 256 |
| Stripes | 214 | 231 | 230 | 83.5 mm | 11 / 158 |
| Weak contrast | 244 | 247 | 246 | 46.4 mm | 7 / 246 |
| Blur and misregistration | 210 | 240 | 240 | 84.3 mm | 5 / 130 |
| Missing eight pairs | 210 | 229 | 254 | 154.8 mm | 0 / 22 |
| No images | 63 | 248 | 252 | 450.2 mm | None offered |
| Raised | 256 | 254 | 254 | 35.8 mm | 0 / 256 |
| Pitched | 249 | 158 | 157 | 40.0 mm | 4 / 253 |
| Stripes and raised | 52 | 81 | 69 | 78.3 mm | 110 / 163 |
| Stripes and pitched | 106 | 168 | 158 | 97.1 mm | 48 / 101 |

These failures rule out using the estimated radius as a drive permit. A mismatch between the declared camera and reality can preserve the appearance of a good match. Run the [stationary check](../../tools/rover_lab/camera_setup.md) before interpreting any measured displacement. Confirm the floor assumptions and verify against an independent reference on the actual machine.

The two trained networks, development choice and scored report were regenerated on the same CPU stack. Choice SHA-256 `60892cf6667d5456fd5278c828d35a0e0d4e4be18e1360160a1342bd905470bd`. Score SHA-256 `355fdd310ada69bfd68fb26d897e6a37f188c7586d74cc99c9cb3027252d0a10`.

## Streaming time and numerical agreement

[The benchmark](bench.py) rerendered 16 drives in each of 11 conditions. Four online readers processed the same 8,800 intervals, with balanced order and each reader retaining its own history. Stereo uses the earlier stereo model. Mono uses the new single-camera model. Native puts the C++ alignment in the same mono path. Dual combines native ground alignment and stereo. Wall times include gyro integration and processing of in-memory pixels. They exclude image delivery, rendering, planning, middleware and actuation. This Apple M4 laptop was running other training and simulation work during both passes. The two timing runs had changing load. Use the distributions as host measurements only.

The table covers 7,856 intervals with both consecutive exposures present. Times are milliseconds. The overrun count compares each update with a 100 ms interval.

| Path | Median | p95 | p99 | Max | Over 100 ms | Repeat median | Repeat p95 | Repeat over 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stereo | 35.10 | 64.63 | 78.05 | 127.98 | 2 | 30.22 | 55.68 | 3 |
| Mono | 4.53 | 30.00 | 44.96 | 87.51 | 0 | 3.95 | 24.44 | 0 |
| Native | 2.98 | 24.56 | 37.94 | 90.92 | 0 | 2.77 | 21.68 | 0 |
| Dual | 40.95 | 72.47 | 86.73 | 133.64 | 15 | 35.45 | 61.57 | 1 |

The median ratio of mono time to native time on the **same** updates was 1.47× and 1.43× on the two runs. A further 944 intervals included missing inputs. No path exceeded 100 ms on those intervals. A fast fallback can still miss actual translation. Even the fastest measured processing path needs a new timing test with physical cameras, clock uncertainty, target load and a separate delivery budget.

Native and portable mono paths gave identical streamed output digests for all drives. All online estimates had the same availability flags as their batch references. Across all four paths the largest discrepancy was below 1.21 × 10⁻⁷ in any pose component, 3.28 × 10⁻⁷ in velocity and 1.61 × 10⁻⁶ in the weights. The second run exactly reproduced the numerical report. SHA-256 `67ebd20011b0d55d15c6cd4fdef577ad201fb6acf84fa9280f7e0d802ddae1e2`.

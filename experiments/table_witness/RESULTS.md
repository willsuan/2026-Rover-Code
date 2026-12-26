# Correcting a shared camera error on a simulated bench

**The surveyed reference recovered 14 transfers and lost five on 144 new starts with biased calibration.** Verified placements within 5 mm rose from 26 to 86. All 11 recorded contacts disappeared. Correct camera metadata needed no adjustment and the additional checks preserved every nominal decision.

The result depends on mechanically independent references. Deliberately moving all ten marks together produced 96 confidently wrong estimates in 96 separate camera tests. Keep the reader as a diagnostic for investigating a suspected change. The file reader never applies a correction.

[Study design](PROTOCOL.md) · [Recording and reproduction](README.md) · [Published digests](SHA256SUMS)

## Paired physical simulation

Both cameras reported the same translation error of 6–14 mm and heading error of up to 2°. The image arrays, targets, tool and physical properties were identical across compared methods on a start. Corrections used one prior grayscale 640 × 640 exposure per eye of a plate and two independent marks. This is extra information and requires a separate surveyed fixture. Every subsequent pickup decision used the earlier five- or nine-frame RGB-D reader. Alternative calibrations can change the grip, placement and refusal decision.

Each row includes **all 144 target requests**. Verified means a visible contact, successful free-tool physics, no unintended contact and independent release evidence. In these rows, each non-held request entered physics. No grip loss or mechanical refusal was observed. The separate 72 non-targets all remained held by every method.

| Condition | Holds | Transfers verified | Within 5 mm | Within 10 mm | Contacts | Other failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal, with or without checks | 49 | 95 | 84 | 85 | 0 | 0 |
| Shared shift, uncorrected | 46 | 87 | 26 | 62 | 11 | 0 |
| Shared shift, hold every review | 144 | 0 | 0 | 0 | 0 | 0 |
| Shared shift, one-eye correction | 48 | 96 | 85 | 86 | 0 | 0 |
| Shared shift, two-eye correction | 48 | **96** | **86** | **87** | **0** | 0 |
| Registration plate moved, fit without witnesses | 43 | 79 | 27 | 64 | 21 | 1 |
| Registration plate moved, require witnesses | 144 | 0 | 0 | 0 | 0 | 0 |
| Tilt, with or without planar marks | 65 | 79 | 67 | 69 | 0 | 0 |
| Tilt, also require range plane | 144 | 0 | 0 | 0 | 0 | 0 |

Relative to uncorrected shared drift, completed transfers changed by **+6.25 percentage points** (95% paired interval +0.69 to +12.50). Contacts changed by −7.64 points (−11.81 to −3.47). Within 5 mm there were 61 gains and one regression, +41.67 points (+33.33 to +50.00). Within 10 mm there were 31 gains and six regressions, +17.36 points (+9.72 to +25.00). All intervals use 4,000 paired resamples of whole starts.

Zero contacts in 96 corrected attempts still permits a one-sided 95% binomial upper bound of 3.07% per attempt under an independent, fixed-rate assumption. This is no estimate of hardware reliability. The 95th percentile error of verified releases was still 12.97 mm. The appearance of one more verified transfer than with nominal calibration reflects decision sensitivity. No gain over correct surveyed metadata is established.

The two-eye correction used 21 long bursts and 123 short ones, exactly as many of each as the uncorrected group. Both consumed a mean 5.58 tool exposures per eye. The extra reference images are separate. The one-eye control used just the first reference image while retaining both RGB-D views. It verified the same 96 transfers and fell short by one 5 mm hit. Adding the 1 mm synthetic uncertainty limit or the extra range-plane requirement left every shared-shift outcome unchanged.

## Can the witnesses distinguish a moved plate?

With a shifted plate and correct metadata, the plate-only fit created bad transforms. It suffered 21 obstacle contacts and one independent `no_support` stop at index 66. The independent witnesses disagreed on all 144 starts. Holding all requests excluded those incidents and cost 79 otherwise verified transfers relative to the unchecked fit. The reader has no way to tell which physical component moved. Inspecting the fixture and repeating the survey would be necessary.

With a 0.75° tilt, the planar marks alone called 137 of the 144 target setups consistent. A direct plane fit rejected all 144 in both eyes. This also cost 79 verified simulated transfers, with zero contacts observed before that veto. On the same 144 starts and 72 non-targets, both eyes passed the extra plane check with nominal or common-shift metadata. A synthetic 6 mm increase in axial depth failed the center-height test in both cameras in all 216 starts. Removing one depth view stopped every pair for missing support. The latter two tests did not execute the arm.

## Camera-only tests and uncertainty

The calibration used 192 independent accepted fits. The 184th ordered residual set the constant radius to 0.186 mm and the multiplier on the variable scale to 0.541. The test below used **96 other pairs per condition**, with the same fixtures across conditions. An error here is the largest remaining localization error over a 250 mm radius disk. Tilt uses a sampled 3D grid. The numbers describe calibration before grasping. They are separate from delivery errors.

| Condition | Held | Median / p95 residual mm | Above 5 mm | Covered by fixed / variable radius |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 0 | 0 / 0 | 0 | 96 / 96 of 96 |
| Common shift | 0 | 0.091 / 0.191 | 0 | 90 / 91 of 96 |
| Common shift, dim illumination | 8 | 0.135 / 0.279 | 0 | 64 / 84 of 88 |
| Common shift, three misplaced IDs | 0 | 0.133 / 0.275 | 0 | 73 / 78 of 96 |
| Common shift, missing witness | 96 | — | — | — |
| Common shift, 160 px image enlarged | 96 | — | — | — |
| Shift on the first camera only | 96 | — | — | — |
| Registration plate moved alone | 96 | — | — | — |
| All references moved together | 0 | **14.223 / 20.199** | **96** | **0 / 0 of 96** |
| Tilt, planar check only | 0 | 3.436 / 3.639 | 0 | 0 / 0 of 96 |

The original shared error had median 14.212 and p95 20.169 mm across the disk. The variable radius after correction had median 0.182 and p95 0.221 mm. In dim light the median radius widened to 0.249 mm and covered 84 of the 88 accepted fits. With three misplaced marks the variable radius covered only 78 of 96. Agreement within the fixture cannot detect movement shared by the fixture itself. Even the stricter 1 mm rule accepted all 96 common fixture movements.

The one-eye correction left more than 5 mm error in the other camera for every single-camera perturbation. The plate-only control with no independent witnesses admitted all 96 plate movements and exceeded 5 mm on each. The two-eye and witness checks caught those distinct failures. Upscaling a 160 × 160 grayscale image led to 87 missing plates, eight missing witnesses and one inconsistent fit. This result requires genuinely higher-resolution captures.

## Timing and replays

Single-thread timing on 36 common-shift starts followed one warmup. Values below are median / 95th percentile milliseconds from decoded arrays. The check total combines marker decoding, registration and plane measurement. The full total also includes the calibrated grip decision. Camera waiting, file access, loading, rendering and physical simulation are excluded.

| Work | CPU ms | Wall ms |
| --- | ---: | ---: |
| Markers and registration | 41.31 / 66.46 | 49.37 / 84.21 |
| Range planes | 9.20 / 12.38 | 10.14 / 17.93 |
| Both checks | 50.47 / 76.05 | 60.42 / 96.98 |
| Grip alone | 171.50 / 304.88 | 225.76 / 365.05 |
| Full decision | 229.42 / 360.85 | 297.02 / 442.54 |

Use the [individual example command](README.md#reproduce-the-comparisons) with the condition and original index. These cases were selected after scoring.

- `common` 37 has an uncorrected handle contact at 2,294 ms. The corrected transfer verified at 2.07 mm. The camera reference error over the disk fell from 20.57 to 0.087 mm.
- `common` 3 completed uncorrected at 10.44 mm. Corrected and nominal observations both rejected the lever. In `common` 5 all three readers declined it.
- `moved_plate` 15 contrasts a right-pad strike at 1,794 ms with an independent mismatch refusal. The nominal transfer verified at 1.45 mm.
- `tilt` 1 shows the cost of withholding. The planar fit passed and the simulated transfer verified at 2.35 mm. The independent range-plane check declined it.

Only the synthetic evaluator uses known transforms for error measurement and can substitute the estimated transform in a simulated trial. A real installation would need an independently measured survey, locked mounts, synchronization, calibrated native images and evidence that neither the witnesses nor the arm base moved.

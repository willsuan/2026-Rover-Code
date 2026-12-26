# Stationary-camera grasp results

[Reproduce](README.md) · [First comparison](PROTOCOL.md) · [Pad evidence](CONFIRMATION.md) · [Release experiment](PRECISION.md)

Each comparison uses paired synthetic RGB-D captures and a free-load rigid-body simulation. The previous color search is rerun on the same scenes. A verified transfer requires a visible contact point, completed physics, no flagged unintended contact and a separate release witness. Every hold, physical refusal, lost grip and failed verification remains in the denominator. Intervals use 4,000 paired whole-scene bootstrap replicates. They describe variation in this generator and do not cover real-world calibration or unmodeled dynamics.

## Can a stationary tool be reconsidered?

**Yes, with a contact penalty.** In high dropout with a small obstruction, the guarded search verified 212 of 360 transfers versus 143 for the earlier color search. The paired change was **+19.17 percentage points** (95% interval +15.28 to +23.33). It retained all 143 earlier deliveries and added 69. It also added five pad strikes, increasing contacts from four to nine (+1.39 points, interval +0.28 to +2.78). Both approaches lost the same eight grips. A higher completion count alone would hide this tradeoff.

The table gives earlier → guarded counts. The longer burst column gives scenes using nine exposures per eye. Every other scene used five for its decision. The hardware and capture budget stay the same.

| Group | Trials | Longer burst | Holds | Entered physics | Verified | Contacts | Lost grips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 360 | 326 | 205 → 131 | 155 → 229 | 143 → 212 | 4 → 9 | 8 → 8 |
| Low or thin | 240 | 221 | 151 → 110 | 86 → 127 | 72 → 113 | 0 → 0 | 14 → 14 |
| Solid layouts | 216 | 190 | 142 → 99 | 74 → 117 | 71 → 114 | 0 → 0 | 3 → 3 |
| Mixed appearances | 288 | 47 | 50 → 44 | 238 → 244 | 225 → 231 | 0 → 0 | 13 → 13 |
| Non-targets | 432 | 0 | 432 → 432 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |

Three low or thin cases per method exceeded the fixture bounds before physics. The paired changes in verified transfers were +17.08 points on low or thin (12.50 to 21.67), +19.91 on solid (13.89 to 25.93) and +2.08 on mixed (0.69 to 3.82). The solid results include 47 gains and four regressions. The other two groups lost no previous deliveries. On zero-contact groups, the nominal one-sided 95% binomial upper limits for contact per guarded motion were still 2.33%, 2.53% and 1.22%, respectively. The samples do not establish safety.

All five extra contacts occurred while retrying an initially unstable selection. The right pad struck at 1,520 ms, 1,224 ms and 1,688 ms on seeds 1280030159, 1280031036 and 1280031076. The left pad struck at 1,616 ms and 1,528 ms on 1280031141 and 1280031142. These cases motivated a second experiment on fresh seeds.

### Which parts mattered?

Cells report **verified / unintended contact / grip loss**. Each method used the same exposure decisions and the same input frames per case. None proposed moving a non-target.

| Method | Small, 360 | Low or thin, 240 | Solid, 216 | Mixed, 288 |
| --- | ---: | ---: | ---: | ---: |
| Original color search | 143 / 4 / 8 | 72 / 0 / 14 | 71 / 0 / 3 | 225 / 0 / 13 |
| Fixed joint filter, forward retries | 212 / 9 / 8 | 113 / 0 / 14 | 117 / 0 / 3 | 231 / 0 / 13 |
| Guarded, forward retries | 212 / 9 / 8 | 113 / 0 / 14 | 114 / 0 / 3 | 231 / 0 / 13 |
| Temporal mean, both directions | 245 / 9 / 10 | 131 / 0 / 18 | 135 / 0 / 5 | 238 / 0 / 13 |
| Learned gate, both directions | 252 / 9 / 10 | 133 / 0 / 19 | 133 / 0 / 5 | 238 / 0 / 13 |
| Recheck clearance with per-ray estimates | 252 / 9 / 11 | 137 / 0 / 21 | 147 / 0 / 5 | 239 / 0 / 14 |
| Recheck with local averaging | 275 / 8 / 11 | 148 / 0 / 24 | 148 / 0 / 5 | 243 / 0 / 13 |
| Recheck with fixed joint filter | 284 / 8 / 12 | 155 / 0 / 24 | 152 / 0 / 4 | 243 / 0 / 13 |
| Recheck with learned filter | 284 / 8 / 12 | 155 / 0 / 24 | 149 / 0 / 4 | 243 / 0 / 13 |

The recovery comes mainly from reconsidering the measured shaft and testing alternative points. The learned gate had no delivery advantage over the fixed joint filter in this study. It lost three solid-layout deliveries relative to that filter. Rearward retries and smoothing the approach check brought back additional deliveries with additional grip losses. For example, switching from guarded to the learned clearance recheck gained 42 low or thin deliveries while losing ten extra grips. Even among verified deliveries, the small-block 95th percentile of center error increased from 21.19 mm for the original search to 27.00 mm for guarded search. This prompted a separate placement comparison.

## Can two views catch more of the pad strikes?

On 384 separate unobstructed high-dropout captures, 299 had a supported nine-frame guarded grip. The 270th ordered score gave limits of 3.851 for appearance and 4.331 for combined evidence. The following transfer results use another 1,008 independent scenes.

**The nominal small-block result improved with the extra veto.** Versus the original search, corroborated pickup gained 52 verified deliveries, gave up 18, prevented five contacts, added none and prevented two losses. On all 360 trials that is +9.44 points for delivery (95% interval +5.00 to +13.89), −1.39 points for unintended contact (−2.50 to −0.28) and −0.56 points for lost grip (−1.39 to 0.00).

Each cell reports **verified / contacts / losses**. Two small and two low or thin proposals per main method stopped before entering physics. Original → corroborated holds were 195 → 168 for small, 99 → 88 for low or thin, 88 → 77 for solid and 27 → 26 for mixed. All methods held every one of the 216 non-targets.

| Method | Small, 360 | Low or thin, 144 | Solid, 144 | Mixed, 144 |
| --- | ---: | ---: | ---: | ---: |
| Original search | 145 / 9 / 9 | 40 / 0 / 3 | 55 / 0 / 1 | 115 / 0 / 2 |
| Guarded | 206 / 11 / 9 | 63 / 0 / 3 | 81 / 0 / 1 | 118 / 0 / 2 |
| Paired appearance veto | 173 / 5 / 7 | 48 / 0 / 3 | 63 / 0 / 1 | 114 / 0 / 2 |
| Corroborated veto | 179 / 4 / 7 | 51 / 0 / 3 | 66 / 0 / 1 | 116 / 0 / 2 |
| Both retry directions | 240 / 12 / 20 | 85 / 0 / 7 | 91 / 0 / 3 | 120 / 0 / 2 |
| Both directions with veto | 207 / 4 / 18 | 73 / 0 / 7 | 76 / 0 / 2 | 117 / 0 / 2 |
| Learned clearance recheck | 263 / 11 / 18 | 102 / 0 / 7 | 104 / 0 / 2 | 122 / 0 / 2 |
| Recheck with veto | 224 / 4 / 14 | 85 / 0 / 7 | 84 / 0 / 1 | 118 / 0 / 2 |
| Recheck, veto and no new rearward retry | 196 / 4 / 7 | 62 / 0 / 3 | 75 / 0 / 1 | 116 / 0 / 2 |

Against guarded alone, the veto gave up 27 successful small-block deliveries while blocking all seven nine-frame pad strikes and two grip losses. It never changed the five-frame decisions. The four remaining contacts were the handle or head striking near placement at 5,938 to 6,226 ms on seeds 1281100089, 1281100246, 1281100291 and 1281100330. A test limited to the pad region cannot catch that hazard.

**A color change defeated the extra screen.** Changing only the paired appearance pattern while holding every prior measurement and action fixed increased retained small-block proposals from 175 to 209 of 211. The difference was +16.11 points (11.37 to 21.33). All seven previously blocked pad strikes passed the altered detector. These labels refer to the original commanded motions. The test did not rerun the rest of perception under altered images. In the [audit](texture_audit.py), a left-pad strike at 1,216 ms on seed 1281100107 had a score of 9.195 against the 4.331 cutoff. With the changed pattern it scored 2.621. Avoid treating the color veto as reliable across different surfaces.

For the other original → corroborated comparisons, verified delivery rose by 7.64 points for low or thin (2.07 to 13.89), 7.64 for solid (0.00 to 15.97) and 0.69 for mixed (−1.39 to 2.78). The apparent benefit in severe depth loss did little to improve the mixed sample. The smoother ablation gave higher nominal counts, yet it relaxes a measured approach check that produced a demonstrated development strike.

## What did the learned range filter add?

The 445 fitted numbers selected a different convex mixture per supported ray. Training used 1,105,920 draws from 288 scenes and a further 184,320 from 48 development scenes. Each target used eight other synthetic exposures. Epoch 15 of 16 minimized development error. A separate fixed mixture was fitted by constrained least squares on the same training residuals. It assigned 86.08% to the joint filter, 10.20% to color, 3.73% to the wide average and zero to the remaining two kernels.

On **144 independent scenes**, there were 16,840,329 matched ray comparisons across two views and three windows. The table shows squared residuals in the metric disparity coordinate, averaged by scene. These are errors against other noisy exposures. The biased and noisy target prevents interpreting the values as squared error against exact geometry. The structure subset uses a fixed local estimate above 9 mm in magnitude and had adequate support in 140 scenes.

| Estimator | Overall mean squared residual (mm²) | Structure subset (mm²) |
| --- | ---: | ---: |
| Earlier temporal estimate | 35.67 | 35.97 |
| Per-ray average | 34.75 | 35.05 |
| Local average | 20.17 | 58.82 |
| Wide average | 22.22 | 106.40 |
| Fixed color | 18.33 | 26.39 |
| Fixed joint | 18.75 | 21.35 |
| Fitted global mixture | 18.43 | 21.54 |
| Learned local mixture | **15.79** | **19.47** |

The learned mixture improved the whole-scene residual relative to fixed color on all 144 scenes. The mean reduction was 2.54 mm² (95% interval 2.38 to 2.68). Against the fixed joint filter it was 2.97 mm² (2.74 to 3.18).

### A known depth-only disturbance

On 192 separate high-dropout captures, each column below gives the number of stops out of 192. All methods use their own limit from the same stationary calibration split. Only the last four synthetic depth exposures change. RGB stays fixed. The same scene counts once per condition. This is a deliberate fault test, independent of whether a reader would actually continue after five exposures.

| Estimator | No fault | ±0.25° | ±0.5° | ±1° | ±3° | ±0.5° on one eye |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-ray | 3 | 10 | 41 | 148 | 192 | 19 |
| Local | 1 | 15 | 104 | 192 | 192 | 53 |
| Wide | 3 | 4 | 12 | 105 | 192 | 7 |
| Color | 5 | 118 | 191 | 192 | 192 | 186 |
| Joint | 5 | 151 | 192 | 192 | 192 | 191 |
| Global | 5 | 171 | 192 | 192 | 192 | 192 |
| Learned | 6 | **182** | 192 | 192 | 192 | 192 |

At a quarter degree, the learned filter stopped 31 more faults than fixed joint, **+16.15 points** (10.94 to 21.35). It stopped 11 more than the global mixture, +5.73 points (2.60 to 9.38). On unaltered bursts, each comparison included one extra false stop. In the 176 scenes where the original reader requested the longer burst, all three had five false stops. Learned, joint and global detected 168, 140 and 157 of those quarter-degree faults, respectively. These results support the new motion diagnostic in this simulator. Equivalent gains in stationary delivery did not follow.

## Review time

Single-process CPU timing on a shared development host covered 72 saved records after warm-up. All 24 method orders appeared three times. Costs include camera validation and inspection from decoded arrays. They exclude loading the models, fixture generation, waiting for sensor input and physical simulation. The table shows median / 95th percentile in milliseconds. OpenCV parallel regions were disabled after the original ONNX readers were initialized.

| Reader | Five exposures, 41 CPU | Five wall | Nine exposures, 31 CPU | Nine wall |
| --- | ---: | ---: | ---: | ---: |
| Full original comparison | 114.8 / 348.8 | 181.3 / 530.1 | 200.5 / 317.4 | 330.1 / 524.9 |
| Same baseline alone | 84.5 / 207.0 | 134.0 / 309.2 | 142.2 / 221.5 | 252.6 / 358.7 |
| Guarded | 86.6 / 192.1 | 136.4 / 292.4 | 205.8 / 265.1 | 375.8 / 468.0 |
| Corroborated | 86.2 / 200.1 | 131.4 / 297.0 | 245.6 / 295.6 | 414.7 / 503.6 |

The paired median extra CPU for guarded versus the single baseline was 0.23 ms at five and 43.02 ms at nine. These estimates describe offline review on one host. The nine-frame processing alone was longer than the 80 ms of additional simulated camera history. A review must still reject stale measurements before any application to a moving system.

## Can the arm land the same grip more precisely?

**Measuring the handle end improved precision.** Across 672 fresh positive starts, the [per-scene correction](PRECISION.md) increased verified releases within 10 mm from 260 to 307. The primary paired gain was **6.99 percentage points** (95% interval 5.21 to 9.08), with 47 gains and no regressions at that threshold. The comparison held pickup, heading and camera budget fixed. It adjusted the landing on 330 starts. Both policies made the same 344 attempts and verified the same 340 transfers. They held 328 starts, had four pad strikes and lost no grips. All seven policies declined all 216 additional non-targets.

Within 5 mm, the count rose from 149 to 299, a secondary gain of 22.32 points (19.05 to 25.60). The 151 gains came with one regression. On thin obstacle seed 1282101070, a miss of 4.11 mm increased to 6.51 mm. Of the 340 common verified transfers, 286 landed closer, 40 farther away and 14 at the same distance. The mean change was −4.27 mm (−4.80 to −3.77).

| Method, 672 starts | Holds | Fixture refusals | Verified | Within 10 mm | Within 5 mm | Contacts | Lost grips | Median / 95th percentile verified error, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier color search | 303 | 3 | 348 | 278 | 140 | 7 | 11 | 5.66 / 20.02 |
| Corroborated | 275 | 2 | 381 | 285 | 153 | 4 | 10 | 5.80 / 23.35 |
| Both retry directions with veto | 232 | 2 | 415 | 304 | 165 | 4 | 19 | 5.87 / 23.62 |
| Constant anchor and lever veto | 468 | 0 | 201 | 157 | 98 | 3 | 0 | 5.16 / 23.17 |
| Measured lever veto | 328 | 0 | 340 | 260 | 149 | 4 | 0 | 5.57 / 21.36 |
| Same grip, constant correction | 328 | 0 | 340 | 263 | 167 | 4 | 0 | 5.14 / 19.35 |
| Same grip, measured correction | 328 | 0 | 340 | **307** | **299** | 4 | 0 | **2.06** / **14.72** |

The constant correction used the same measured interval and clearance tests. It improved the 10 mm count by only three over the uncorrected lever veto. The measured correction gained another 44 versus the constant (6.55 points, 4.76 to 8.63). This suggests a different correction per scene matters. The four remaining contacts involved pads striking obstacles on seeds 1282100063, 1282100125, 1282100133 and 1282103123. All occurred before the release change.

**The lever veto had a cost.** Relative to trying both directions with the same color screen, the earlier veto prevented 19 losses (−2.83 points, −4.17 to −1.64) and gave up 75 otherwise verified deliveries (−11.16 points, −13.54 to −8.78). It also avoided two fixture refusals. A zero observed loss count does not show a zero loss probability. The release correction recovers precision on retained grips and cannot recover a declined pickup.

| Group | Starts | Verified with either release | Within 10 mm, original → measured | Within 5 mm, original → measured |
| --- | ---: | ---: | ---: | ---: |
| Small | 216 | 91 | 55 → 84 | 35 → 79 |
| Thin or low | 120 | 36 | 22 → 27 | 14 → 26 |
| Solid | 120 | 64 | 51 → 59 | 30 → 59 |
| Mixed | 216 | 149 | 132 → 137 | 70 → 135 |

### How much did learning matter to the center estimate?

The calibrated offset from the observed end to the center was 106.65 mm with the learned range estimate and 106.61 mm with the directly averaged rays. Of 440 eligible proposals, 436 supported both estimates. Mean absolute axial errors on those 436 were 5.694 mm for the calibrated anchor, 0.347 mm for direct rays and 0.342 mm for learned filtering. The estimated difference between learned and direct errors was −0.0048 mm (−0.0100 to +0.0003). The trial gives no clear advantage for learning over direct depth at this endpoint.

The nominal 95% axial interval covered 412 of 437 supported learned estimates, 415 of 436 direct estimates and 432 of 440 anchor estimates. The common agreement and tight intervals are specific to one tool length and this renderer. Changing the handle, camera registration or gripping height would require separate checks.

### Example replays

The placement exporter found `placement-small-17` as the first 10 mm precision gain. The same pickup landed 19.86 mm away with the previous offset and 4.84 mm away after the measured correction. For `placement-small-5`, the simulated earlier attempt lost the tool. The new grip test withheld it because the most rearward plausible lever was −44.13 mm against the −24 mm threshold. These examples illustrate separate decisions. A missing path means the reader withheld its proposal.

## Did better average depth hide small obstacles?

**Yes.** The independent [clean-surface assay](FAULTS.md#clean-synthetic-surfaces) compared the frozen filters with the renderer before noise. With nine exposures in 144 new high-dropout scenes, 6,079,126 of 7,372,800 rays had shared support, including 1,637 of 1,955 visible block-top rays and 23,943 of 28,777 nearby table rays. All scenes contributed to each region. The small blocks were 5–8.5 mm high.

| Estimate | All rays, MSE mm² | Block tops, MSE mm² | Mean block bias mm | Top at least 4 mm | Nearby table at least 4 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior temporal | 16.210 | 15.100 | −0.05 | 76.0% | 15.0% |
| Per-ray | 15.269 | 14.051 | 0.00 | 76.7% | 14.8% |
| Local average | 4.259 | 13.008 | −2.93 | 42.1% | 9.4% |
| Wide average | 6.482 | 27.478 | −4.42 | 15.6% | 24.8% |
| Fixed color | 2.499 | 7.154 | −1.50 | 68.7% | 2.3% |
| Fixed joint | 2.570 | **6.687** | −1.20 | **72.4%** | 1.5% |
| Learned mixture | **0.665** | 19.096 | −3.59 | 33.0% | **0.8%** |

Compared with fixed color, learned filtering reduced whole-frame mean squared error by 1.83 mm² (1.81 to 1.86) and increased error on the tops by 11.94 mm² (10.58 to 13.35). Under camera-fixed color interference the learned result was 0.871 mm² overall and 15.415 mm² on tops. Under constant neutral RGB it was 0.764 and 27.081 mm², with only 11.4% of the supported top samples at least 4 mm. The 4 mm diagnostic describes height estimates, independent of the original contact labels.

The fixed joint filter preserves the tops more reliably while producing more elevated nearby table returns than the learned filter. The learned mixture is useful for the disjoint-burst test. Its smoothed output is unsuitable as the sole source of finger clearance. The main comparisons keep the raw approach check.

## What happened with a disturbed camera?

The [coupled sensor experiment](FAULTS.md) reran every stage before physics. A reader that appeared more productive when fed constant gray instead of color also hit more obstacles. On 144 small-block starts the neutral input gained 12 verified transfers and caused **eight additional contacts**. The contact change was +5.56 percentage points (95% paired interval +2.08 to +9.72). We would retain the measured color check and report a missing channel.

Each cell gives **holds / verified transfers / contacts** followed by **5 mm / 10 mm hits**. Each row uses 144 starts. The color pattern and late depth yaw are separate faults. Combined means both were present. All attempted transfers on these starts either verified or struck an obstacle. No grip was lost. The independent check can only add a veto to the placed reader.

| Scene and condition | Placed | With independent depth check | Neutral RGB control |
| --- | ---: | ---: | ---: |
| Small, nominal | 68 / 74 / 2 · 63 / 65 | 69 / 73 / 2 · 62 / 64 | 48 / 86 / 10 · 75 / 76 |
| Small, pattern | 68 / 73 / 3 · 64 / 66 | 69 / 72 / 3 · 63 / 65 | 48 / 86 / 10 · 75 / 76 |
| Small, yaw | 141 / 3 / 0 · 3 / 3 | 141 / 3 / 0 · 3 / 3 | 140 / 4 / 0 · 3 / 4 |
| Small, combined | 142 / 2 / 0 · 2 / 2 | 142 / 2 / 0 · 2 / 2 | 140 / 4 / 0 · 3 / 4 |
| Mixed, nominal | 56 / 88 / 0 · 82 / 84 | 58 / 86 / 0 · 80 / 82 | 54 / 90 / 0 · 84 / 86 |
| Mixed, pattern | 67 / 77 / 0 · 71 / 73 | 68 / 76 / 0 · 70 / 72 | 54 / 90 / 0 · 84 / 86 |
| Mixed, yaw | 61 / 83 / 0 · 77 / 79 | 62 / 82 / 0 · 76 / 78 | 61 / 83 / 0 · 77 / 79 |
| Mixed, combined | 71 / 73 / 0 · 67 / 69 | 72 / 72 / 0 · 66 / 68 | 61 / 83 / 0 · 77 / 79 |

The original 74 small-block completions fell to 73 with color interference. That small net difference hides 12 gains and 13 regressions, a paired change of −0.69 points (−7.64 to +6.25). Two original collisions involved the handle at 6,030 ms and stem at 6,338 ms. The pattern added a left-pad strike at 1,264 ms on seed 1284100101. The independent depth check prevented none of these contacts. A separate [paired obstacle detector](../ray_hazard/RESULTS.md) also had substantial costs as a veto.

A late ±0.25° shift in depth affected only the last four exposures. On 137 small-block starts that used the longer burst, the reader reported 130 motion stops. Across all 144 starts, verified deliveries fell by 49.31 points (−56.94 to −40.97). The disappearance of collisions accompanies a large loss of coverage. In the mixed group only 18 nominal decisions used the extra images. Every one of those 18 reported a motion stop under the shift. The mixed changes in verification were −3.47 points (−6.94 to −0.69) for yaw alone, −7.64 (−13.19 to −2.78) for the pattern alone and −10.42 (−15.97 to −5.56) for both.

All methods held all 72 non-target starts under each condition. With no image at all, the outage control held all 360 records. The neutral RGB control reuses a color-trained system with a constant input. It cannot establish the performance of a separately trained depth-only system. Each contrast uses 4,000 paired whole-scene resamples. The conditions reuse the same initial scenes and should never be pooled as independent trials.

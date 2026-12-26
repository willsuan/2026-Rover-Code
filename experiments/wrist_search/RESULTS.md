# Turning the wrist recovered placements with the same grip

The [registered comparison](PROTOCOL.md) used a free final tool orientation. Searching for a release position and a wrist turn together improved the number of verified handle centers inside a 5 mm circle. The simplest nine-heading search reached the same 5 mm count as the 41-heading search. The additional endpoint checks reduced the number of recoveries.

## Every requested placement counts

Each cell shows **verified placements within 5 mm / within 1 mm** on 192 new requests per column. An earlier hold, a withheld release, an unverified transfer or a farther landing scores zero. The two cohorts use different starts and obstacle frequencies. Compare methods within each column.

| Selector | Matched | Shifted appearance |
| --- | ---: | ---: |
| Fixed geometry | 107 / 19 | 145 / 19 |
| Moving geometry | 120 / 20 | 156 / 19 |
| Fixed camera | 107 / 86 | 147 / 119 |
| Coarse, nine headings | 122 / 95 | 158 / 127 |
| Limited to 0.25 rad change | 118 / 93 | 158 / 127 |
| Fine, 41 headings | 122 / 95 | 158 / 127 |
| Guarded, primary | 119 / 93 | 156 / 125 |
| Fixed with veto | 107 / 86 | 146 / 119 |
| Guarded with veto | 119 / 93 | 156 / 125 |

Guarded versus fixed improved 12 matched placements and lost none, a gain of **6.25 percentage points** with a 95% paired bootstrap interval of 3.13 to 9.90. It improved nine shifted placements and lost none, a gain of 4.69 points with interval 2.08 to 7.81. Both intervals use 4,000 whole-start resamples. The coarse and fine gains over fixed were 7.81 points [4.17, 11.98] and 5.73 points [2.60, 8.85] respectively for matched and shifted. Those are secondary comparisons. No multiplicity adjustment was made.

Geometric reorientation recovered 13 matched and 11 shifted placements without any learned release correction. The camera correction made the larger difference at 1 mm. That tolerance is a numerical stress test. The simulation does not characterize backlash, arm deflection, camera calibration error or real repeatability to that accuracy.

## Motions, uncertainty and refusals

All methods kept 63 earlier matched holds and 34 earlier shifted holds. Every non-veto selector retained 129 and 158 mechanically verified transfers. The fixed veto withheld another 22 and 12. The guarded veto withheld another 10 and two. All 72 non-target scenes stayed held. Across 300 distinct simulated matched commands and 352 shifted commands there were zero unintended contacts, lost grips, mechanical refusals or other transfer failures. Commands share starts. These are repeated counterfactual simulations and do not establish field safety.

The fixed forecast triggered 22 matched and 12 shifted searches. Guarded changed 12 and ten commands. On those changes the mean absolute turn change was 0.238 and 0.155 rad. The simulated motion took an extra 463 and 223 ms on average. All 22 changed release predictions fell within their existing error radii. That check is conditional on selection and shares the same simulator.

Coarse changed 15 and 12 commands. It added 0.483 and 0.313 rad on average and prolonged those motions by 1,023 and 320 ms. Fine reduced the corresponding changes to 0.410 and 0.142 rad and 855 and 296 ms. One of the twelve shifted coarse changes fell outside the predicted error radius. The guarded perturbations check endpoints only. A collision-free sampled endpoint provides no continuous clearance guarantee.

## Computation

Warm host wall time in milliseconds, median / 95th percentile. The complete path combines the shared preparation and the method's decision on the first 30 starts in each cohort, including holds. The final two columns measure only the release decision on every triggered request. Arrays were already decoded. No capture, physical motion, rendering or ground truth is timed.

| Selector | Complete matched | Complete shifted | Triggered matched (22) | Triggered shifted (12) |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 129.3 / 200.4 | 124.3 / 158.1 | 1.5 / 7.4 | 4.2 / 13.4 |
| Coarse | 129.3 / 201.8 | 124.3 / 158.2 | 4.1 / 10.6 | 6.8 / 19.8 |
| Fine | 131.6 / 204.9 | 124.3 / 158.0 | 12.5 / 34.4 | 19.8 / 55.2 |
| Guarded | 131.9 / 204.9 | 124.3 / 158.2 | 12.1 / 26.2 | 15.7 / 41.8 |

Start with the coarse search when testing this idea offline. Compare the smaller turns from the fine search when motion time or clearance matters. Keep the option to withhold a release that cannot meet the position requirement. Any task with a prescribed heading needs that constraint included in both search and scoring. Before hardware use, check full swept volumes, calibration, controller limits and independent post-release evidence.

## Replay examples

The [reproduction commands](README.md#recreate-the-paired-experiment) save the measured views, predictions, alternative commands and simulated traces. Examples were selected after scoring.

* `wrist-matched-57` reduced the miss from 31.426 mm at the original heading to 2.559 mm with a guarded −0.25 rad turn. Coarse used −0.75 rad and landed 0.888 mm away.
* `wrist-matched-133` needed a +1 rad search limit to change a 44.335 mm miss into a 4.560 mm placement. Guarded rejected that alternative. The veto withheld motion.
* `wrist-matched-55` shows another guarded rejection at a turn limit. `wrist-matched-61` retained a 24.517 mm miss under every executing method. `wrist-matched-1` retained the earlier grasp refusal.

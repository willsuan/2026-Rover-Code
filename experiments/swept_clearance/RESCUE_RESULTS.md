# Should an initial decline trigger another route search?

**Keep the tighter fallback for further experiments.** In 512 new simulated requests the swept policy declined 141. The fallback rescued eight without a measured non-tire strike. A second search reached six more targets but caused two new suspension strikes. That fails the [registered criterion](RESCUE_PROTOCOL.md). Both new strikes occurred on roads the earlier planner would also have declined.

The improvement over fallback was +4.26 percentage points among the 141 declines (95% paired interval +1.42 to +7.80) and +1.17 points over all 512 requests (+0.39 to +2.15). The extra strikes amounted to +1.42 points among declines (0 to +3.55) and +0.39 points over all requests (0 to +0.98). No cutoff was changed after looking at these results.

## What was measured

E and F each have 256 new combined-condition requests. All 512 startup stereo surveys are recorded. The **371 nondeclined requests** receive unchanged actions by design. Their outcome differences are exactly zero but their physical outcomes were never measured here. Consequently, absolute arrival and strike rates below apply **only to the declined subset**. These roads are separate from the [original comparison](RESULTS.md).

The frozen fallback retries an earlier proposal only on a clearance refusal and requires independent checks of support, suspension and tires. Search preserves every fallback start. It permits a limited planar tire overlap on low blocks during a new bounded search, with an independent veto on every suspension shaft, measured support and wheel demand. Strict checks exactly the same newly ranked path using the previous tire veto. Earlier uses the old proposal whenever available and Swept simply keeps the original refusal. Each branch has the same camera noise, motion controller and terminal criteria.

| Block | Method | Original declines | Starts | Still held | Arrivals | Strikes | Unsettled | Arrivals / original declines |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E | Swept | 72 | 0 | 72 | 0 | 0 | 0 | 0.00% |
| E | Earlier | 72 | 25 | 47 | 7 | 3 | 8 | 9.72% |
| E | Fallback | 72 | 4 | 68 | 3 | 0 | 1 | 4.17% |
| E | Strict | 72 | 4 | 68 | 3 | 0 | 1 | 4.17% |
| E | Search | 72 | 14 | 58 | 6 | 1 | 6 | 8.33% |
| F | Swept | 69 | 0 | 69 | 0 | 0 | 0 | 0.00% |
| F | Earlier | 69 | 22 | 47 | 6 | 3 | 4 | 8.70% |
| F | Fallback | 69 | 7 | 62 | 5 | 0 | 0 | 7.25% |
| F | Strict | 69 | 7 | 62 | 5 | 0 | 0 | 7.25% |
| F | Search | 69 | 14 | 55 | 8 | 1 | 1 | 11.59% |
| E+F | Swept | 141 | 0 | 141 | 0 | 0 | 0 | 0.00% |
| E+F | Earlier | 141 | 47 | 94 | 13 | 6 | 12 | 9.22% |
| E+F | Fallback | 141 | 11 | 130 | 8 | 0 | 1 | 5.67% |
| E+F | Strict | 141 | 11 | 130 | 8 | 0 | 1 | 5.67% |
| E+F | Search | 141 | 28 | 113 | 14 | 2 | 7 | 9.93% |

All paired changes below are Search minus reference, in percentage points. Each interval resamples matched requests 4,000 times. Gained and lost indicate a new or forgone arrival. Added and removed refer to strikes.

| Reference | Gained / lost | Arrivals per decline | Arrivals per request | Added / removed | Strikes per decline | Strikes per request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Swept | 14 / 0 | +9.93 (+4.96 to +14.89) | +2.73 (+1.37 to +4.30) | 2 / 0 | +1.42 (0 to +3.55) | +0.39 (0 to +0.98) |
| Earlier | 4 / 3 | +0.71 (−2.84 to +4.26) | +0.20 (−0.78 to +1.17) | 2 / 6 | −2.84 (−7.09 to +0.71) | −0.78 (−1.95 to +0.20) |
| Fallback | 6 / 0 | +4.26 (+1.42 to +7.80) | +1.17 (+0.39 to +2.15) | 2 / 0 | +1.42 (0 to +3.55) | +0.39 (0 to +0.98) |
| Strict | 6 / 0 | +4.26 (+1.42 to +7.80) | +1.17 (+0.39 to +2.15) | 2 / 0 | +1.42 (0 to +3.55) | +0.39 (0 to +0.98) |

On each block alone Search gained three arrivals against fallback and added one strike. The per-request arrival change was +1.17 (0 to +2.73) on both. Per decline it was +4.17 (0 to +9.72) on E and +4.35 (0 to +10.14) on F. The strict tire test vetoed all 17 additional starts. There is no evidence here for crediting extra search on its own.

## Why requests stayed on hold

| Block | Original pose veto | Original no swept route | Fallback departures | Pose still blocked | Second searches | No path | Insufficient support | Timed path rejected | New starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E | 57 | 15 | 4 | 36 | 32 | 22 | 0 | 0 | 10 |
| F | 53 | 16 | 7 | 35 | 27 | 20 | 0 | 0 | 7 |
| E+F | 110 | 31 | 11 | 71 | 59 | 42 | 0 | 0 | 17 |

The original pose veto concerns the requested endpoint shared by all detours. A second search evaluated 594 to 961 curves per attempted road. “No path” means the bounded search failed to produce a shortlisted route satisfying the spatial and demand checks. This cannot establish physical impossibility. An otherwise viable shortlist could also be vetoed for insufficient observed support or for a failure on the final timed path. Neither occurred here. Original non-clearance vetoes were also absent. The 17 releases had 88.57% to 98.39% measured support against the 48% minimum.

The eight fallback successes were E/3, E/91, E/227, F/48, F/114, F/117, F/184 and F/252. E/180 remained in motion and F/66 and F/77 missed the terminal criteria. Simply taking the earlier route added six strikes over fallback on E/19, E/215, E/225, F/103, F/137 and F/167.

## Did the tires actually touch?

A [post-drive check](rescue_witness.py) replayed each of the 17 new departures with the original demands. A tire touch requires a tire against a block with normal force above 1 N. The floor is excluded. A tire touch does not count as a non-tire strike. The extra observer preserved the original joint positions and non-tire force trace. The physical gap uses every articulated suspension capsule and the true block positions at 2 ms resolution.

Pose and Route indicate the initial reason for refusal. All distances are millimetres. Plan shaft and Tire give the minimum raw predicted margins, and Allowance bounds motion to the nearest interpolated sample. Tires counts distinct wheels that touched any block. A dash means no such touch. Final is position error, which alone cannot establish success. Moving indicates a failed rest criterion.

| Road | Original | Earlier | Search | Plan shaft | Tire | Allowance | Actual shaft | First tire ms | Tires | Final |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E/13 | Pose | arrival | arrival | 35.64 | 6.59 | 9.94 | 25.33 | — | 0 | 19.34 |
| E/14 | Pose | arrival | arrival | 34.52 | −22.95 | 13.76 | 12.34 | 7558 | 1 | 37.58 |
| E/16 | Route | arrival | moving | 59.00 | −27.45 | 13.75 | 24.45 | 1630 | 2 | 2031.92 |
| E/23 | Pose | decline | arrival | 46.24 | 8.93 | 7.59 | 57.66 | — | 0 | 28.40 |
| E/64 | Route | decline | moving | 35.37 | −61.61 | 8.55 | 1.19 | 3312 | 3 | 60.58 |
| E/71 | Route | moving | moving | 73.09 | −64.75 | 14.11 | 15.49 | 1670 | 5 | 456.59 |
| E/120 | Route | miss | moving | 62.95 | −64.90 | 10.80 | 15.58 | 3786 | 4 | 629.58 |
| E/161 | Pose | miss | moving | 44.47 | −31.76 | 11.08 | 18.15 | 1290 | 2 | 2120.66 |
| E/237 | Route | decline | strike | 35.64 | −45.40 | 14.37 | −0.40 | 4296 | 1 | 1149.51 |
| E/244 | Pose | decline | miss | 42.55 | −68.44 | 7.35 | 64.75 | 4594 | 3 | 109.40 |
| F/14 | Pose | decline | strike | 62.12 | −57.71 | 18.67 | −5.70 | 4394 | 3 | 858.72 |
| F/78 | Pose | decline | arrival | 34.60 | −56.74 | 11.17 | 18.19 | — | 0 | 40.40 |
| F/125 | Pose | decline | moving | 57.87 | −34.11 | 7.05 | 25.99 | 3976 | 2 | 1144.60 |
| F/161 | Pose | moving | arrival | 49.86 | −45.89 | 11.54 | 61.36 | 4974 | 2 | 52.91 |
| F/174 | Pose | decline | arrival | 46.44 | −41.13 | 8.16 | 57.07 | 3892 | 3 | 40.17 |
| F/213 | Pose | arrival | miss | 39.02 | −52.34 | 13.56 | 73.31 | 6730 | 1 | 45.82 |
| F/215 | Pose | decline | miss | 33.97 | −52.68 | 11.41 | 35.76 | 7230 | 1 | 91.26 |

* **E/23** reached the target within 28.40 mm without touching a block. The original planner and the earlier route both declined. Measured shaft gap was 57.66 mm.
* **F/174** reached the target within 40.17 mm. Its front, middle and rear left tires touched the same block at 3,892, 5,392 and 6,346 ms. Those wheel centers stayed near 137 mm high at the recorded poses around contact. These are edge contacts. They do not demonstrate climbing a 125 mm step.
* **E/237** struck the rear-left shaft at 3,958 ms with a peak force of 198.5 N, **before** the first tire touch at 4,296 ms. **F/14** struck the front-right shaft at 6,026 ms with a peak of 455.4 N, after three tires had touched blocks. Retrospectively, the parked shafts on the intended paths would have cleared their respective true blocks by 66.02 and 107.89 mm. Moving the same rigid geometry along the driven paths gave −1.67 and −2.40 mm.
* All six incremental arrivals followed an initial pose veto. The five starts after a route refusal produced four unsettled endpoints and a strike. All 11 unsuccessful extra starts had a tire touch at some point. Three of six successful ones did too. These observations are descriptive. The E/237 sequence rules out treating all tire contacts as advance warning of a strike.

## How long was the second search?

Starting at the stored stereo pair, time the complete comparison procedure with both proposals, fallback checks and any additional search. This includes the disparity record used by the study. Warm up on eight requests, take the median of three passes per request, then summarize those medians. The subsets overlap. All entries are milliseconds on the [shared test host](RESULTS.md#full-preflight-timing). A slowest request median does not bound single-pass latency.

| Population | Requests | Clock | Median | p95 | p99 | Slowest request |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| All | 512 | Elapsed | 73.72 | 114.56 | 128.10 | 162.46 |
| All | 512 | Thread CPU | 64.46 | 93.31 | 115.36 | 139.87 |
| Original declines | 141 | Elapsed | 65.91 | 125.91 | 145.56 | 162.46 |
| Original declines | 141 | Thread CPU | 57.97 | 114.77 | 123.61 | 139.87 |
| Second searches | 59 | Elapsed | 104.38 | 133.17 | 157.13 | 162.46 |
| Second searches | 59 | Thread CPU | 89.44 | 119.91 | 131.51 | 139.87 |

E/64 was slowest on both clocks. It finished within the position tolerance but failed to settle.

## Can the tighter fallback skip unnecessary work?

A separate [implementation check](fallback.py) deferred the earlier route search until a clearance refusal could be reconsidered. The fallback rule keeps any departing swept plan. It never needs the other proposal in that case. This simplification cannot be used with the learned or effort rules, which can switch even when both routes depart.

Compare fallback alone with either an eager or deferred second proposal. Both methods share one stereo pass, the same downstream decision, and omit the extra search and recording work. The order alternates over three warmed passes on each of the 512 parked surveys. Every timed action, hold reason, reference, offset, support and demand matched the original. These host measurements were taken separately from the comparison procedure above.

| Population | Requests | Earlier proposal | Median elapsed ms | p95 | p99 | Maximum | Median thread CPU ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| All | 512 | Eager | 69.52 | 93.07 | 100.45 | 109.56 | 60.59 |
| All | 512 | Deferred | 54.68 | 76.21 | 87.63 | 101.92 | 48.00 |
| Skippable | 371 | Eager | 73.78 | 95.31 | 100.65 | 109.56 | 64.15 |
| Skippable | 371 | Deferred | 57.96 | 75.66 | 86.54 | 101.92 | 51.29 |
| Still needed | 141 | Eager | 43.27 | 77.81 | 88.11 | 100.56 | 36.56 |
| Still needed | 141 | Deferred | 41.76 | 77.57 | 87.56 | 90.24 | 36.18 |

The deferred evaluation was faster on 400 of 512 requests. The median of **paired elapsed savings** was 7.85 ms, or 13.20 ms across the 371 skippable proposals alone. The 141 remaining comparisons ran the same work. Their small timing differences reflect measurement variation.

## Reproduction

The [commands](README.md#search-only-after-a-declined-request) generated all 512 surveys twice and independently replayed all 205 distinct physical choices, including retained holds. The scorer checked 2,234 controller decisions. Repeated archives and scores matched. Identical actions on the same road share outcomes. The [conditional table](evidence/README.md#separate-conditional-recovery-table) retains all 512 requests.

| Output | SHA-256 |
| --- | --- |
| Full conditional score | `daff785ea9167fcb46c9b4696ca42c887e6eced9a9761c0c007bc4c808d40e8f` |
| Wheel check | `b5e2776723f41dd1468a748fd78703bfc994ef8ee0448628a4f3aa412a4f7421` |
| Paired display | `4e85e426aa677e86451cace68f55d67ee0e0fa99de484a4a5de5229d94ca1c58` |

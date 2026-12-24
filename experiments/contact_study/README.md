# How many contacts can a 20 ms trace miss?

Evaluate the [paired terrain comparison](../terrain_forecast/RESULTS.md) with higher-rate contact measurements. Keep the simulator, scene, initial state, command profile, measurement noise and motor response unchanged. An extra forward solve could change the solver's numerical continuation. Read existing contacts after each 2 ms step and perform exactly the forward solve used by the original observer at each 20 ms endpoint.

Build the [sampler](../../tools/contact_sampling/README.md) and regenerate the original terrain data as described in [the comparison protocol](../terrain_forecast/PROTOCOL.md). Let `R` point at the data directory. These commands compare a native run with a second Python implementation, including the per-trace hashes of positions, peak forces and geometry IDs.

```sh
python -m contact_study.impact "$R/terrain" combined "$R/impact.json"
python -m contact_study.impact "$R/terrain" combined "$R/impact.json" --serial-reference --verify
```

The [scorer](impact.py) requires the same stereo observation, past motion and controls. It checks every previously exported endpoint contact flag, pose and tilt. Each trial starts at the corresponding integration snapshot and retains both velocity queues. It reports whether any request was reclassified and how long the first positive endpoint lagged a positive solver sample. Delays exclude fully missed events, which are counted separately.

The fine trace includes the original 20 ms measurement as well as the ten substeps in every tick. This makes its hit set a superset by design. It still cannot observe contact between integration evaluations or diagnose unmodeled mechanical failures.

## Higher-rate recount

All 8,064 outcomes in the combined partition were rerun and the independent Python implementation reproduced every detailed trace hash. The endpoint flags match the [original result](../terrain_forecast/RESULTS.md). The number of outcomes with at least one hit increased from **410 to 415**. The count of 20 ms intervals with any observed hit increased from 3,737 to 4,807. Among 410 hits detected at both rates, 374 were first detected earlier, with a 95th-percentile lag of 18 ms and maximum of 698 ms. The maximum can exceed one tick when a transient impact disappears and another contact occurs later. This measures detection on logged physics samples. It measures neither response time nor hardware braking.

At peak normal force the involved part was the front left suspension capsule in 202 outcomes, front right in 210 and a middle suspension capsule in three. This motivated inspecting the projected suspension links alongside the tire tracks. The model's capsule assignment and clearance are assumptions to survey.

Keep the original predictions fixed. [Recount](recount.py) re-derives each choice from the frozen forecast, checks its original contact flags and joins each decision to the high-rate trace in source group, scene and plan order.

```sh
python -m contact_study.recount "$R/terrain" "$R/preview" "$R/impact.json" "$R/wheels/score" "$R/recount.json"
python -m contact_study.recount "$R/terrain" "$R/preview" "$R/impact.json" "$R/wheels/score" "$R/recount.json" --verify
```

| Method | Straight, 20 ms | Straight, fine | Offsets, 20 ms | Offsets, fine |
| --- | ---: | ---: | ---: | ---: |
| Fixed centre | 58 | 60 | 232 | 240 |
| Motion prior | 56 | 58 | 217 | 219 |
| Linear, blind | 58 | 60 | 219 | 221 |
| Linear, stereo | 54 | 55 | 234 | 236 |
| Recurrent, blind | 57 | 59 | 220 | 222 |
| Recurrent, stereo | 54 | 55 | 224 | 226 |
| Recurrent, paired | 49 | 50 | 217 | 220 |

Straight counts are out of 1,152 decisions. Offset counts are out of 4,608. Repeated choices can share a single underlying trajectory and are correlated.

## Screening before a drive

[Results and failure cases](RESULTS.md) include missed events, declined starts and camera substitutions.

[Protocol](PROTOCOL.md) describes an independent experiment with paired outcomes, learned first-contact predictions and separate calibration. The [frozen observation](evidence.py) takes only one history, one frame and the candidate commands. It projects both front links and keeps support separate from measured elevation. [The dataset builder](dataset.py) attaches outcomes after extracting observations.

Use the [terrain environment](../terrain_forecast/README.md), including the compiled preview extension, and the sampler above. Use one BLAS thread. Paths below correspond to the terrain and mobility results under `$R`. No device or ROS graph is used.

```sh
parts="fit dev calibration test lag_grip geometry"
python -m contact_study.corpus "$R/contacts" $parts
python -m contact_study.dataset "$R/contacts" "$R/mobility/adaptive" "$R/wheels/paired" "$R/contact-cache" $parts masked blank substitute --native
```

Add `--verify` to compare a second computation against every source and cache file. The capture can resume from checked chunks. `--workers 2` parallelizes alternative simulation paths within each scene. Use `--serial-reference` to run the Python reference instead.

## Fit before calibration

Use the same PyTorch and CPU environment as the [mobility study](../rover_dynamics/PROTOCOL.md). Only fitting needs PyTorch. The logistic comparator standardizes all 16 summaries using fit data only. Its intercept is unpenalized. Choose among six penalties by development Brier loss.

The neural model shares its weights across the two sides. At each interval a 24-unit layer embeds the height, support and dynamics. A second layer looks at five intervals on the same side and the other side's current embedding. This is valid for the current frame and proposed actions, which are known together. A residual layer and one scalar output per side give nonnegative increments to negative log survival. The sum over both sides gives each interval's total increment. The event probability over any prefix is one minus the exponential of the negative accumulated increment.

Supervise the combined risk. There are no per-side labels. The two outputs cannot establish which physical component was hit. Minimize the discrete first-event loss plus half the loss of any event within the horizon. The paired configuration adds 0.08 times a logistic ranking loss on differences in log cumulative risk among discordant siblings. Average within each contributing scene before averaging across them. The blind model gets zero for all image heights and support. Selection uses development Brier loss of the entire horizon.

```sh
models="ridge blind temporal paired paired_b paired_c"
python -m contact_study.train "$R/contact-cache" "$R/contact-models" $models
python -m contact_study.train "$R/contact-cache" "$R/contact-models" $models --verify
```

The default is 36 epochs of AdamW with an initial step of 0.003 and cosine decay, batch size 64 scenes, one CPU thread and a fixed seed per model. The last two models repeat the paired setup with different seeds. `--device cuda` is an alternative for an allocated GPU. Use a separate output directory and validate tolerance there. The reference byte check is for the same deterministic CPU setup. Export only numeric arrays, a manifest with the source and split hashes, and the selection curve. Verify each exported model on all development intervals with an independent NumPy implementation.

## Calibrate and evaluate

```sh
python -m contact_study.calibration "$R/contact-cache" "$R/contact-models" "$R/cutoffs.json"
python -m contact_study.evaluate "$R/contacts" "$R/contact-cache" "$R/contact-models" "$R/cutoffs.json" "$R/contact-results"
```

Append `--verify` to each to reproduce its output. Calibration checks model identities, development selection and split context. Evaluation recomputes calibration and checks that the two changed physical conditions share past and proposed requests with the corresponding test scenes. All three camera interventions must retain the original event bins, endpoint labels and blind hazard predictions. A missing frame must eliminate support everywhere.

The per-partition archive retains estimated scores, support, event bins, predicted and actual endpoints, admitted plan masks and selected indices. A selected index of **−1** always means hold. The scorer masks it before indexing. `results.json` includes precision at each distinct score threshold summarized as average precision, tie-aware AUROC, Brier loss, mean negative log probability clipped at 10⁻¹² and empirical calibration in ten equal-width bins. The link score is an ordering statistic only. Paired intervals use 4,000 scene resamples of the evaluation partition with training and cutoffs fixed. The other goals use the same contact outcomes, so the comparison averages them within each scene before resampling. Empty denominators and empty distributions are recorded as null.

## Recheck tracking contacts

[Closed-loop trials](../trajectory_study/README.md) can stop in the middle of a 100 ms interval. Use their exact 20 ms requests, including any zero introduced by the independent hold. The [instrumented rig](instrumented.py) retains the same initial settle, warm-start history and one explicit endpoint solve. During each subsequent integration interval, inspect all ten already-computed solver contacts as well. Keep the commands unchanged. This measures whether a hit was missed. It cannot measure what would have happened after an earlier reaction.

```sh
python -m contact_study.trajectory_audit "$R/courses" "$R/impacts" combined test lag higher poor_view
python -m contact_study.trajectory_audit "$R/courses" "$R/impacts" combined test lag higher poor_view --verify
```

Every saved pose and request-derived metric must agree with its original run. The replay also checks the exact first latch reason and tick, sampled body contact, peak tilt, wheel unloading, terminal velocity and success criteria. Each compressed block stores the peak forces and component indices by controller, 20 ms tick and solver substep. Sidecar records include the SHA-256 of the full generalized coordinates. `no_contact_success` additionally removes any original successes with a fine contact.

# Selection from connected development segments

[Motion protocol](PROTOCOL.md) · [Estimator](angles.py) · [Aggregate score and model freeze](study.py)

The full **Joint** rotation estimate wins the declared comparison. Use only this model and the unmodified camera for the retrospective evaluation. Its mean normalized shape loss fell by 45.7% on development and improved in all three sections. Each number below averages the losses for that section's views.

| Local update | 22 | 08 | 21 | Mean |
|---|---:|---:|---:|---:|
| None | 0.8626 | 1.3244 | 1.3844 | 1.1905 |
| Rotation only, half | 0.8626 | 1.3244 | 1.3550 | 1.1807 |
| Rotation only | 0.8626 | 1.3244 | 1.3391 | 1.1754 |
| Signed stereo, half | 0.8794 | 0.8509 | 1.0875 | 0.9393 |
| Signed stereo | 0.9170 | 0.9097 | 0.8540 | 0.8936 |
| Epipolar, half | 0.8178 | 0.9087 | 0.9339 | 0.8868 |
| Epipolar | 0.7883 | 0.6534 | **0.5689** | 0.6702 |
| Joint, half | 0.8056 | 0.8315 | 0.9508 | 0.8627 |
| Joint | **0.7597** | **0.5984** | 0.5829 | **0.6470** |

Rotation only found enough almost motionless patches on just three spans, all in section 21. It leaves nearly all measurements untouched. Joint applied 46 of 70 opportunities on recorded section 22, 15 of 70 in glare, 34 of 71 under unequal exposures and 32 of 70 behind a veil. On the two long recordings it applied 237 of 259 spans on 08 and 103 of 103 on 21. This application rate depends strongly on the scene.

On original 22 the 10 m bearing p95 dropped from 0.524° to 0.429°. Horizontal RMS increased from 0.516 to 0.523 m. Sections 08 and 21 lose camera continuity early. Their local angle comparisons use only connected windows. They do not provide a meaningful absolute endpoint check. Shape improvement alone is insufficient evidence of better navigation.

## Frozen choices

* Keep the primary factory calibration. The diagnostic distance multiplier for both methods is 0.9944908845210132, the [previously derived](../path_fit/SELECTION.md) median of the development section medians on the original unmodified camera. The angular measurement still uses the original factory displacement.
* Compare only to the matching adaptive camera stream. For all views use the true initial attitude only for scoring and never reorient a failed segment.
* Measure the incremental [streaming reader](stream.py) on one CPU worker in both route orders, from receipt of an already conditioned image pair and its camera estimate through final corrected motion. Include validation, every between-anchor interval, rejected updates and all anchor processing. Verify exact step equality to the sealed forecasts. Keep latency separate from deterministic receipts.

Development digests were computed in the original replay environment. Every capture and forecast was verified before selection.

| Artifact | SHA-256 |
|---|---|
| Development tracks | `d4a97fe295d82801bd125ae4d5ff9d101254c749526d52c95ca8120964f7fa1b` |
| Ordered development forecasts | `0c42b40ede46d5acffdd39aeca3256d4c9bbfb2d969bbb2b08dd0e58d46e2095` |
| Selection | `448716f72ebd06cc2bebb3ca26858b38b1506d058efdb0a9fc513ce13fb461a0` |
| Development report | `cb0bee1a8d5e6b2fa388fcbb1cbc80a6c0b0ca8664f1e02ea2564c9cbbc0c3d5` |

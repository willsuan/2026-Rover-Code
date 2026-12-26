# Selection before the two long replays

[Protocol](PROTOCOL.md) · [Feature and motion definitions](README.md)

**Joint at ridge 0.03 is the prescribed angular diagnostic. It failed qualification.** Its held-section loss averaged 0.40842, compared with 0.33014 from a constant distance correction alone. Only the fold holding out 22 improved by 2% or more. Continue the locked comparison to measure the failure and its sensitivity to image faults. No result on 12 or 20 can reverse the failed training qualification.

The three route folds held out all of one original recording at a time. Loss is the dimensionless [mean of normalized robust distance and angle losses](fit.py). Lower is better. All methods used identical windows in each fold.

| Method | Ridge | Hold out 08 | Hold out 21 | Hold out 22 | Mean |
|---|---:|---:|---:|---:|---:|
| Factory | 0 | 1.16389 | 1.37203 | 1.24743 | 1.26112 |
| Scalar | 0 | 0.32360 | 0.41585 | 0.25098 | 0.33014 |
| Drift | 0.003 | 0.48787 | 0.56358 | 0.25283 | 0.43476 |
| Drift | 0.03 | 0.45863 | 0.52497 | 0.25147 | 0.41169 |
| Twist | 0.003 | 0.48857 | 0.56339 | 0.25216 | 0.43471 |
| Twist | 0.03 | 0.45887 | 0.52496 | 0.25140 | 0.41174 |
| Response | 0.003 | 0.30119 | 0.41288 | 0.27771 | 0.33059 |
| Response | 0.03 | 0.31418 | 0.41262 | 0.25964 | 0.32881 |
| Joint | 0.003 | 0.38936 | 0.62898 | 0.25373 | 0.42402 |
| Joint | 0.03 | 0.43686 | 0.54580 | 0.24258 | 0.40842 |

Carry ridge 0.03 for all four learned families. Response, which changes only distance, edged Scalar by about 0.4% on this score. Its small advantage is sensitive to the fold. All final fits converged before the iteration limit.

## Training support

The columns for angles count pairs of eligible legs. Each leg spans 10 m and the column label gives the minimum separation of their starts. All windows overlap. The windows are useful for fitting but much less informative about generalization than independent sections.

| Section | 10 m chords | 25 m chords | 10 m pairs | 25 m pairs | 50 m pairs | 100 m pairs |
|---|---:|---:|---:|---:|---:|---:|
| 08 | 1,414 | 1,371 | 1,385 | 1,339 | 1,253 | 1,075 |
| 21 | 609 | 543 | 567 | 500 | 414 | 227 |
| 22 | 349 | 313 | 326 | 283 | 206 | 45 |

The held-section scalar multipliers were 0.994407, 0.994676 and 0.994592, in table order. Refit on all three sections using **0.9944908845210132** as the common base distance multiplier. The four altered or original 22 replays in the development report are diagnostics after the fit. Only the original recordings entered training.

A failure mode is already visible. On original 22 the all-section Joint fit improved the p95 angle error between 100 m separated legs from 0.313° to 0.307° but raised the 10 m bearing p95 from 0.524° to 0.601°. The shape objective has no observation of the initial heading and cannot distinguish all signed direction errors.

| Sealed file | SHA-256 |
|---|---|
| Fit, repeated | `af35e145cb35938889eb932dbe31a2efb0a5a10fc4c365db886623a3cfbebc84` |
| Development forecasts | `905e9f4135f71045cc0e819911963d6dccbdf237f0d2310ece08e94f64a705d8` |
| Development scores, repeated | `78435f9ef70f7d6e2d171b0ff2f76d8dc748a9ac14d85c5b33ea4600161e662d` |

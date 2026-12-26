# Six files to choose a scale

[Design](PROTOCOL.md) · [Input decision](../SELECTION.md)

The selected motion predictor stays frozen. For this check, estimate the **conditional radius** on five development files and predict it on the sixth. Repeat until every file has served once. Each file starts with no feedback. Completed forecasts can inform the next estimates after a 500 ms reporting delay. The original constant and scaled radii use all six files by construction. The motion predictor and its checkpoints were also selected using those development records. These numbers check the mechanics and scale of a new estimator. They cannot establish independent transfer.

The monitor and an explicit audit of every eligible earlier endpoint agreed on all 5,089 radii. Across 727 proposals the following quantities summarize one forecast per eligible window. Radius and pinball loss use millimetres. Coverage gives the fraction of endpoints inside their predicted circles.

| Basis | Update | Coverage | Worst file | Mean radius | Loss |
|---|---|---:|---:|---:|---:|
| Constant | None | 90.1% | 82.7% | 118.5 | 10.84 |
| Disagreement | None | 90.0% | 82.7% | 122.9 | 10.02 |
| Constant | Miss feedback | 89.4% | 87.8% | 157.7 | 15.03 |
| Constant | Rolling errors | 91.9% | 84.8% | 131.7 | 11.62 |
| Disagreement | Rolling ratios | 92.3% | 87.8% | 131.3 | 10.20 |
| Conditional | None | 89.4% | 83.7% | 110.1 | 8.93 |
| Conditional | Rolling ratios | 90.8% | 86.7% | 119.9 | 9.39 |

The unadjusted regression achieved the best development loss. Keep conditional plus rolling ratios as the stated primary method because surface changes motivate online adjustment.

The regression uses the [listed features and physical scales](radius.py). It starts at a 20 mm floor. Each normalized feature is bounded between zero and five. Use a nonnegative linear combination to minimize the mean one-sided 90% quantile loss with the positive part smoothed by a 3 mm softplus and an additional 0.09 times squared coefficient norm. Use the bounded result for each prediction. No route or surface ID enters the fit. [The calibration lock](development.json) contains coefficients fitted to all six development files, their identities and scores. Two runs reproduced this SHA-256.

`43d750128d37f7ad5d241d71a4653b8facfe7c6ce07e03ed1b9f59f236172a5a`

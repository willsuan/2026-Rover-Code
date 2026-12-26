# Modeling first contact and motion together

[Question and preregistered comparison](PROTOCOL.md) · [Training](TRAINING.md) · [Model identities](../locks/impact.json)

**Retain every arm.** The strongest development evidence favors conditioning on the learned terrain field. The split trajectory model places a little more density on the measured endpoints than the single trajectory model, with an interval that includes zero. Its development decisions lost three useful choices and added one selected strike. Use the separate held forecast and decision criteria as written.

## Recorded training

Each of four recurrent predictors used all 6,144 fitting starts, seven alternatives per start, batches of 64 starts and 24 epochs. Each variant ran from all three seeds. The learned surface inputs use an earlier simulation fit. Inferred surface pixels never fill the independent support mask. The first preparation attempt refused a strike at exactly 2,000 ms before fitting. The corrected reader admits that final solver tick in the last interval and keeps the no-event code separate. Two runs of all 12 small software fits preserved every fitted array on the pilot data.

Alpine CPU preparation took 154.9 s for the full fit and development data. The 12 fits took 1,027.4 s in total before a complete deterministic repeat. The independent development job scored twice, taking 21.75 s on its first pass. Fit records, weights and scores matched byte for byte across those repeats. A separate M4 run matched all masks and choices. Differences were at most 9.81 × 10⁻⁷ in archived forecast fields and 2.35 × 10⁻⁶ in the per-start diagnostic arrays. The frozen report uses Alpine.

## Development diagnostics

The 1,024 starts supply 7,168 alternatives including 348 strikes. None first occurred before 1 s, 76 first occurred from 1 to 1.5 s and 272 were in the final interval. Early timing performance cannot be inferred here. Split identified the correct interval on 329 of the 348 contact alternatives when conditioned on a strike. That timing statistic says nothing about whether the model knew a strike would occur.

| Forecast | Mean endpoint, mm | p95, mm | Slip proxy, mm | Strike Brier | Useful | Terminal | Strikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior paired system | 39.929 | 129.012 | 55.044 | .02479 | 875 | 561 | 52 |
| Compact ensemble | 32.626 | 93.243 | 19.416 | .01936 | 890 | 559 | 53 |
| Single | 30.177 | 85.047 | 17.290 | .01736 | 899 | 560 | 49 |
| Split | 30.139 | 84.270 | 17.303 | .01743 | 896 | 559 | 50 |
| Strips | 31.707 | 89.936 | 18.242 | .01969 | 894 | 558 | 50 |
| Untimed | 30.143 | 84.235 | 17.256 | .01742 | 899 | 563 | 50 |

All diagnostic choices above apply the original support mask only. Each held six requests. The [primary local goal and metrics](../PROTOCOL.md#decision-rule) count differences between maximizing useful progress and actually reaching the target. The geometric and learned risk vetoes are calibrated separately after selection.

| Forecast | Endpoint NLL | First-event NLL | Error on contact, mm | Error without contact, mm |
| --- | ---: | ---: | ---: | ---: |
| Single | −4.90036 | .06239 | 39.70 | 29.69 |
| Split | −4.91127 | .06316 | 38.91 | 29.69 |
| Strips | −4.80605 | .07150 | 39.70 | 31.30 |
| Untimed | −4.90946 | .06287 | 38.99 | 29.69 |

Lower negative log likelihood (NLL) is better. Locations are continuous densities in square metres and can have negative log scores below zero. The first-event score includes the no-event category. Split minus Single endpoint NLL was −0.01091 [−0.02220, +0.00022]. Endpoint error changed by −0.037 [−0.203, +0.126] mm. The useful rate changed by −0.293 [−0.879, +0.293] percentage points. Removing the surface from Split increased mean error by 1.568 [1.075, 2.081] mm. These 95% paired intervals summarize the development data used in epoch selection.

## Single-seed diagnostics

Each cell gives endpoint and first-event NLL in that order. All three members of each forecast are retained at inference.

| Model | 650513 | 650519 | 650591 |
| --- | --- | --- | --- |
| Single | −4.81773 / .06979 | −4.85847 / .06601 | −4.85779 / .06689 |
| Split | −4.82021 / .06770 | −4.87229 / .07202 | −4.87030 / .06729 |
| Strips | −4.76240 / .07618 | −4.76399 / .07199 | −4.76051 / .07265 |
| Untimed | −4.84802 / .06855 | −4.85833 / .06679 | −4.87679 / .06705 |

| Artifact | SHA-256 |
| --- | --- |
| Fit manifest | `030fe3a8526d33879ac9d2112040c7e1bbacbba2f018de0ee2edcda1d9eede9e` |
| Development report | `cdc87a1edb4a60beda01854d5fc9ec65d2f7a245bee4c7cbc6a5b337ff043398` |
| Selection | `758282c271bf90fc706143692a5595e514854887b05e05a660d6be8bd774337a` |

[The repeatable job functions](../cluster/impact.sh) run the [fitting and scoring code](TRAINING.md) twice and finish only on agreement. No live command or safety claim follows from any comparison.

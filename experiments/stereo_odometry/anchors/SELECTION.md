# Frozen correction for the remaining sections

[Protocol](PROTOCOL.md) · [Map update](alignment.py) · [Delivery checks](stream.py)

Choose **recursive heading and log scale**. Keep the process variances, starting covariance and numerical gates in this commit. The 22 comparison uses the known starting direction, the independent tilt readings and 16 perturbed anchor sequences. The camera path and antenna point are common. The 16 designated position opportunities are excluded from the 416 scoring indices. Use 20 only as a previously seen diagnostic. No outcomes from section 12 are available at selection.

| Correction | Weighted cost in m | Typical p95 / final mm | Noisy | Central loss | Bad position | Biased | Late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local only | — | 951 / 953 | 951 / 953 | 951 / 953 | 951 / 953 | 951 / 953 | 951 / 953 |
| Latest position | 0.869 | 215 / 90 | 847 / 395 | 294 / 90 | 4044 / 90 | 745 / 582 | 242 / 90 |
| Smoothed | 0.682 | 194 / 66 | 595 / 284 | 311 / 67 | 2858 / 809 | 731 / 640 | 242 / 87 |
| Rigid | 0.460 | 251 / 130 | 592 / 246 | 515 / 106 | 301 / 125 | 747 / 722 | 304 / 121 |
| Similarity | 0.425 | 194 / 60 | 695 / 290 | 412 / 65 | 217 / 65 | 768 / 627 | 238 / 68 |
| Recursive heading | 0.459 | 241 / 163 | 631 / 531 | 553 / 140 | 285 / 165 | 734 / 734 | 302 / 168 |
| Recursive heading and scale | **0.387** | 197 / 56 | 609 / 174 | 398 / 57 | 217 / 62 | 721 / 685 | 243 / 65 |

Every pair of numbers is the median across perturbations of the run p95 and the final error, in millimeters. Selection uses the weighted **means** predeclared in the protocol. The latest shift was stronger in the middle of a long outage. The recursive rule refused all 48 injected large jumps on this route but failed to remove a persistent 0.60 m bias. The terminal error for a biased receiver was worse than replacing the current translation. This is a reason to require an independent physical witness at the target.

Repeated the pilot and all development histories and scores. Development score SHA-256 `76cad601ae1723ce15ed4e6f5f5bc36c26b3c3ece70192a6e1b739a68a96e330`. The short complex alignment used in two controls now has fixed-order sums. It replaced a reduction that varied by less than 5 × 10⁻¹⁴ m between two development replays before scoring.

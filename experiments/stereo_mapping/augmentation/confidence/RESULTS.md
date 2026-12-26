# Better error estimates with too little remaining coverage

The temporal correction reduced wrong accepted rays under combined lighting, dust and sensor faults from **16.49% to 1.95%** on six fresh procedural sites. It also shrank accepted area from **21.89% to 5.66%** of the image. It missed two [registered criteria](PROTOCOL.md). Keep it as a diagnostic experiment.

## What was fitted

The [separate fit](README.md) froze the original spatial model. Each new calibrator received the same 727,040 sampled rays across five sites. Selection used 290,816 samples across two others. The scalar fit gave log-odds slope 0.548 and intercept 0.124. The local residual chose epoch 10 and the temporal residual chose epoch 12. The correction bundle SHA-256 is `65b8f8e8c26ab37c5b6f9d9f627c291d07189896d3546a958359725a70bb1e52`.

Each test site supplies 15 intervals in each condition. Training here includes severe compound faults. These data are separate from the [original appearance comparison](../RESULTS.md), whose models had no training in the compound setting.

## Primary result on the combined faults

A trial is a condition and an instant on a site. Twelve of 90 compound trials failed tracking after a full left readout loss. All methods use the same pose, projected depth and support, covering 52.61% of the requested canvas. Brier averages the squared probability error among supported rays. The ranking comparison accepts the best quarter of each supported frame. The threshold columns use a score of at least 0.95 instead. Weight sites equally.

| Method | Brier | Wrong at equal retention | Canvas accepted at 0.95 | Wrong among accepted | Predicted failure among accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.19211 | 10.93% | 21.89% | 16.49% | 1.22% |
| Platt scaling | 0.17252 | 10.93% | 10.56% | 6.90% | 2.54% |
| Local residual | 0.14156 | 8.41% | 8.89% | 4.48% | 1.82% |
| Temporal residual | **0.13651** | **7.63%** | 5.66% | **1.95%** | 2.66% |

Platt scaling preserves the ranking. The temporal residual improved mean Brier and equal-retention error against all controls. It beat local Brier on only four sites, short of the required five. The fixed threshold had at most 5% observed error on every site, but retained only **25.86% of frozen acceptance**. The requirement was at least half. The clean condition retained 99.49% of frozen acceptance, above its 95% requirement.

## Other conditions and the withheld gain intervention

| Condition | Tracking refusals / 90 | Frozen Brier | Temporal Brier | Temporal canvas accepted | Temporal failure at 0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 0 | 0.01178 | 0.01139 | 70.35% | 0.35% |
| Lighting | 0 | 0.01342 | 0.01230 | 69.27% | 0.45% |
| Haze | 0 | 0.03867 | 0.02181 | 64.42% | 0.53% |
| Sensor | 12 | 0.06055 | 0.05451 | 35.29% | 1.57% |
| Compound | 12 | 0.19211 | 0.13651 | 5.66% | 1.95% |
| Compound with changing left gain | 64 | 0.25004 | 0.17667 | 0.042% | Undefined on one site |

The held gain variation broke tracking on 64 trials. The temporal model accepted nothing on seed 457. Across all six sites it accepted 7,347 rays and 1,637 of those were wrong. That pooled error of 22.28% cannot be interpreted as an equal-site mean. The simpler local model missed 893 of 7,327 accepted rays, a substantially lower pooled error. A score cutoff offers no guarantee under a new fault.

## Incremental cost

On the loaded arm64 Mac, median / 95th percentile process CPU time for the base geometry forecast on accepted frames was 98.2 / 119.3 ms. Extracting additional evidence took 41.5 / 54.9 ms. The temporal residual head took another 29.3 / 38.5 ms. Wall times for those stages were 117.3 / 185.2, 49.2 / 81.4 and 35.1 / 56.8 ms. These Python timings exclude rendering, scoring, loading and measured stereo refresh. The extra computation, sharply reduced coverage and new-fault failures all argue against adoption on a rover.

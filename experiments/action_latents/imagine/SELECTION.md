# Which simulated camera forecasts should we test?

[Registered comparison](PROTOCOL.md) · [Model and scores](README.md) · [Locked choice](../locks/views.json)

Use the learned **mean** as the point forecast. Keep the **eight-step flow** and **Gaussian residual on that mean** for the distribution comparison. The evidence for choosing flow over the Gaussian is very small. This page records the development decision before opening the test panels.

On CU Alpine, 6,144 simulated starts supplied 43,008 drives for fitting. The 37,996-parameter mean network and 81,068-parameter velocity network each ran for 24 epochs. Both training and scoring reproduced all numerical files in a second process on the same allocated CPU. Development used 1,024 different starts × 7 drives × 4 exposures. Each exposure is only 24 × 15 RGB. Eight draws form one stochastic forecast. The camera coordinates are fixed in the rover frame.

| Development method | Energy ↓ | Shifted ↓ | RMS ↓ | Retrieval ↑ | Brightness inside |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last exposure | 19.6511 | 19.6511 | 19.65 | 14.29% | — |
| Current row colors | 17.6698 | 17.6698 | 17.67 | 14.29% | — |
| Command-only warp | 22.3080 | 22.7439 | 22.31 | 20.44% | — |
| Estimated floor warp | 20.3687 | 21.6115 | 20.37 | 71.29% | — |
| Equal blend of floor and rows | 17.3353 | 18.0732 | 17.34 | 76.27% | — |
| Blend + Gaussian | 12.1965 | 12.7241 | 18.29 | 75.75% | 43.59% |
| Learned mean, pooled command | 15.0911 | 15.0911 | 15.09 | 14.29% | — |
| Learned mean | 14.6019 | 16.3414 | **14.60** | **83.80%** | — |
| Learned mean + Gaussian | 10.3429 | 11.6057 | 15.49 | 83.34% | 60.87% |
| Flow, pooled command, 8 steps | 10.6845 | 10.6845 | 15.92 | 14.29% | 59.68% |
| Flow, 2 steps | 10.3342 | 11.6082 | 15.45 | 83.01% | 60.53% |
| Flow, 4 steps | 10.332911 | 11.6100 | 15.45 | 82.91% | 60.59% |
| Flow, 8 steps | **10.332875** | 11.6110 | 15.46 | 82.92% | 60.64% |

Energy evaluates the whole clip distribution in RGB levels. Shifted pairs the same forecasts with observations three commands away, cyclically. RMS uses the average image. Retrieval scores the true command against all siblings by nearest predicted mean with split credit for ties. Brightness inside is the fraction of measured frame means strictly between the extremes of eight draws. The reference fraction for exchangeable continuous draws is 77.78%.

## Why keep the controls?

- **Action matters.** Shifting the command made flow worse for all 1,024 starts after averaging each start's seven drives. The mean energy penalty was 1.2782 [1.2451, 1.3102] with 4,000 paired bootstrap draws over starts. This does not mean every individual drive was identified. Jointly reordering the inputs in the initial two-start check changed the forecasts by zero.
- **A better distribution can make a worse image estimate.** The flow reduction versus the Gaussian was 0.00998 [0.00733, 0.01272], about 0.10%. Flow gained on 642 starts and lost on 382. It trailed the deterministic mean in RMS and retrieval. Even the selected solver beat four steps by just 0.000036 energy units. The same data selected the step count, so treat these intervals as descriptive.
- **The samples miss coherent changes.** The selected flow's mean brightness span was 2.70 levels, covering just 60.64% of measurements. Its RMS at 0.5, 1, 1.5 and 2 seconds was 14.93, 15.39, 15.55 and 15.85 levels. Samples are illustrative. Keep them separate from the measured simulator views and from all geometry, safety and decision inputs.

## Cost and identity

The first fit used 38.31 s of preparation, 249.81 s for the mean and 451.61 s for flow. Development used 8.37 s for preparation, 112.20 s for generation including controls and all step counts, and 41.72 s for scoring. These are single-thread batch measurements. The numbers exclude queueing and simulation generation.

The model identity is `bccdb8421ec6fae3d9e674268678c70e5cf7a9a56b8b2b5ac2e9fe1ef50425e9`. The development selection is `e69d8861a6a14b5386774030ed00bbf297d5d03d1c9abd0e8f730cca2dbcd3c1`. Its record pins the scoring implementation, model and development report. Only the test panels can establish whether the distribution improvement survives on new starts.

# When prediction helps and when it fails

[Protocol](PROTOCOL.md) · [Rebuild](README.md) · [Independent recording review](../../tools/rover_lab/forecast.md) · [Controller comparison](../camera_tracking/PROTOCOL.md)

The selected recurrent model improved the joint position and heading score from **61.44 to 39.62 mm** against an identified first-order response on four matched flat-ground conditions. It had **higher** error on the ordinary surface and still lagged the six-wheel model. A separate example with almost no progress on uneven ground produced errors near a metre. Use the learned model as a candidate for simulation and compare its output with the simpler response. There is no basis here to remove wheel instrumentation, use predictions to determine arrival, or infer that a vehicle will stop.

## Choice and primary comparison

The camera estimator was fixed before these fits. Each model used 24,576 training and 2,048 development histories. The chosen architecture minimizes mean development position error at two seconds plus 0.4 metres per radian of absolute heading error. This converts the joint score to a distance unit. Only the position column measures displacement error directly.

| Model | Parameters | Best of 56 epochs | Development score, mm |
| --- | ---: | ---: | ---: |
| Recurrent residual | 31,539 | 35 | 39.726 |
| Linear response filters | 14,298 | 38 | 43.624 |
| Filters plus temporal residual | 52,605 | 22 | 39.831 |

Held-out histories came from 1,024 independent simulator draws, each evaluated under four mechanical conditions. Average within each draw first. All errors below are means over the 1,024 resulting rows. Heading is in milliradians. All other columns are in mm. Path measures mean position error over the first 20 steps. After zero is endpoint error at three seconds. Runout measures error in the extra displacement during the final second alone. Low refers to the joint score for the quarter of histories with the least variation in command.

| Predictor | Score | Position | Heading | Path | After zero | Runout | Low |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Instantaneous kinematics | 315.17 | 184.76 | 326.02 | 118.03 | 166.54 | 120.15 | 338.64 |
| Fixed response | 77.80 | 58.70 | 47.76 | 38.30 | 57.48 | 45.46 | 79.06 |
| Identified response | 61.44 | 45.69 | 39.37 | 29.35 | 43.17 | 27.11 | 83.07 |
| Linear filters | 43.01 | 30.98 | 30.09 | 19.68 | 30.44 | 20.39 | 62.77 |
| Filters plus temporal residual | 40.21 | 29.10 | 27.79 | 18.66 | 27.55 | 19.25 | 60.62 |
| Recurrent residual | **39.62** | 28.61 | 27.52 | 18.19 | 27.21 | 18.71 | 60.07 |
| Recurrent, local history without images | 54.38 | 40.24 | 35.35 | 26.97 | 38.39 | 29.85 | 62.49 |
| Recurrent, exact past body motion | 36.61 | 26.22 | 25.98 | 16.34 | 24.93 | 17.23 | 59.12 |
| Earlier six-wheel hybrid | 33.71 | 24.49 | 23.06 | 15.66 | 22.96 | 16.62 | 59.72 |
| Earlier hybrid, ideal wheel readings | 34.02 | 24.68 | 23.35 | 15.72 | 23.10 | 16.85 | 60.17 |

The recurrent model reduced the primary score by 21.82 mm (paired 95% bootstrap interval 20.34–23.43) and position error alone by 17.08 mm (15.81–18.46) relative to identification. Using camera observations instead of the local history reduced position error by 11.63 mm (10.59–12.73). The six-wheel model had 4.12 mm less position error (3.51–4.76). Its architecture and signal inputs differ. The comparison cannot attribute the difference to sensors alone. The ideal past body history reduces position error by only 2.39 mm (1.95–2.85) within this model.

## Changes in the tails

Each row has 1,024 paired attempts. The p95 and maximum here refer to individual two-second position errors under the named condition. All values are mm.

| Condition | Identified mean | Recurrent mean | Six-wheel mean | Identified p95 | Recurrent p95 | Recurrent max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 23.94 | 28.20 | 26.48 | 56.84 | 93.39 | 370.30 |
| Delayed | 49.44 | 24.47 | 19.69 | 147.99 | 69.41 | 187.53 |
| Low traction | 46.32 | 30.92 | 26.78 | 131.87 | 78.90 | 225.41 |
| Both changes | 63.07 | 30.85 | 25.00 | 168.40 | 85.17 | 276.98 |

The ordinary-surface runout error increased from 12.29 to 17.87 mm. On low traction it increased from 19.12 to 20.16 mm. The recurrent model did improve the endpoint after the zero-command second in both conditions, which illustrates why the two measurements should remain distinct.

## Traceability

The selected profile is [stored with the reader](camera-response-1.json). The largest reported numerical deviation against training inference was 1.20 × 10⁻⁷ or smaller for each fit. The model-selection and final evaluation records were regenerated independently with exact byte agreement.

* Selection `680ae5dda59cddc49b2bef133a4b381ea3926ccc435addb6c691b66285406f19`
* Test `792c34bafc2137161419dadebb689d3cd792817510e1424986a2d8ad9d71841c`
* Numerical profile `db17b14218e941e69e16d7f061d8f7111cd969e97fd87f7f965a1fbdf7a4569a`

All 24,576 training histories, the 2,048 development histories and 4,096 evaluation instances were reconstructed from the simulated sensors. Each capture group matched its saved numerical archive exactly on a second run.

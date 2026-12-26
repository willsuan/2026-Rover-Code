# Recovering the response to a request

[Protocol](PROTOCOL.md) · [Frozen fits](../locks/rates.json) · [Reader](replay.py) · [Historical training](train.py)

The 1,024 development starts favor conditioning on yaw when present. When it is absent too, the camera readout improved endpoint accuracy over a fixed image score. The earlier 512-start pilot went the other way for wheel reconstruction. Preserve both estimates and the experiments on an unknown gyro offset. The measured-rate reference still gave the best mean endpoint forecast.

## Sensor boundaries

The population is a distribution of nine-tap responses from two demand channels to yaw rate and six tangential wheel speeds. A rest prefix and a mirrored copy of each fitting history give a global response. Regress each history's residual separately with a ridge penalty of 0.0002. Keep the largest 24 eigenvectors of the coefficient second moment, scaled by their standard deviations. These parameters and the optical readout fit the 6,144 histories. This is a synthetic launch from rest. A rolling window cut from a drive lacks this boundary condition.

For the fixed version, condition the shared modes on the 20 measured yaw rates with independent 0.0005 rad/s noise. The mixture adds one constant yaw offset with prior standard deviation 0.04 rad/s. It marginalizes seven equally likely noise scales from 0.0005 to 0.032 rad/s in powers of two. Correct the measured yaw by its inferred offset. Evaluate the resulting speeds against the withheld wheels. These noise models are assumptions, not a measured instrument specification.

If only camera images and demands are available, estimate the motion between consecutive historical exposures. The [registration calculation](photometry.py) measures normalized correlation on a plane over 13 × 27 candidate displacements and rotations. It is centered on the predicted response, in steps of 6 mm and 3 mrad. The fixed readout computes a weighted mean angle. A learned readout predicts both translation and rotation innovations. Their linear update stays in the original response basis. Compare these approaches and the population mean on the same images.

Each neural readout has two hidden layers, widths 64 and 32, with shared forward and reflected weights. Average three independently trained readouts. Train against the arc and reconstructed historical rates for 32 epochs with AdamW, 64 histories per step and a cosine learning-rate schedule from 0.002 to 0.0001. Seeds 671501, 671519 and 671533 selected epochs 20, 27 and 12 by the same development loss. The simulation ground truth after the fork is unavailable to this training program. Using rates as training labels means this experiment still needs instrumented training data.

## Development, support only

Pass each reconstructed history through the original frozen full-input model, rebuilding every dependent strip and trajectory prior. Also project the measured disparity on a rigid path independent of the reconstruction. Both supports are required. The original wheel-free network uses only the rigid path. The full reference uses its original measured history. No calibrated cutoffs apply to the following choices.

| Source of rates | Wheel MAE, mm/s | Endpoint, mm | p95, mm | Useful | Terminal | Selected strikes | Holds | Laptop median, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Measured wheel and yaw reference | — | 33.26 | 95.43 | 881 | 555 | 55 | 6 | 2.57 |
| Original wheel-free network with yaw | — | 56.55 | 135.82 | 802 | 544 | 47 | 1 | 1.19 |
| Commands only for rates | 9.88 | 53.27 | 119.80 | 826 | 545 | 51 | 5 | 3.91 |
| Optical with no gyro | 6.41 | 46.29 | 106.20 | 850 | 554 | 49 | 5 | 6.88 |
| Neural with no gyro | 5.82 | 44.64 | 104.73 | 869 | 559 | 45 | 5 | 6.97 |
| Fixed yaw conditioning | 2.76 | 38.41 | 98.86 | 881 | 556 | 51 | 5 | 3.88 |
| Yaw noise mixture | 2.84 | 38.88 | 99.92 | 882 | 560 | 49 | 5 | 3.99 |

The mixture's mean gain over the previous wheel-free network was 17.67 mm with a 95% paired interval of [16.28, 19.03] mm. It lost 0.47 mm [0.32, 0.63] to fixed conditioning on these clean signals. The neural optical improvement over fixed photometry was 1.65 mm [1.19, 2.11]. The corresponding Brier loss change was −0.00003 [−0.00070, +0.00060]. This is development evidence and shares the data used to select training epochs. The 783 excited histories had mean errors of 34.97 mm for the mixture and 27.63 mm using measured wheel and yaw rates. All reconstructions and the measured reference had the same 51.57 mm error on the other 241 starts.

## Reproduction and limitations

Alpine prepared the examples in 33.29 s on one CPU and fit the three optical readers in 22.28 s total before repeating. A subsequent job replayed all 7,168 predictions per method twice. Each pair of executions matched exactly, including the 72 arrays of motion, channels, error inputs and sensor status in the development trace. The M4 laptop repeated the same experiment twice, also with byte-identical outputs. Across CPU types the 14 support and selection arrays agreed. Individual strike probabilities differed by up to 0.0000381. The per-method laptop medians above are for one unbatched start with all seven forecasts and independent rigid support where applicable, after eight calls, under other workload. They exclude acquisition, disk reads and final threshold application.

Unknown or flat camera regions can inhibit reconstruction. In that case the camera diagnostics retain the population prior and the guard holds. If a speed exceeds the original reader range, keep the unbounded estimate for scoring, clip only its diagnostic forward pass, and hold unconditionally. A substituted camera or a saturated history can still look plausible. Calibrate only after the separate video lock. Misalignment, timing, controller resets and response drift must be checked against actual hardware before inferring transfer.

| Record | SHA-256 |
|---|---|
| Fit manifest | `359a33ac626f3a639e7a9d1982a7f0dd40b500b5e373e287742fc18170a579d7` |
| Development results | `b33512d3dec43438f950501a6d2be2fd0b9310433eb2028969d62eb6e8784539` |
| Selection | `ccb7c4a28ad4475a8214afd45a937d960964f70c02a369eed98e0826e900989a` |

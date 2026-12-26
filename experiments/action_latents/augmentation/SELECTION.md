# Training with generated views

[Matched design](PROTOCOL.md) · [Frozen identities](../locks/augmentation.json) · [Image generator](../imagine/SELECTION.md) · [Joint brightness experiment](../imagine/JOINT-SELECTION.md)

**Keep all seven comparisons.** Reflection accounted for most of the observed reduction in endpoint error. Replacing future visual targets with a sample from the rectified flow reduced development Brier loss relative to reflection alone. Its gain in useful choices was two in 1,024 and the paired interval touched zero. A deliberately mismatched future also predicted endpoints well. This result does not establish that the image model learned control.

## What was run

The original three compact fits were reused. Six additional arms used those same three seeds, 24 epochs, 64 starts per batch and 6,144 synthetic training starts. The models saw 20 historical samples, the same current stereo information and seven proposed commands. Augmentation changed training examples or detached future targets only. The predictor uses no generated image at deployment. The [protocol](PROTOCOL.md) fixes all draw schedules and controls.

Alpine CPU preparation took 93.0 s. The 18 fits took 1,876.5 s in total, before one complete repeat. Both runs produced identical fit records and weights. Two independent runs of the development scorer also agreed exactly. On the M4 the same downloaded models produced all the same action masks and selections. Numerical forecasts differed by at most 7.11 × 10⁻⁷ in their stored units. Brier losses differed by under 6 × 10⁻¹⁰. The records below use Alpine.

## Development comparison

1,024 starts × seven alternatives. These are diagnostic selections with the observation support check only. They precede separate calibration of the geometric and model risk vetoes. There were 7,080 supported alternatives, 129 starts with at least one strike and six holds under every model. A useful choice avoids contact and stays within 50 mm of the cost of the best contact-free alternative. A terminal choice also avoids contact and finishes within 150 mm and 15 degrees. The indicators are distinct.

| Training targets | Endpoint error, mm | Slip proxy error, mm | Strike Brier | Useful | Terminal | Strikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 32.626 | 19.416 | 0.019355 | 890 | 559 | 53 |
| Mirror | 31.955 | 19.003 | 0.018938 | 887 | 553 | 51 |
| Noise | 31.940 | 18.987 | 0.018776 | 887 | 553 | 51 |
| Conditional mean | 31.918 | 18.983 | 0.018814 | 888 | 553 | 51 |
| Eight-step flow | 31.923 | 18.971 | 0.018701 | 889 | 553 | 51 |
| Flow from another command | 31.911 | 18.967 | 0.018831 | 888 | 554 | 51 |
| Joint | 31.913 | 18.959 | 0.018753 | 890 | 553 | 51 |

Mirror minus original endpoint error was −0.671 mm with a 95% paired interval of [−1.076, −0.261] mm. For flow minus mirror, the same change was −0.031 [−0.082, +0.016] mm. Brier loss moved by −0.000237 [−0.000470, −0.000048]. The change in useful rate was +0.195 [0.000, +0.488] percentage points. These are descriptive development intervals from 4,000 whole-start resamples. Each arm chose its epoch on these data. No criterion or test threshold changes as a result.

## Individual fits

Each cell reports endpoint error in mm, strike Brier loss and same-start first-choice retrieval in percent. Chance retrieval is 14.3%. Retrieval measures how often the predictor's closest future latent belongs to the correct command. It alone does not measure steering utility.

| Targets | First | Second | Third |
| --- | --- | --- | --- |
| Original | 33.26 / .02015 / 72.3 | 33.02 / .02144 / 68.2 | 33.27 / .02104 / 66.4 |
| Mirror | 32.29 / .02033 / 78.5 | 32.40 / .01986 / 70.6 | 32.33 / .01974 / 62.9 |
| Noise | 32.24 / .02008 / 76.9 | 32.37 / .01981 / 71.7 | 32.36 / .01954 / 62.5 |
| Mean | 32.28 / .02031 / 77.7 | 32.31 / .01970 / 72.5 | 32.33 / .01960 / 62.8 |
| Flow | 32.32 / .01994 / 77.7 | 32.30 / .01973 / 70.1 | 32.30 / .01960 / 62.4 |
| Mismatched | 32.29 / .02013 / 78.4 | 32.29 / .01975 / 71.3 | 32.31 / .01976 / 62.2 |
| Joint | 32.26 / .02014 / 78.3 | 32.31 / .01974 / 70.2 | 32.31 / .01957 / 61.8 |

## Reproduction

Use [the project training environment](../TRAINING.md) and [the cluster functions](../cluster/augment.sh). `run_rover_augmentation` expects the original conditional generator and the joint-scale model. `run_augmentation_stage dev` also requires the unmodified compact fits. Both commands repeat before publishing. Use the same model and selection identities for calibration and any later scoring. This analysis permits no substitution of synthesized camera views for missing observations.

| Artifact | SHA-256 |
| --- | --- |
| Fit manifest | `766f13398de98b62cac7a99f70a45cba77f41bcfd5a46713a84dbb827855bc83` |
| Development report | `fc9816ab66e577d41c912fb50195068e61b5de3f0616b18c514c668fb427ad27` |
| Selection | `61eb4e310711882c18105cdf75127f9b6ef51395861ebb1ff25c6bb93dafe206` |

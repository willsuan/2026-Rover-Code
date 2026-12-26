# A structural disagreement score on development views

The [protocol](PROTOCOL.md) designated the contrastive network and two-layer readout before full training. [The lock](../locks/alignment.json) binds that choice to the CPU weights, code and all 1,024 development cases. The model consumes no past rates or post-decision labels. Each encoder sees only the RGB crop. Each pair classifier sees the predicted and stereo maps under common support. The check concerns scene agreement. It cannot identify a camera.

The first 5,120 fitting starts trained each 16-epoch encoder. The remaining 1,024 trained its pair classifier. The network and readout, including normalization, store 13,628 single-precision numbers per method. Two CPU runs repeated exactly. The numerical reader differed from the training framework by at most 0.00000048 on the 32 checked fitting maps. Replaying the entire development panel on a second CPU produced the same 56,320 flags across eleven conditions and five methods, with a maximum score difference below 0.000002. Each machine computed its own development cutoff. Use the original training host's receipts.

The following counts are exploratory. Each uses a 1% order statistic on these same clean development inputs. The nominal calibration and reserve are separate.

| Cases vetoed out of 1,024 | Saliency | Dense | Contrastive | Dense plus classifier | Contrastive plus classifier |
|---|---:|---:|---:|---:|---:|
| Correct | 9 | 9 | 9 | 9 | 9 |
| Substituted depth | 17 | 300 | 413 | 562 | 638 |
| Substituted RGB | 19 | 308 | 415 | 556 | 648 |
| Both from another start | 9 | 9 | 9 | 9 | 9 |
| Similar depth | 28 | 46 | 111 | 117 | 226 |
| Mirrored depth | 12 | 266 | 342 | 465 | 500 |
| Mirrored RGB | 12 | 268 | 339 | 471 | 497 |
| RGB gain and offset | 24 | 24 | 32 | 30 | 43 |

The primary reader caught 35 of 307 substitutions when both source maps had less than two cells of soft raised area. It caught 411 of 516 with one structured map and 192 of 201 with two. Those counts use the original stereo maps for stratification only. The reader does not get the reference map of the donor RGB. All three blank or clipped conditions were fully vetoed. Keep the failures from close matches and gain changes. Calibration must use independent scenes.

## Calibration checkpoint

The original CPU fit and development lock were carried into a separate 3,072-start calibration pass. For the primary paired score, rank 3,043 gave a threshold of 2.1987646237471985. The [receipt](../locks/followups.json) binds the threshold bytes to the original selection. Held detection and downstream decision comparisons have **not run** for this reader. Preserve the original thresholds for those tests. There is no accelerator comparison for this fit. The [earlier motion check](../association/RESULTS.md) and [suspension trial](../envelope/RESULTS.md) use other methods.

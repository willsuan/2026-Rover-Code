# Low obstacles affect both ends of a transfer

[Inspection and transfer protocol](PROTOCOL.md) · [Run instructions](README.md)

**Keep the measured obstruction map through placement.** In the 720 small-block simulations, the original wider search hit 46 obstacles. Including extra depth evidence in the landing search reduced that to 16 and recovered 30 independently verified deliveries. The per-frame height statistic and the range network agreed on every contact and completion despite changing different numbers of landing positions. A better detector alone did not imply a better delivery.

These are synthetic images and simulated mechanics. The receiving area outside the inspection region was assumed empty. The obstacle contacts are counted from the simulator. The arm never acts on these results.

## Observations before motion

Each of the two occupancy networks used 2,739 registered training scenes and 344 development scenes. The selected epoch was 28 for both. Numerical export changed zero development cell classifications. Thresholds came from a separate empty-scene calibration. The height statistic used 3.853. Range and color used logits of −2.137 and −2.721 respectively. Each detector is evaluated in addition to the original gates.

| Inspection | Eligible overlaps | Missed, statistic | Missed, range | Missed, color | Clear hypotheses | False vetoes, statistic / range / color |
|---|---:|---:|---:|---:|---:|---:|
| Mixed layouts | 33 | 29 | 24 | 1 | 4,830 | 688 / 59 / 90 |
| Small blocks | 201 | 150 | 73 | 31 | 3,813 | 804 / 200 / 312 |
| Same small blocks with changed texture | 201 | 150 | 73 | 35 | 3,813 | 804 / 200 / 390 |

Each inspection group has 720 scenes with two observation windows per scene. The small blocks had 1,430 registered windows. Only 47 scenes contributed the 201 overlaps remaining after the earlier checks. The primary change in missed fraction for the range model was −38.31 percentage points relative to the statistic, with a whole-scene 95% interval from −52.70 to −22.28 points. The color change on the same depth increased the color network's false-veto fraction by 2.05 points (1.36 to 2.75). That sensitivity matters for different paint, shadows and surface texture.

## Mechanical outcomes on different scenes

Every entry is **proposed / verified / unintended contact / lost grip**. A refusal earns no delivery. Some other attempts failed the release or verification criteria. These event columns do not partition the attempts. No method proposed an action on any of 432 additional negative scenes.

| Rule | Small, 720 | Thin or low, 384 | Solid, 432 |
|---|---:|---:|---:|
| Height veto alone | 241 / 219 / 21 / 1 | 224 / 218 / 0 / 6 | 284 / 284 / 0 / 0 |
| First eligible grip | 656 / 597 / 46 / 10 | 297 / 281 / 1 / 13 | 308 / 308 / 0 / 0 |
| Exclude whole source region at landing | 563 / 539 / 12 / 9 | 260 / 245 / 0 / 13 | 274 / 274 / 0 / 0 |
| Statistic at landing | 656 / 627 / 16 / 10 | 297 / 281 / 0 / 14 | 308 / 308 / 0 / 0 |
| Range at landing | 656 / 627 / 16 / 10 | 297 / 282 / 0 / 13 | 308 / 308 / 0 / 0 |
| Color at landing | 656 / 628 / 15 / 10 | 297 / 282 / 0 / 13 | 308 / 308 / 0 / 0 |
| Statistic at both stages | 366 / 348 / 15 / 1 | 93 / 89 / 0 / 3 | 175 / 175 / 0 / 0 |
| Range at both stages | 560 / 544 / 8 / 5 | 278 / 264 / 0 / 12 | 307 / 307 / 0 / 0 |
| Color at both stages | 512 / 501 / 3 / 5 | 264 / 252 / 0 / 10 | 305 / 305 / 0 / 0 |

On the small blocks, range landing changed 72 actions and prevented 30 contacts without adding a new contact. The difference was −4.17 percentage points (−5.69 to −2.78) over all 720 trials. The 16 remaining contacts involved 15 pads and one tool stem. Color landing changed 74 actions and had only the 15 pad contacts. Adding the color pickup veto declined 144 more actions, including 127 previous deliveries. Three left-pad contacts remained. This motivates an independent comparison of other measured grip sites after a veto.

## Replay evidence

Both models, calibration, held image comparison and all 1,968 transfer scenes were repeated exactly. Nine stored captures were independently reviewed twice, including two earlier small-block failures. For capture 75045003, none of the three detectors flagged any cells. Capture 75045006 produced 18, 6 and 7 active cells respectively. The statistic and color reader vetoed that pickup. The range network did not. Neither example enters these evaluation cohorts.

* Calibration `3a798c9a16857cb183e440704c81902dbb5ba29ae38dabe1673c0d89397b31cf`
* Inspection `3b9ccae6434cef2c2b519e5e4e8c88ddeb4ed73156e5b8834448eb039b71913b`
* Transfer `835723b0900bc0a1721e205790bd469ce5d077d6fff21766c2211211cd65755b`

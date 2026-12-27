# Can a classifier spot damaged traces?

**Synthetic experiment only.** The eight-feature classifier found 115 more damaged traces and issued 41 fewer false alarms than the rules on unfamiliar signals. It still flagged 95 of 256 difficult clean traces and missed 126 of 512 clipping cases. Keep both methods out of the viewer. No real files are read, screened or modified.

## Reproduce

Run from this directory with Python and NumPy. The recorded run used Python 3.9.6 and NumPy 2.0.2. The tests compare a fresh run against [summary.json](summary.json). The second command regenerates that file without downloading data or weights.

```sh
python3 -B -W error -m unittest -v test_quality
python3 -B -W error study.py
```

## Held-out results

Each base signal has an intact version and three independently damaged copies. Recall counts flagged copies of each type. Each method emits a single alert without identifying a cause.

| Test and method | Clipping | Zero interruption | Stuck segment | Total recall | Clean false alarms |
|---|---:|---:|---:|---:|---:|
| Familiar families, rules | 255/256 | 237/256 | 194/256 | 89.3% | 16/256 |
| Familiar families, logistic | 238/256 | 242/256 | 202/256 | 88.8% | 12/256 |
| Shifted families, rules | 429/512 | 297/512 | 249/512 | 63.5% | 136/512 |
| Shifted families, logistic | 386/512 | 396/512 | 308/512 | 71.0% | 95/512 |

On shifted data, recall improved by 7.5 percentage points (95% interval +3.6 to +11.3), while false alarms fell 8.0 points (−12.1 to −3.7). Intervals use 2,000 paired bootstrap draws over whole groups with the model fixed. They describe this simulation only. The familiar-family recall difference was inconclusive.

All primary false alarms came from the hard half of the clean traces. To avoid crediting alerts already present on an intact signal, the report also counts damaged copies flagged while the original stayed quiet. That occurred for 572/1,536 shifted copies under the rules and 807/1,536 under logistic regression.

## What changed

Training used 512 groups of 256-point mixed tones and smooth bumps. Shifted tests used 384-point decaying chirps and piecewise linear curves, less noise, shallower clipping and shorter interruptions and holds (2–12 samples versus 6–24). Half the clean signals in every split contain a legitimate narrow feature and quantization plateaus. Quantization is coarser under shift. These changes occur together, so their individual effects remain unknown.

The rules score the longest run of repeats at an extreme, at zero, or anywhere with half weight, relative to typical run length. A class-balanced logistic model adds total extreme repeats, repeated-run density and three jump statistics. Only training data determine its normalization and weights. Separate cutoffs allowed at most 5% alerts on 256 clean validation traces. Each used 12 of 256. Neither maintained that budget under shift.

A secondary check used a fresh shifted seed. With only the three rule inputs, logistic regression caught 746/1,536 faults with 87/512 false alarms. The full model caught 1,051 with 93 false alarms. The rules caught 962 with 142 false alarms. The extra features mattered, and the resulting tradeoff still needs independent evidence from real instruments.

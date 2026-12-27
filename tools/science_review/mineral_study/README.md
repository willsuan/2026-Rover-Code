# What a short mineral reference library can tell us

**Shape matching beat learned ridge in the primary visible-band test.** Its nearest-reference predictions were correct for 50 of 69 held-out specimen groups, compared with 47 for ridge and 43 for ordinary spectral angle. Shape still gave 11 false matches to 41 minerals from classes outside its library. Keep these methods in the reference explorer. They do not establish what is in a field sample.

[Fixed design](PROTOCOL.md) · [All counts, folds and classes](metrics.json) · [Evaluator](study.py) · [Independent checks](test_study.py)

## What was measured

Kokaly and colleagues published the [USGS Spectral Library Version 7 Data](https://www.usgs.gov/data/usgs-spectral-library-version-7-data) in 2017 under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The [data release](https://doi.org/10.5066/F7RR1WDJ) and [instrument report](https://doi.org/10.3133/ds1035) cover several instruments and materials. This benchmark uses only mineral reflectance, specifically selected measured `splib07a` records in Chapter M with the absolute reflectance flag `AREF` and grades a or b. Grade b can include other material. The class name describes a catalog label, without a guarantee of composition or purity.

The primary test uses Beckman references and the same instrument family for queries. Specimen identifiers determine five folds. Each test group is absent from its own training set. The first eligible entry per instrument family and specimen represents all its fractions. For every fold, the model and refusal rule see only known-class training groups. Both parents of each artificial blend come from that fold's held-out groups. No rover captures, video frames or screenshots enter the study.

**Reflectance is a different quantity from absorbance in OD and intensity in counts.** Never relabel either as these inputs. Wavelength coverage alone cannot establish compatibility. No lamp, optical path, calibration, bandpass, detector noise or rover exposure response was matched.

## Visible result

The primary test spans 420–780 nm in 5 nm increments. Balanced accuracy is the mean of nine per-class proportions correct before refusal. The remaining columns separate coverage from errors after refusal. Each outside label is absent from training. A 50:50 arithmetic average of two different labels tests ambiguity only. No physical mixture was measured here.

| Method | Balanced accuracy | Forced correct | Accepted known | Errors among accepted | Accepted outside | Accepted blends |
|---|---:|---:|---:|---:|---:|---:|
| Angle | 61.1% | 43/69 | 57/69 | 18/57 | 25/41 | 302/416 |
| Shape | **69.5%** | **50/69** | 58/69 | 10/58 | 11/41 | 193/416 |
| Ridge | 66.4% | 47/69 | 53/69 | 10/53 | 14/41 | 203/416 |

Ridge corrected ten Angle errors but lost six Angle successes. Against Shape it corrected four and lost seven. Ridge got all eight jarosite and all eleven olivine cases right, yet missed **all eight kaolinite and all seven montmorillonite cases**. Five kaolinite errors and four montmorillonite errors survived refusal. Separate counts for each label prevent strong classes from hiding this failure.

Two examples in the optional export show the danger of interpreting a small distance as certainty. Both Shape and Ridge accepted montmorillonite as kaolinite in `f4-r7311`. Both accepted antigorite, an outside label, as actinolite in `f1-r1515`. The refusal score is a distance ratio with an extra distance factor. It is neither a probability nor a calibrated guarantee.

## Other wavelength windows

These reference-only comparisons use the same fixed folds and rules. Near adds 880–1000 nm. Broad uses four disjoint intervals reaching 2400 nm, as detailed in the [design](PROTOCOL.md). The Montmorillonite STx-1 record lacked sufficient broad coverage and was unavailable for both training and test in that comparison.

| Window | Method | Balanced accuracy | Forced correct | Accepted known | Errors among accepted | Accepted outside | Accepted blends |
|---|---|---:|---:|---:|---:|---:|---:|
| Near | Angle | 64.1% | 46/69 | 53/69 | 16/53 | 25/41 | 208/416 |
| Near | Shape | 77.2% | 54/69 | 50/69 | 2/50 | 6/41 | 183/416 |
| Near | Ridge | 78.3% | 55/69 | 52/69 | 3/52 | 7/41 | 193/416 |
| Broad | Angle | 86.1% | 60/68 | 50/68 | 2/50 | 7/41 | 123/404 |
| Broad | Shape | 100% | 68/68 | 57/68 | 0/57 | 3/41 | 58/404 |
| Broad | Ridge | 100% | 68/68 | 57/68 | 0/57 | 3/41 | 58/404 |

The broad diagnostic is an easier closed set. Both shape-based methods still accepted outside examples from Halloysite and Spessartine. Additional wavelengths and feature representation contributed more here than changing the classifier.

For the secondary ASD-instrument visible check, Angle got 9/20, Shape 12/20 and Ridge 15/20 before refusal. They accepted 7, 6 and 7 of 11 outside groups respectively. Sixteen of the 20 known ASD groups also have Beckman measurements in the catalog. Their matched specimens stay out of their own training folds. This small check reuses the archive and many specimens. Pairs reuse their parents and folds share training records. These are descriptive counts.

## Reproduce locally

Use Python 3.9 or newer and NumPy. This run was checked in Python 3.11.15 with NumPy 1.26.4 and Python 3.9.6 with NumPy 2.0.2. Obtain the original **ASCIIdata_splib07a.zip** from [USGS ASCII spectra](https://www.sciencebase.gov/catalog/item/586e8c88e4b0f5ce109fccae). The [specific native archive](https://www.sciencebase.gov/catalog/file/get/586e8c88e4b0f5ce109fccae?f=__disk__a7%2F4f%2F91%2Fa74f913e0b7d1b8123ad059e52506a02b75a2832) is 21,812,828 bytes. Keep it outside the repository. The reader checks SHA-256 `d232645740869a82aafcad5839448c50b1dc72965ce042d1374f29b7a798a91c` before loading selected records directly from the zip.

From this directory, supply a local archive path in `USGS_SPLIB07A` and a fresh path outside the repository in `EXAMPLES` for the optional replay.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m unittest -v test_study
python3 -B study.py "$USGS_SPLIB07A" --verify metrics.json
python3 -B study.py "$USGS_SPLIB07A" --verify metrics.json --examples "$EXAMPLES"
```

Without the archive variable, eight tests run and three archive checks skip. With it set, they also check all reference rankings independently using cosine similarity, verify disjoint groups and exact-curve separation, and reproduce the aggregate file. Use `--write` with a fresh path instead of `--verify` to save separate metrics. All calculations are offline. The aggregate file matched across both environments. Scores in the optional example export differed by at most 2.1 × 10⁻¹⁴, without changing a decision.

## Optional display export

The `mineral-examples-1` object contains `axis` in nm, a `traces` dictionary keyed by USGS record number prefixed with `r`, and 526 held-out `cases`. A case links one measured ID or two equally weighted blend IDs. Average their values to display a blend. The two `neighbors` always come from training and are ranked by spectral angle. A neighbor is a comparison reference, regardless of which classifier is selected. A `label` is only the proposed candidate. Check `accepted` to distinguish a refusal. Each method compares its score with its own fold-specific threshold. Display values are rounded to six decimals. The original computation uses unrounded inputs.

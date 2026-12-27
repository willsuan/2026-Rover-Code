# Can three suggestions cover a mineral mixture?

**Keep this as a research comparison.** On ten physical mixtures in the USGS library, a locally detrended sparse fit found 15 of 24 listed mineral occurrences in the visible band. It lost all 15 hits when three related references were removed. On a separate natural-rock and clay set, plain spectral angle beat that fit, 5 hits to 1. The library comparison gives no basis for reporting automatic composition.

These data are **reflectance spectra**. This experiment provides no accuracy estimate for a rover, absorbance, fluorescence intensity or biological interpretation. It uses no instrument driver or live inputs.

## What changed the answer

Each method gets up to three distinct mineral names, with no hint of the number of components. The table counts correct listed names across all records. Each reference exclusion applies to the entire cohort. Blank predictions and missing reference classes stay in the denominator. “Covered” means all listed names were in the local pursuit shortlist, even if extra names were present.

### Visible light, 420–780 nm

| USGS queries | References | Angle | Pursuit | Local angle | Local pursuit | Covered |
|---|---|---:|---:|---:|---:|---:|
| 10 ASDFR physical | Catalog | 2/24 | 5/24 | 13/24 | **15/24** | 2/10 |
| Same 10 | Related removed | 1/24 | 0/24 | 0/24 | **0/24** | 0/10 |
| 5 BECK physical | Catalog | 2/10 | 2/10 | 2/10 | 2/10 | 0/5 |
| Same 5 | Related removed | 2/10 | 1/10 | 2/10 | 2/10 | 0/5 |
| 22 BECK AMX | Catalog | 11/54 | 5/54 | 23/54 | 33/54 | 8/22 |
| Same 22 | Related removed | 7/54 | 3/54 | 16/54 | 10/54 | 0/22 |
| 9 BECK natural | Catalog | **5/18** | 1/18 | 2/18 | 1/18 | 0/9 |

* **Shared material matters.** The ASDFR recipes reuse three source materials. Removing the related spectra leaves no epidote candidate for eight occurrences. Local pursuit also misses all 16 remaining occurrences with available labels. Even with the full catalog, 15 of 30 suggestions fall outside the listed labels. No visible ASDFR shortlist matches its target set exactly.
* **Coverage matters.** GDS212 and GDS213 have 99 and 127 usable channels of 168. All methods withhold those two visible results. Local pursuit finds two listed names in nine suggestions on the three remaining BECK physical cases.
* **Areal cases are easier to overstate.** AMX8 lists calcite and dolomite. Local pursuit returns both plus hematite. Removing related references changes the three suggestions to kaolinite, topaz and azurite. AMX20 and AMX23 each exceed the three-name budget.

### Wider spectral windows

Each cell gives **angle → local pursuit** hits on the same records. The 1000–2400 nm comparison includes the two BECK physical samples missing visible coverage. It changes both the available wavelengths and the number of accepted queries. These are catalog windows. They imply no particular instrument coverage.

| Queries | References | 420–2400 nm | 1000–2400 nm |
|---|---|---:|---:|
| ASDFR physical | Catalog | 9 → 21 of 24 | 9 → 20 of 24 |
| ASDFR physical | Related removed | 8 → 8 of 24 | 5 → 8 of 24 |
| BECK physical | Catalog | 1 → 4 of 10 | 4 → 7 of 10 |
| BECK physical | Related removed | 1 → 3 of 10 | 3 → 6 of 10 |
| BECK AMX | Catalog | 25 → 47 of 54 | 21 → 46 of 54 |
| BECK AMX | Related removed | 23 → 47 of 54 | 18 → 47 of 54 |
| BECK natural | Catalog | 5 → 10 of 18 | 6 → 10 of 18 |

For [SD1093A, an altered volcanic rock](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/alunite_mixture_sd1093a.html), USGS notes a resemblance to goethite in the visible range. The visible local fit returns goethite, jarosite and azurite. Its broad fit returns pyrophyllite, alunite and lepidocrocite. The first two broad candidates match the catalog title. On natural material, other minerals may also be present.

## Run and audit

Use Python 3.11 with NumPy 1.26.4 and pytest from the [offline environment](../../offline/README.md#short-laptop-check). Download the original 21.8 MB `ASCIIdata_splib07a.zip` from [USGS ASCII files](https://www.sciencebase.gov/catalog/item/586e8c88e4b0f5ce109fccae). Keep it outside the checkout. From the repository root run the following with the local path substituted.

```sh
archive=/path/to/ASCIIdata_splib07a.zip
study=tools/science_review/mixture_study
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B "$study/challenge.py" "$archive"
python -B "$study/challenge.py" "$archive" --details | diff -u "$study/results.csv" -
python -B "$study/challenge.py" "$archive" --time
python -B -m pytest -p no:cacheprovider -q "$study/test_challenge.py"
```

The script checks the archive SHA-256 against the evaluated release. [Per-case results](results.csv) include all 249 query/window/catalog combinations, counts of valid channels, absent labels and four shortlists. They reuse 46 distinct queries. No difference in the second command means exact agreement. The unit tests need no archive. One arm64 laptop run took 0.91 ms median and 5.35 ms p95 per query across those 249 combinations, including features and all four rankings, excluding archive loading. Timings depend on hardware and library versions.

## Protocol and source limits

[USGS Spectral Library Version 7](https://doi.org/10.5066/F7RR1WDJ) contains physical and computed mixtures. [Cases](cases.csv) pairs the v7 record numbers and header IDs with the individual [USGS 2003 descriptions](https://pubs.usgs.gov/of/2003/ofr-03-395/datatable.html) for the same samples. These earlier descriptions provide recipe and source context. They do not establish that every numerical spectrum is identical across releases. Labels are coarse catalog names.

* **Physical samples.** Chapter S GDS310–319 are [prepared mineral mixtures](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/constructed_mixtures_chl_epid_calc.html). The excluded ASDFR bank loses [GDS301](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/M/epidote_gds301.html) derived from GDS297, [GDS304](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/M/calcite_gds304.html) derived from GDS298 and [GDS157](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/M/clinochlore_gds157.html) chlorite. The BECK set uses GDS76, 212, 213, 222 and 240. Excluding identified relatives removes six spectra. Some quartz sources lack a unique specimen ID.
* **AMX stress cases.** The BECK AMX1–24 titles describe areal or mixed constructions. [AMX1](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/alun_musc_pyro_amx1.html) and [AMX9](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/calc_kaol_amx9.html) explicitly use calculated spectra. The study makes no physical measurement claim for this cohort. [AMX12](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/kaolinite_muscovite_amx12.html) has conflicting sample identifiers and [AMX22](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/gyp_jar_mus_dic_amx22.html) has contradictory jarosite descriptions. Both stay unscored. The reduced bank drops 12 known or suspected related spectra. Only mineral names are scored, including a single montmorillonite label across variants.
* **Natural cases.** Nine additional BECK records with two title minerals were checked after fixing the methods. These labels are incomplete descriptions of natural rocks and clays. No matching specimen ID was found in the reference bank. There is no claim of exhaustive selection, independent field validation, or statistically independent recipes. These cohorts serve a different purpose from the [single-mineral grouped validation](../mineral_study/README.md).

**Reference bank.** Use Chapter M AREF entries marked a or b from the same sensor family as each query. Require all positive finite channels from 420–2400 nm to hold references fixed. This leaves 228 ASDFR spectra across 72 names and 260 BECK spectra across 129 names. The first title token supplies each name, grouping Clinochlore with Chlorite. Repeated preparations can favor common names. The reduced bank filters by sample codes listed in the relevant cohort, never by an individual target at inference time. It cannot rule out all shared material.

**Ranking.** The predictor receives numeric arrays, reference names and the window only. Query filenames, IDs, labels and component counts stay outside the predictor. On native wavelengths it masks nonpositive and nonfinite query values and withholds results below 98% coverage or above a 30 nm internal gap. No interpolation fills missing channels. Channel spacing weights the squared error. Angle ranks unit-length vectors by similarity. Pursuit picks the best positively correlated unused name at each step and refits nonnegative least squares over up to three candidate spectra. Local variants first subtract the wavelength-weighted mean within ±40 nm. Fit coefficients are discarded. No method estimates fractions or supplies calibrated confidence. The check concerns shortlist retrieval only.

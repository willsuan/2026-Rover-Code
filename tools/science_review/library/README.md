# Offline reference catalog

The optional SQLite database contains **190 measured spectra and 58,830 readings**. It keeps two different measurements on their own wavelength grids. Nothing here estimates what is in an unknown field sample. The builder needs local files. There are no network requests or device connections.

| Domain | Reference candidates | Evaluation only | Grid | Readings |
|---|---:|---:|---|---:|
| USGS mineral reflectance, fraction | 69 specimens in 9 classes, subject to fold exclusion | 41 specimens in 12 outside classes | 73 channels, 420–780 nm | 8,030 |
| Harvey inorganic absorbance, OD | 50 singles and pairs | 30 triples and quadruples | 635 channels, 380.5–899.5 nm | 50,800 |

## Open a local copy

Use Python 3.9 or newer. Reading the database requires only the standard library. Run from this directory with `DB` pointing to the supplied `reference.sqlite3`. `EXPORT` must be a new CSV path outside the repository.

```sh
python3 -B catalog.py summary "$DB"
python3 -B catalog.py list "$DB" absorbance
python3 -B catalog.py show "$DB" row-27
python3 -B catalog.py nearest "$DB" r154 --limit 3
python3 -B catalog.py compare "$DB" r154 r120
python3 -B catalog.py export "$DB" row-27 "$EXPORT"
```

The export transposes a single original absorbance row into `wavelength_nm,absorbance_od` columns for [the viewer](../TRACE_FORMAT.md). All signed values survive. Keep the adjacent `.csv.source.json` attribution and labels with that CSV. The sidecar contains the answer and must stay out of input features. The example `row-27` is an evaluation case. Reflectance export through this interface is blocked.

## Compare like with like

- **Minerals** use the original USGS record number prefixed by `r`. The source name, catalog label and specimen group are separate. Only a known specimen from another fold may serve as a candidate. No artificial blends or precomputed predictions enter the database.
- **Absorbance** IDs use the Excel row number including the header. The group is the workbook's analyte combination. Only development records from another group may serve as candidates. This excludes every three- and four-component label from reference retrieval. The database documents composition groups, with no assumed independence of acquisition sessions.
- **Comparisons are directional.** The first ID is the query. The second must be eligible for that query. Both `nearest` and `compare` use spectral angle in degrees on the stored vectors. Smaller angles indicate similar shapes. A result always has a nearest neighbor if candidates exist, even for an outside class. There is no calibrated confidence, classification or refusal model in this ranking.

The CLI opens SQLite read-only. [The schema](schema.sql) stores axis values once per domain. The `points` view returns wavelength and value with units. For model inputs use the `eligible_pairs` view with a specific query ID. Raw tables and `show` deliberately include answer labels for review. A direct SQL query can bypass study restrictions.

```sql
SELECT p.reference_id, x.wavelength_nm, x.value, x.unit
FROM eligible_pairs AS p
JOIN points AS x ON x.sample_id = p.reference_id
WHERE p.query_id = 'row-27'
ORDER BY p.reference_id, x.channel;
```

## Rebuild and verify

Keep source files, databases and exports outside the code checkout. Set `ROVER_MINERAL_EXAMPLES` to the [mineral study's original measured-trace export](../mineral_study/README.md#optional-display-export), `ROVER_HARVEY_WORKBOOK` to the original `Activity_Harvey_Spectral_Data_Set.xlsx`, and `DB` to a fresh path in an existing directory. The builder verifies the complete workbook SHA-256 and a canonical digest of only the mineral `axis` and `traces`. It requires openpyxl (tested with 3.1.5) and a filesystem supporting hard links for exclusive publication.

```sh
export ROVER_MINERAL_EXAMPLES ROVER_HARVEY_WORKBOOK
python3 -B catalog.py build "$ROVER_MINERAL_EXAMPLES" "$ROVER_HARVEY_WORKBOOK" "$DB"
python3 -B -W error -m unittest -v test_catalog
```

Six tests run without either source. Five more check original values, every query/reference pair, reproducibility, export metadata and the viewer round trip. The last test also requires Node and the adjacent `traces.js`. Database bytes can depend on SQLite version.

## Credits and transformations

- Kokaly et al. (2017), [USGS Spectral Library Version 7 Data](https://doi.org/10.5066/F7RR1WDJ). The [USGS record](https://www.usgs.gov/data/usgs-spectral-library-version-7-data) lists [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The mineral study selected measured Beckman absolute reflectance records, linearly interpolated them at 5 nm intervals and rounded to six decimals. The catalog preserves those display values. Angles can differ slightly from full-precision study calculations.
- David Harvey, ASDL, PITTCON 2018, [Spectral Data Set with Suggested Uses via Chemistry LibreTexts](https://chem.libretexts.org/Ancillary_Materials/Worksheets/Worksheets%3A_Analytical_Chemistry_II/Spectral_Data_Set_with_Suggested_Uses). The source page lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Preserve this credit and license with the educational data. The original `allSpec` sheet has seven metadata columns and 635 absorbance channels in H–XR. The catalog reorganizes the numerical readings and mol/L labels into tables and adds row IDs and study roles. No source workbook, measured data or generated database is included in the code directory.

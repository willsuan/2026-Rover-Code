# Spectrum text format

Use one normalized trace per file. Every file supplies its own wavelength grid. These examples use illustrative numbers.

**Absorbance**

```csv
wavelength_nm,absorbance_od
410,-0.02
500,0.024
```

**Intensity**

```csv
wavelength_nm,intensity_counts
400.5,-1
501,23.5
623,300
```

This reader accepts only the two-column format described here. An instrument export, including one from OceanView, may use different labels, columns or metadata. Confirm its units and layout before preparing a normalized copy. Keep the original file separately.

## Exact headers

Choose one first-column label and one second-column label. ASCII letter case is ignored. Runs of spaces in labels count as a single space.

| Column | Accepted labels |
|---|---|
| Wavelength | `wavelength_nm`, `wavelength nm`, `wavelength (nm)`, `wavelength(nm)`, `wavelength [nm]`, `wavelength[nm]` |
| Absorbance | `absorbance_od`, `absorbance OD`, `absorbance (OD)`, `absorbance(OD)`, `absorbance [OD]`, `absorbance[OD]` |
| Intensity | `intensity_counts`, `intensity counts`, `intensity (counts)`, `intensity(counts)`, `intensity [counts]`, `intensity[counts]` |

## Rules

- Use ASCII characters in UTF-8 text with an optional leading byte order mark. The entire file, including that mark, may contain up to 4 MiB (4,194,304 bytes).
- Put the header on line 1, followed by 1 to 50,000 sample rows. Use LF, CRLF or CR line endings. One final line ending is optional. Blank lines, comments and extra columns are rejected.
- Use a comma or one tab between the two fields throughout. Surrounding spaces are allowed. A field may be enclosed in double quotes. Embedded quotes, delimiters and multiline fields are unsupported.
- Alternatively use one or more spaces as the separator throughout, with no quotes. The entire header must match a known pair, such as `Wavelength (nm) Absorbance (OD)`.
- Supply finite decimal numbers with a period as the decimal point. A sign and decimal exponent are optional. Values such as `-.02` and `+2.4e-2` are valid. Values are read as JavaScript numbers. Overflow and nonzero values that round to zero are rejected.
- Wavelengths in nanometres must be positive and strictly increasing. The second column can contain negative values or zero. The reader preserves file order without sorting, filling gaps or resampling.

## Interface

Load `traces.js` as a classic script for local browser use and call `globalThis.RoverTraces.parse(text)`. In Node, use `require("./traces.js").parse(text)`. The argument is the decoded file content. An invalid file throws an error and returns no partial trace.

The two examples return the following objects, respectively.

```json
{"kind":"absorbance","unit":"OD","points":[[410,-0.02],[500,0.024]]}
```

```json
{"kind":"intensity","unit":"counts","points":[[400.5,-1],[501,23.5],[623,300]]}
```

Run `node --test tests/traces.test.cjs` in this directory to check the reader.

// One normalized, explicitly labeled spectrum per file. See TRACE_FORMAT.md.
(function () {
  "use strict";

  const MAX_BYTES = 4 * 1024 * 1024;
  const MAX_ROWS = 50000;
  const DECIMAL = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

  function labels(name, unit) {
    return [
      name + "_" + unit,
      name + " " + unit,
      name + " (" + unit + ")",
      name + "(" + unit + ")",
      name + " [" + unit + "]",
      name + "[" + unit + "]",
    ];
  }

  const axis = labels("wavelength", "nm");
  const kinds = [
    { kind: "absorbance", unit: "OD", names: labels("absorbance", "od") },
    { kind: "intensity", unit: "counts", names: labels("intensity", "counts") },
  ];

  function exceedsLimit(text, bytes) {
    if (bytes + text.length * 3 <= MAX_BYTES) return false;
    // Count UTF-8 bytes without allocating another copy of a large input.
    for (const character of text) {
      const code = character.codePointAt(0);
      bytes += code < 128 ? 1 : code < 2048 ? 2 : code < 65536 ? 3 : 4;
      if (bytes > MAX_BYTES) return true;
    }
    return false;
  }

  function fields(line, delimiter, number) {
    if (!line.trim()) throw new Error(`Line ${number} is blank.`);
    if (delimiter !== "\t" && line.includes("\t")) {
      throw new Error(`Line ${number} uses an unexpected tab delimiter.`);
    }
    const parts = delimiter ? line.split(delimiter, 3) : line.trim().split(/ +/, 3);
    if (parts.length !== 2 || parts.some((part) => !part.trim())) {
      throw new Error(`Line ${number} must contain exactly two nonempty fields.`);
    }
    return parts.map((part) => {
      const value = part.trim();
      if (!value.includes('"')) return value;
      if (!delimiter || !/^"[^"]+"$/.test(value)) {
        throw new Error(`Line ${number} has an invalid quoted field.`);
      }
      return value.slice(1, -1).trim();
    });
  }

  function header(line) {
    const delimiter = line.includes(",") ? "," : line.includes("\t") ? "\t" : "";
    const label = line.toLowerCase().replace(/ +/g, " ");
    // Match whole known labels for space-separated headers. For CSV and TSV,
    // the explicit boundary must also separate the two labels correctly.
    let type;
    if (delimiter) {
      const [first, second] = fields(label, delimiter, 1);
      if (axis.includes(first)) type = kinds.find((k) => k.names.includes(second));
    } else {
      const full = label.trim();
      type = kinds.find((k) => axis.some((x) => k.names.some((y) => full === x + " " + y)));
    }
    if (!type) {
      throw new Error(
        "Line 1 needs headers with units. Use wavelength_nm,absorbance_od or wavelength_nm,intensity_counts.",
      );
    }
    return { delimiter, kind: type.kind, unit: type.unit };
  }

  function decimal(text, name, line) {
    const value = Number(text);
    if (!DECIMAL.test(text) || !Number.isFinite(value)) {
      throw new Error(`Line ${line} requires a finite decimal ${name}.`);
    }
    if (value === 0 && /[1-9]/.test(text.split(/[eE]/, 1)[0])) {
      throw new Error(`Line ${line} has a ${name} too small to represent.`);
    }
    return value;
  }

  // Fast path for short, plain decimals. Both the integer mantissa and
  // divisor are exact below 10^15. Fall back to the complete parser for
  // longer numbers, exponents, quotes, spacing and all malformed fields.
  const powers = Array.from({ length: 16 }, (_, i) => 10 ** i);
  function plainNumber(text, start, end) {
    if (end - start > 15) return NaN;
    const negative = text.charCodeAt(start) === 45;
    if (negative || text.charCodeAt(start) === 43) start++;
    let dot = -1,
      value = 0;
    for (let i = start; i < end; i++) {
      const c = text.charCodeAt(i);
      if (c >= 48 && c <= 57) value = 10 * value + (c - 48);
      else if (c === 46 && dot < 0) dot = i;
      else return NaN;
    }
    if (start >= end || (dot === start && end === start + 1)) return NaN;
    if (dot >= 0) value /= powers[end - dot - 1];
    return negative ? -value : value;
  }

  // Store only line boundaries. Validation can then check a file without
  // building 50,000 display points or retaining every line as a substring.
  function lineEnds(text) {
    // Header, data and a sentinel position for overlong inputs. Stop before
    // allocating one entry per line of an oversized or malformed file.
    const ends = new Uint32Array(Math.min(MAX_ROWS + 2, text.length));
    let count = 0;
    if (text.includes("\r")) {
      const breaks = /\r\n?|\n/g;
      while (count <= MAX_ROWS && breaks.test(text)) ends[count++] = breaks.lastIndex;
    } else {
      let i = 0;
      while (count <= MAX_ROWS && (i = text.indexOf("\n", i) + 1)) ends[count++] = i;
    }
    if (text.length && ends[count - 1] !== text.length) ends[count++] = text.length;
    if (count > MAX_ROWS + 1) throw new Error("Spectrum exceeds 50000 data rows.");
    return ends.subarray(0, count);
  }

  function scan(text, points) {
    if (typeof text !== "string") throw new TypeError("Expected spectrum text.");
    const bom = text.startsWith("\uFEFF");
    // All accepted characters are single bytes except the initial BOM.
    const bytes = text.length + (bom ? 2 : 0);
    if (bytes > MAX_BYTES) throw new Error("Spectrum exceeds 4 MiB of UTF-8 text.");
    if (bom) text = text.slice(1);
    if (/[^\x20-\x7E\t\r\n]/.test(text)) {
      if (exceedsLimit(text, bom ? 3 : 0)) throw new Error("Spectrum exceeds 4 MiB of UTF-8 text.");
      throw new Error("Expected ASCII spectrum text with an optional initial UTF-8 BOM.");
    }
    const ends = lineEnds(text);
    if (!ends.length) throw new Error("Missing spectrum header and data.");
    const { delimiter, kind, unit } = header(text.slice(0, ends[0]));
    if (ends.length === 1) throw new Error("Expected at least one spectrum data row.");
    let previous = 0;
    for (let i = 1; i < ends.length; i++) {
      const start = ends[i - 1];
      let end = ends[i];
      if (text.charCodeAt(end - 1) === 10) end--;
      if (text.charCodeAt(end - 1) === 13) end--;
      const sep = delimiter ? text.indexOf(delimiter, start) : -1;
      if (sep > start && sep < end) {
        const nm = plainNumber(text, start, sep);
        const value = plainNumber(text, sep + 1, end);
        if (nm > previous && Number.isFinite(value)) {
          previous = nm;
          if (points) points.push([nm, value]);
          continue;
        }
      }
      const [x, y] = fields(text.slice(start, end), delimiter, i + 1);
      const nm = decimal(x, "wavelength", i + 1);
      if (nm <= 0) throw new Error(`Line ${i + 1} needs a positive wavelength in nm.`);
      if (nm <= previous) {
        throw new Error(`Line ${i + 1} violates strictly increasing wavelengths.`);
      }
      previous = nm;
      const value = decimal(y, kind, i + 1);
      if (points) points.push([nm, value]);
    }
    return { kind, unit, rows: ends.length - 1, bytes };
  }

  function parse(text) {
    const points = [];
    const { kind, unit } = scan(text, points);
    return { kind, unit, points };
  }

  const api = Object.freeze({ parse, inspect: (text) => scan(text) });
  if (typeof module === "object" && module && module.exports) {
    module.exports = api;
  } else {
    globalThis.RoverTraces = api;
  }
})();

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

  function exceedsLimit(text) {
    if (text.length > MAX_BYTES) return true;
    if (text.length * 3 <= MAX_BYTES) return false;
    // Count UTF-8 bytes without allocating another copy of a large input.
    let bytes = 0;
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

  function parse(text) {
    if (typeof text !== "string") throw new TypeError("Expected spectrum text.");
    if (exceedsLimit(text)) throw new Error("Spectrum exceeds 4 MiB of UTF-8 text.");
    if (text.startsWith("\uFEFF")) text = text.slice(1);
    if (/[^\x20-\x7E\t\r\n]/.test(text)) {
      throw new Error("Expected ASCII spectrum text with an optional initial UTF-8 BOM.");
    }
    // Bound allocations even for a file containing millions of short lines.
    const lines = text.split(/\r\n?|\n/, MAX_ROWS + 3);
    if (lines[lines.length - 1] === "") lines.pop();
    if (lines.length > MAX_ROWS + 1) throw new Error("Spectrum exceeds 50000 data rows.");
    if (!lines.length) throw new Error("Missing spectrum header and data.");
    const { delimiter, kind, unit } = header(lines[0]);
    if (lines.length === 1) throw new Error("Expected at least one spectrum data row.");
    const points = [];
    for (let i = 1; i < lines.length; i++) {
      const [x, y] = fields(lines[i], delimiter, i + 1);
      const nm = decimal(x, "wavelength", i + 1);
      if (nm <= 0) throw new Error(`Line ${i + 1} needs a positive wavelength in nm.`);
      if (points.length && nm <= points[points.length - 1][0]) {
        throw new Error(`Line ${i + 1} violates strictly increasing wavelengths.`);
      }
      points.push([nm, decimal(y, kind, i + 1)]);
    }
    return { kind, unit, points };
  }

  const api = Object.freeze({ parse });
  if (typeof module === "object" && module && module.exports) {
    module.exports = api;
  } else {
    globalThis.RoverTraces = api;
  }
})();

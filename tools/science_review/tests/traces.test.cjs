"use strict";

const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");
const { parse } = require("../traces.js");

const header = "wavelength_nm,absorbance_od";
const csv = header + "\n410,-.02\n500,+2.4e-2\n";
const expected = {
  kind: "absorbance",
  unit: "OD",
  points: [
    [410, -0.02],
    [500, 0.024],
  ],
};

test("classic script exposes a browser global with no imports or environment setup", () => {
  const source = readFileSync(require.resolve("../traces.js"), "utf8");
  const sandbox = vm.createContext({});
  vm.runInContext(source, sandbox);
  assert.deepEqual(Object.keys(sandbox), ["RoverTraces"]);
  const trace = sandbox.RoverTraces.parse(csv);
  assert.deepEqual(JSON.parse(JSON.stringify(trace)), expected);
  assert.throws(() => sandbox.RoverTraces.parse("1,2"), /headers with units/);
});

test("CommonJS traces keep independent axes and signed values in file order", () => {
  const a = parse(csv);
  const b = parse("\uFEFFwavelength_nm\tintensity_counts\r\n400.5\t-0\r\n501\t-19.5\r\n623.\t3E+2");
  assert.deepEqual(a, expected);
  assert.deepEqual(b, {
    kind: "intensity",
    unit: "counts",
    points: [
      [400.5, -0],
      [501, -19.5],
      [623, 300],
    ],
  });
  a.points[0][1] = 99;
  assert.deepEqual(parse(csv), expected);
});

test("explicit unit aliases, spacing and simple quoted fields", () => {
  for (const line of [
    "Wavelength (nm), Absorbance (OD)",
    " wavelength[nm] , ABSORBANCE[OD] ",
    "Wavelength   nm,Absorbance OD",
    '"Wavelength [nm]", "Absorbance [OD]"',
    "Wavelength(nm),Absorbance(OD)",
  ]) {
    assert.deepEqual(parse(line + '\r"410", "-.02"\r500, +2.4e-2'), expected);
  }
  assert.deepEqual(parse("Wavelength nm   Absorbance (OD)\n 410  -.02\n500 +2.4e-2 "), expected);
  assert.deepEqual(parse("Wavelength [nm]\tIntensity (counts)\n 411.2 \t 0 "), {
    kind: "intensity",
    unit: "counts",
    points: [[411.2, 0]],
  });
  assert.deepEqual(parse("wavelength_nm absorbance_od\n410 -.02\n500 +.024"), expected);
});

test("missing or ambiguous labels, units and column boundaries fail closed", () => {
  for (const heading of [
    "nm,OD",
    "wavelength,absorbance",
    "wavelength_nm,intensity",
    "Wavelength (nm),OD",
    "wavelength_um,absorbance_od",
    "wavelength_nm,absorbance_counts",
    "wavelength_nm,intensity_od",
    "intensity_counts,wavelength_nm",
    "wavelength,nm absorbance OD",
    "wavelength_nm,absorbance_od,time",
    "wavelength_nm\t,absorbance_od",
    "wavelength_nm;absorbance_od",
    "wavelength_nm absorbance_od extras",
    "wavelength_nm\tabsorbance_od\t",
    "123,456",
    "# notes",
    "constructor,toString",
  ])
    assert.throws(() => parse(heading + "\n400,1"), /Line 1/, heading);
});

test("malformed row invalidates the entire trace with a line number", () => {
  for (const row of [
    "420,1,2",
    "420,",
    ",1",
    "420",
    "420,   ",
    "420\t1",
    "420 1",
    "420,1\t",
    '420,"1',
    '"420"x,1',
    '420,"1,2"',
    '420,""',
    "420,NaN",
    "420,Infinity",
    "420,-Infinity",
    "420,1e309",
    "420,1e-999",
    "420,0xb",
    "420,1.2 V",
    "420,1_000",
    "420,1e",
    "420,.",
    "420,=1+2",
    "420nm,1",
    "NaN,1",
    "1e999,1",
    "   ",
    "",
  ])
    assert.throws(() => parse(header + "\n400,1\n" + row + "\n450,2"), /Line 3/, row);
  assert.throws(() => parse("wavelength_nm\tabsorbance_od\n420\t\t1"), /Line 2/);
  assert.throws(() => parse("wavelength_nm absorbance_od\n420\t1"), /Line 2/);
});

test("zero, negative, reversed and duplicate wavelengths cannot be repaired silently", () => {
  for (const x of ["-1", "0", "-0"]) {
    assert.throws(() => parse(header + "\n" + x + ",1"), /Line 2.*positive/);
  }
  for (const x of ["400", "4e2", "399.9999"]) {
    assert.throws(() => parse(header + "\n400,1\n" + x + ",2"), /Line 3.*increasing/);
  }
});

test("empty files, misplaced BOMs and hidden controls are rejected", () => {
  assert.throws(() => parse(null), /text/);
  assert.throws(() => parse(""), /header/);
  assert.throws(() => parse(header + "\n"), /at least one/);
  assert.throws(() => parse(csv + "\n"), /Line 4.*blank/);
  for (const c of ["\uFEFF", "\0", "\u00a0", "\u2028"]) {
    assert.throws(() => parse(header + "\n400," + c + "1"), /ASCII/);
  }
  assert.throws(() => parse("\uFEFF\uFEFF" + csv), /ASCII/);
});

test("50000 data rows plus header and final CRLF fit, another row does not", () => {
  const rows = Array.from({ length: 50000 }, (_, i) => i + 1 + ",-1").join("\r\n");
  const text = header + "\r\n" + rows + "\r\n";
  const trace = parse(text);
  assert.equal(trace.points.length, 50000);
  assert.deepEqual(trace.points[49999], [50000, -1]);
  assert.throws(() => parse(text + "50001,0"), /50000/);
  assert.throws(() => parse("\n".repeat(100000)), /50000/);
});

test("4 MiB is a UTF-8 byte limit including a leading BOM", () => {
  const max = 4 * 1024 * 1024;
  const prefix = "\uFEFF" + header + "\n400,-1";
  const exact = prefix + " ".repeat(max - Buffer.byteLength(prefix));
  assert.deepEqual(parse(exact).points, [[400, -1]]);
  assert.throws(() => parse(exact + " "), /4 MiB/);
  assert.throws(() => parse("é".repeat(max / 2 + 1)), /4 MiB/);
});

test("Validation without display points honors the same formats, bounds and line numbers", () => {
  const { inspect } = require("../traces.js");
  const examples = [
    csv,
    "\uFEFFwavelength_nm\tintensity_counts\r\n410.25\t-0\r411\t4E-6\n450\t+2.",
    'Wavelength (nm),Absorbance (OD)\n"401","-0.01"\r\n 402, 0.2\r',
    "Wavelength nm Absorbance (OD)\n401   .20\n500  5e-1\n",
  ];
  for (const text of examples) {
    const { kind, unit, points } = parse(text);
    assert.deepEqual(inspect(text), {
      kind,
      unit,
      rows: points.length,
      bytes: Buffer.byteLength(text),
    });
  }
  for (const bad of [
    "",
    "420,+",
    "420,-.",
    "420,1..5",
    "420,1,2",
    "420,1e-999",
    "420,1e309",
    "409,0",
    "410,0",
    "410.00,4",
    "420,\t1",
  ]) {
    const body = header + "\n410,0\r\n" + bad + "\r500,4";
    assert.throws(() => parse(body), /Line 3/);
    assert.throws(() => inspect(body), /Line 3/);
  }
  assert.throws(() => inspect("\n".repeat(100000)), /50000/);
});

test("Short decimal parsing and its fallback agree exactly with Number, including signed zero", () => {
  const values = [
    "-0",
    "-0.",
    "-.0",
    "+.3",
    "3.",
    "999999999999999",
    "0.7498219211111",
    "-.0000000000001",
    "1000000000000001",
    "-1.23456789012345678",
    "4.94e-324",
    "1e308",
  ];
  for (let k = 1; k <= 15; k++) {
    const digits = "847520135620914".slice(0, k);
    for (let i = 0; i <= k; i++) {
      const number = digits.slice(0, i) + "." + digits.slice(i);
      for (const sign of ["", "-", "+"]) values.push(sign + number);
    }
  }
  for (const delimiter of [",", "\t"]) {
    const source =
      header.replace(",", delimiter) +
      "\n" +
      values.map((v, i) => i + 1 + delimiter + v).join("\n");
    const parsed = parse(source);
    assert.deepEqual(
      parsed.points.map((p) => p[1]),
      values.map(Number),
    );
  }
});

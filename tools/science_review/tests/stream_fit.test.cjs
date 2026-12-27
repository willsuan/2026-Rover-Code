const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { replay, starts, modes } = require("../stream_fit.js");
const { ROVER_STREAM_EXAMPLES, ROVER_STREAM_PREDICTIONS } = process.env;

function mock() {
  const rows = [];
  for (const station of ["al", "au", "nb"])
    for (const year of [2024, 2025])
      for (let i = 1; i <= 5; i++) {
        const a = i + 0.2 * (year - 2024),
          b = i * i + (station.charCodeAt(1) % 5);
        rows.push({
          date: year + "-01-0" + i,
          station,
          lab: 1 + 2 * a + 3 * b,
          values: Array.from({ length: 451 }, (_, j) => (j % 2 ? a : b)),
        });
      }
  return rows;
}
test("Two components recover a two-direction response on separate brooks", () => {
  const data = mock(),
    before = JSON.stringify(data);
  for (const start of starts)
    for (const mode of modes) {
      const answers = replay(data, mode, start);
      assert.equal(answers.length, mode === "new_brook_all_years" ? 30 : 15);
      for (const p of answers) assert.ok(Math.abs(p.row.lab - p.estimate) < 1e-9);
    }
  assert.equal(before, JSON.stringify(data));
});
test("The held brook and future year cannot contribute targets or preprocessing", () => {
  const data = mock();
  const run = () => replay(data, modes[0], 250).filter((r) => r.brook === "Arthur");
  const ref = run().map((r) => r.estimate);
  for (const r of data) {
    if (r.station !== "nb" || r.date.startsWith("2025")) r.lab += 3000;
    if ((r.station !== "nb") !== r.date.startsWith("2025")) r.values.fill(10 ** 8);
  }
  const changed = run();
  assert.deepEqual(
    changed.map((r) => r.estimate),
    ref,
  );
  assert.ok(changed.every((r) => r.n === 5));
});
test("Unavailable settings fail and constant curves use the training mean", () => {
  const rows = mock();
  for (const r of rows) r.values.fill(1);
  assert.throws(() => replay(rows, "random", 250));
  assert.throws(() => replay(rows, modes[0], 520));
  assert.throws(() => replay([], modes[1], 250));
  const expected = rows.slice(20, 25).reduce((sum, r) => sum + r.lab / 5, 0);
  for (const p of replay(rows, modes[0], 250))
    if (p.brook === "Arthur") assert.equal(p.estimate, expected);
});
test(
  "Every out-of-group browser fit agrees with the independent Python report",
  { skip: !ROVER_STREAM_EXAMPLES || !ROVER_STREAM_PREDICTIONS },
  () => {
    const { rows } = JSON.parse(fs.readFileSync(ROVER_STREAM_EXAMPLES, "utf8"));
    const [header, ...values] = fs
      .readFileSync(ROVER_STREAM_PREDICTIONS, "utf8")
      .trim()
      .split(/\r?\n/)
      .map((x) => x.split(","));
    const lookup = new Map(values.map((r) => [r.slice(0, 3).join("/"), r]));
    assert.equal(lookup.size, 144);
    let checks = 0,
      maxDiff = 0;
    for (const mode of modes)
      for (const start of starts) {
        const col = header.indexOf(start === 250 ? "pls2" : "pls_from_" + start);
        for (const { row: r, estimate } of replay(rows, mode, start)) {
          const record = lookup.get([mode, r.station, r.date].join("/"));
          assert.equal(Number(record[3]), r.lab);
          maxDiff = Math.max(maxDiff, Math.abs(estimate - Number(record[col])));
          checks++;
        }
      }
    console.log("Individual PLS comparisons", checks, "Largest difference", maxDiff);
    assert.equal(checks, 720);
    assert.ok(maxDiff < 1e-9);
  },
);
test("Coastal comparison refuses incomplete inputs and a constant baseline channel", () => {
  const { transfer } = require("../stream_fit.js");
  const rows = Array.from({ length: 72 }, (_, i) => ({
    date: "2024-01-02",
    lab: 2 + i * 3,
    values: Array.from({ length: 451 }, (_, j) => i * (j + 1)),
  }));
  const predict = transfer(rows);
  const point = rows[4].values;
  assert.ok(Math.abs(predict(point).uv254 - rows[4].lab) < 1e-9);
  assert.throws(() => transfer(rows.slice(1)), /72 earlier/);
  assert.throws(() => predict(point.slice(1)), /451 finite/);
  assert.throws(() => predict(new Array(451)), /451 finite/);
  assert.throws(() => predict([...point.slice(0, -1), NaN]), /451 finite/);
  for (const r of rows) r.values[4] = 3;
  assert.throws(() => transfer(rows), /constant/);
});

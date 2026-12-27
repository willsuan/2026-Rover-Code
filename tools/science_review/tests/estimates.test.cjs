"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const E = require("../estimates.js");
const source = process.env.ROVER_HARVEY_EXAMPLES;
const optional = { skip: !source && "Set ROVER_HARVEY_EXAMPLES to the local study export." };
const standards = Array.from({ length: 4 }, (_, i) =>
  Array.from({ length: 4 }, (_, j) => +(i === j)),
);
const db = {
  axis: [405, 408, 410, 415],
  standards,
  cases: [{ id: "a", absorbance: [1, 0.2, -0.4, 0.7], actual: [1, 0.2, 0, 0.7] }],
  models: { "Single standards": { basis: standards, offset: [0, 0, 0, 0] } },
  report: { missing_component: { Cu: { threshold: 0.3 } } },
};
test("Nonnegative fit preserves signed source, and omitted components stay out", () => {
  const m = E.diagnostics(db, "a", "Single standards");
  assert.deepEqual(m.estimate, [1, 0.2, 0, 0.7]);
  assert.deepEqual(m.reconstructed, m.estimate);
  assert.deepEqual(m.source, [1, 0.2, -0.4, 0.7]);
  const omitted = E.estimate(db, "a", "Single standards", "observed", 0);
  assert.deepEqual(omitted.estimate, [0, 0.2, 0, 0.7]);
  assert.equal(omitted.refused, true);
  assert.equal(omitted.threshold, 0.3);
});
test("Wavelength perturbation interpolates at +4 nm with right-edge replication", () => {
  const shifted = E.estimate(db, "a", "Single standards", "shift").source;
  for (const [i, y] of [-0.1, 0.04, 0.48, 0.7].entries())
    assert.ok(Math.abs(shifted[i] - y) < 1e-14);
  const drift = E.estimate(db, "a", "Single standards", "background").source;
  assert.ok(Math.abs(drift[0] - 1.002) < 1e-14);
  assert.ok(Math.abs(drift[3] - 0.722) < 1e-14);
  assert.deepEqual(db.cases[0].absorbance, [1, 0.2, -0.4, 0.7]);
});
test("Only named teaching cases, methods and declared combinations are allowed", () => {
  assert.throws(() => E.estimate(db, "a", "constructor"));
  assert.throws(() => E.estimate(db, "x", "Single standards"));
  assert.throws(() => E.estimate(db, "a", "Single standards", "fake"));
  assert.throws(() => E.estimate(db, "a", "Single standards", "shift", 0));
  assert.throws(() => E.estimate(db, "a", "Single standards", "observed", 4));
});
test("All 3,600 component estimates reproduce the independent Python predictions", optional, () => {
  const all = JSON.parse(fs.readFileSync(source, "utf8"));
  let n = 0;
  for (const study of [all.full, all.visible]) {
    for (const c of study.cases) {
      const { predictions } = c;
      delete c.predictions;
      for (const [name, tests] of Object.entries(predictions)) {
        for (const [scenario, expected] of Object.entries(tests)) {
          const result = E.diagnostics(study, c.id, name, scenario);
          assert.equal(result.reconstructed.length, study.axis.length);
          for (const [i, y] of expected.entries()) {
            assert.ok(
              Math.abs(y - result.estimate[i]) < 5.2e-9,
              [name, c.id, scenario, i].join(" "),
            );
            n++;
          }
        }
      }
    }
  }
  assert.equal(n, 3600);
});
test(
  "All 192 leave-one-reference-out trials reproduce known and unknown refusal counts",
  optional,
  () => {
    const all = JSON.parse(fs.readFileSync(source, "utf8"));
    let n = 0;
    for (const study of [all.full, all.visible]) {
      const cases = study.cases.filter((c) => c.actual.filter((v) => v > 0).length === 3);
      let misses = 0;
      for (const [j, key] of all.components.entries()) {
        const counts = { known: 0, unknown: 0, refused_known: 0, refused_unknown: 0 };
        for (const c of cases) {
          const r = E.estimate(study, c.id, "Single standards", "observed", j);
          assert.equal(r.estimate[j], 0);
          const role = c.actual[j] > 0 ? "unknown" : "known";
          counts[role]++;
          if (r.refused) counts["refused_" + role]++;
          if (!r.refused && role === "unknown") {
            assert.ok(Math.abs(c.actual[j] - 0.1) < 1e-9);
            misses++;
          }
          n++;
        }
        for (const [k, v] of Object.entries(counts))
          assert.equal(study.report.missing_component[key][k], v);
      }
      assert.equal(misses, 10);
    }
    assert.equal(n, 192);
  },
);

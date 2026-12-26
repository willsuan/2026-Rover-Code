import { test } from "node:test";
import assert from "node:assert/strict";
import {
  alternatives,
  compact,
  drive,
  png,
  provenance,
  shapeOfForecast,
  validateGrip,
} from "./pack.mjs";
import { encode } from "./render.mjs";

const image =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
test("unknown labels and invalid sensor dimensions fail before packing", () => {
  provenance({ kind: "development", month: "Dec 2026" });
  assert.throws(
    () => provenance({ kind: "comparison", month: "Dec 2026" }),
    /provenance/,
  );
  assert.throws(
    () => provenance({ kind: "development", month: "December" }),
    /provenance/,
  );
  assert.match(png(image, 1, 1), /^data:image\/png/);
  for (const value of [image + "\n", image.slice(0, 20), "not an image"])
    assert.throws(() => png(value, 1, 1));
  assert.throws(() => png(image, 160, 160));
});
function map() {
  const fields = "x y z gray confidence radius_m first last nx ny nz";
  const d = {
    kind: "procedural",
    count: 2,
    stride_f32: 11,
    columns: fields.split(" "),
    frames: [{}, {}],
  };
  const rgb = Buffer.of(70, 80, 90, 100, 120, 140);
  const raw = Buffer.alloc(2 * 44);
  [
    2, 3, 4, 123, 0.25, 0.014, 0, 0, 0, 0, 1, 2.25, -1.25, 0, 111, 0.75, 0.025,
    0, 1, 0, 1, 0,
  ].forEach((v, i) => raw.writeFloatLE(v, i * 4));
  return { d, raw, rgb };
}
test("point storage preserves signed millimeters, colors, confidence, time and normals", () => {
  const { d, raw, rgb } = map();
  const chosen = compact(d, raw, rgb, 0.5);
  assert.deepEqual([chosen.count, chosen.total], [1, 2]);
  const data = Buffer.from(chosen.cloud, "base64");
  assert.equal(data.length, 16);
  assert.deepEqual(
    [0, 2, 4].map((i) => data.readInt16LE(i)),
    [1125, -625, 0],
  );
  assert.deepEqual(
    [...data.slice(6)],
    [100, 120, 140, 191, 25, 0, 1, 0, 127, 0],
  );
  assert.equal(compact(d, raw, rgb, 0).count, 2);
});
test("a field recording, inconsistent chronology or corrupt geometry cannot be used as a synthetic demonstration", () => {
  const { d, raw, rgb } = map();
  assert.throws(() => compact({ ...d, kind: "recording" }, raw, rgb, 0));
  assert.throws(() => compact(d, raw, rgb, 1));
  assert.throws(() => compact(d, raw, rgb.subarray(1), 0));
  for (const [k, v] of [
    [0, 66],
    [1, NaN],
    [4, 1.1],
    [5, 0],
    [6, -1],
    [7, 2],
    [8, Infinity],
    [10, 1.5],
  ]) {
    const bytes = Buffer.from(raw);
    bytes.writeFloatLE(v, k * 4);
    assert.throws(() => compact(d, bytes, rgb, 0));
  }
});
test("a parked grip cannot be presented as a successful pickup", () => {
  const d = {
    format: "paired-grip-demo-v1",
    scope: "synthetic",
    frames_per_camera: 9,
    obstacles: [],
    destination_m: [0, 0, 0],
    table_z_m: 0,
    views: [{}, {}],
    decisions: {
      baseline: { proposed: false },
      fused: { proposed: false, verified: false, trace: [] },
    },
  };
  validateGrip(d, false);
  assert.throws(() => validateGrip(d, true), /outcome/);
  assert.throws(() => validateGrip({ ...d, approval: true }, false), /record/);
  d.decisions.fused.trace.push({ ms: 0 });
  assert.throws(() => validateGrip(d, false), /outcome/);
});
test("the road and its comparison must be unique", () => {
  const row = { part: "example", index: 0 };
  const d = {
    format: "swept-clearance-view-1",
    sampleMs: 20,
    stepMs: 2,
    thresholdN: 1,
    courses: [row, row],
  };
  assert.throws(() => drive(d, ["example", 0], true), /Unidentified/);
  assert.throws(() => drive(d, ["example", 9], false), /Unidentified/);
  assert.throws(
    () => drive({ ...d, sampleMs: 200 }, ["example", 0], false),
    /Unknown/,
  );
});
test("an empty or out-of-range render fails before opening an encoder", async () => {
  for (const [lo, hi] of [
    [0, 0],
    [400, 300],
    [-1, 300],
    [1, 2],
    [0, 501],
    [NaN, 200],
  ])
    await assert.rejects(
      () => encode(null, { fps: 30, duration: 500 }, "unused.mp4", lo, hi, 960),
      /Invalid cut/,
    );
});

test("a plotted search keeps the winner and admits no untested duplicates", () => {
  const after = { candidates: 200, declined: false };
  const candidate = {
    id: 0,
    knots: [0, 0, 0],
    coarseCost: 20,
    coarseGap: 0.03,
    chosen: false,
    poses: Array.from({ length: 49 }, (_, i) => [i / 16, 0.12, 0]),
  };
  const winner = { ...candidate, id: 61, chosen: true };
  const sample = (curves) =>
    alternatives({ total: 200, searched: true, curves }, after);
  assert.equal(sample([candidate, winner]).curves.length, 2);
  assert.equal(
    alternatives(
      { total: 1, searched: false, curves: [] },
      { candidates: 1, declined: true },
    ).searched,
    false,
  );
  for (const other of [
    candidate,
    { ...winner, chosen: false },
    { ...winner, id: 200 },
    { ...winner, poses: [] },
    { ...winner, coarseGap: NaN },
  ])
    assert.throws(() => sample([candidate, other]), /search/);
});

test("straddling requires the centerline, both tire rows and the verified minimum", () => {
  const body = {
    hubs: [-0.42, 0.42].flatMap((y) => [-0.43, 0, 0.43].map((x) => [x, y])),
    radius: 0.025,
    halfWidth: 0.045,
    halfLength: 0.14,
    shafts: Array.from({ length: 8 }, () => [
      0.4, 0.36, 0.135, 0.2, 0.36, 0.28,
    ]),
  };
  const survey = {
    forecast: [
      [0, 0, 0],
      [1, 0, 0],
      [2, 0, 0],
    ],
    boxes: [[0.9, -0.2, 1.1, 0.2, 0.15]],
    margins: [[0.02, 0.06]],
    sampling: 0.01,
    required: 0.012,
  };
  const check = (delta = {}, minGap = 0.02) =>
    shapeOfForecast(body, { ...survey, ...delta }, { minGap });
  assert.equal(check().smallest, 0.02);
  assert.throws(() => check({}, 0.03), /envelope/);
  assert.throws(() => check({ sampling: 0.05 }), /envelope/);
  assert.throws(() => check({ required: 0.025 }), /envelope/);
  assert.throws(() => check({ forecast: [[0.4, 0, 0]] }), /straddling/);
  assert.throws(() => check({ forecast: [[1, 0, Math.PI / 2]] }), /straddling/);
});

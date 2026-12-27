"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const vm = require("node:vm");
const { bounds, envelope, nearest } = require("../plot_math.js");

test("a classic browser script exposes the same API without imports or a DOM", () => {
  const browser = {};
  vm.runInNewContext(fs.readFileSync(require.resolve("../plot_math.js"), "utf8"), browser);
  const api = browser.RoverPlotMath;
  assert.deepEqual(Object.keys(api).sort(), ["bounds", "envelope", "nearest"]);
  assert.equal(api.nearest([[400, 2]], 400), 0);
  assert.equal(api.envelope([[400, 2]], 399, 401, 1)[0][1], 2);
  assert.equal(api.bounds([[400, -2]], 399, 401)[0], -2);
});

test("empty traces, singleton traces and disjoint windows", () => {
  assert.deepEqual(envelope([], 1, 2, 1), []);
  assert.equal(bounds([], 1, 2), null);
  assert.equal(nearest([], 1), -1);
  const point = [[500, -0.2]];
  assert.deepEqual(envelope(point, 500, 500, 1), point);
  assert.deepEqual(bounds(point, 500, 500), [-0.2, -0.2]);
  assert.equal(nearest(point, 500), 0);
  for (const x of [499, 501]) {
    assert.deepEqual(envelope(point, x, x + 0.5, 1), []);
    assert.equal(bounds(point, x, x + 0.5), null);
    assert.equal(nearest(point, x), -1);
  }
});

test("nearest uses each trace's own nonuniform grid and favors the lower wavelength on ties", () => {
  const a = [
    [400, 0],
    [410, 2],
    [414, 9],
    [520, -1],
  ];
  const b = [
    [401, 2],
    [413, 8],
    [414, 1],
    [508, -3],
    [540, 9],
  ];
  assert.equal(nearest(a, 400), 0);
  assert.equal(nearest(a, 520), 3);
  assert.equal(nearest(a, 414), 2);
  assert.equal(nearest(a, 412), 1);
  assert.equal(
    nearest(
      [
        [400, 0],
        [400.2, 4],
      ],
      400.1,
    ),
    0,
  );
  assert.equal(nearest(a, 412.01), 2);
  assert.equal(nearest(b, 412.01), 1);
  assert.equal(nearest(a, 399.999), -1);
  assert.equal(nearest(a, 520.001), -1);
  assert.equal(nearest(b, 520.001), 3);
});

test("each column retains first, peak, trough and last in acquisition order", () => {
  const data = [0, 70, 9, -42, 1, 8, -87, 3, 99, 4, 2].map((y, i) => [400 + i, y]);
  assert.deepEqual(
    envelope(data, 400, 410, 2),
    [0, 1, 3, 4, 5, 6, 8, 10].map((i) => data[i]),
  );
  assert.deepEqual(bounds(data, 400, 410), [-87, 99]);
  assert.deepEqual(envelope(data, 400, 410, 1), [data[0], data[6], data[8], data[10]]);
});

test("flat, repeated and endpoint extrema never duplicate a vertex", () => {
  const flat = [
    [1, 5],
    [2, 5],
    [3, 5],
    [4, 5],
  ];
  assert.deepEqual(envelope(flat, 1, 4, 1), [flat[0], flat[3]]);
  const repeated = [
    [1, 9],
    [2, 9],
    [3, -1],
    [4, -1],
    [5, 0],
  ];
  assert.deepEqual(envelope(repeated, 1, 5, 1), [repeated[0], repeated[2], repeated[4]]);
  assert.deepEqual(envelope(repeated, 1, 5, 100), repeated);
});

test("zoom includes exactly one clipping neighbor each side while bounds exclude both", () => {
  const data = [
    [1, 8],
    [3, -900],
    [6, 1],
    [11, 4],
    [22, 900],
    [45, 0],
  ];
  assert.deepEqual(envelope(data, 5, 12, 2), data.slice(1, 5));
  assert.deepEqual(envelope(data, 6, 11, 2), data.slice(1, 5));
  assert.deepEqual(bounds(data, 6, 11), [1, 4]);
  assert.deepEqual(bounds(data, 6, 6), [1, 1]);
  assert.deepEqual(envelope(data, 7, 8, 50), data.slice(2, 4));
  assert.equal(bounds(data, 7, 8), null);
  assert.deepEqual(envelope(data, 0, 4, 5), data.slice(0, 3));
  assert.deepEqual(envelope(data, 20, 50, 5), data.slice(3));
});

test("a chart's envelope has the exact source bounds for its own window", () => {
  const data = Array.from({ length: 530 }, (_, i) => [300 + (i * i) / 256, ((i * 23) % 127) - 60]);
  data[42][1] = -1e4;
  data[281][1] = 1e4;
  const start = data[42][0],
    end = data[281][0];
  for (const [lo, hi] of [
    [200, 299], // disjoint
    [300.001, 300.002], // between two readings
    [start, start],
    [start, end],
    [start + 0.01, end - 0.01], // both extrema are clipping neighbors
    [200, 1500],
  ]) {
    for (const width of [1, 2, 17, 4000]) {
      assert.deepEqual(bounds(envelope(data, lo, hi, width), lo, hi), bounds(data, lo, hi));
    }
  }
});

test("display pairs can be modified without changing source data", () => {
  const data = Object.freeze([
    Object.freeze([1, -2]),
    Object.freeze([2, 3]),
    Object.freeze([3, 5]),
  ]);
  const shown = envelope(data, 1.5, 2.5, 20);
  for (const p of shown) p[1] = 0;
  assert.deepEqual(data, [
    [1, -2],
    [2, 3],
    [3, 5],
  ]);
});

test("invalid ranges and hidden charts yield no rendered samples", () => {
  const data = [
    [1, 0],
    [2, 3],
  ];
  for (const width of [0, -1, NaN, Infinity]) assert.deepEqual(envelope(data, 1, 2, width), []);
  for (const [a, b] of [
    [2, 1],
    [NaN, 2],
    [1, Infinity],
  ]) {
    assert.equal(bounds(data, a, b), null);
    assert.deepEqual(envelope(data, a, b, 1), []);
  }
  assert.equal(nearest(data, NaN), -1);
});

test("dense irregular grids retain each occupied column's extrema and bound output size", () => {
  const data = Array.from({ length: 65537 }, (_, i) => [
    300 + (i / 4096) ** 2,
    ((i * 7) % 103) - 51,
  ]);
  data[12345][1] = -1234;
  data[50001][1] = 2345;
  const min = 302,
    max = 545;
  for (const width of [1, 23, 511]) {
    const shown = envelope(data, min, max, width);
    assert.ok(shown.length <= width * 4 + 2);
    assert.ok(shown.every((p, i) => !i || p[0] > shown[i - 1][0]));
    assert.deepEqual(bounds(shown, min, max), [-1234, 2345]);
    const byX = new Map(shown);
    const buckets = Array.from({ length: width }, () => []);
    for (const point of data) {
      if (point[0] < min || point[0] > max) continue;
      const col = Math.floor(((point[0] - min) / (max - min)) * width);
      buckets[Math.min(col, width - 1)].push(point);
    }
    for (const samples of buckets) {
      if (!samples.length) continue;
      const low = samples.reduce((p, q) => (q[1] < p[1] ? q : p));
      const high = samples.reduce((p, q) => (q[1] > p[1] ? q : p));
      for (const [x, y] of [samples[0], low, high, samples.at(-1)]) assert.equal(byX.get(x), y);
    }
  }
});

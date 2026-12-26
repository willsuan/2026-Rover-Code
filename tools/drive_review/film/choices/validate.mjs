// Only the fixed, original simulated development panel may enter the player.
import { strict as assert } from "node:assert";

const keys = ["sadl", "ensemble", "paired", "student"];
const starts = [168, 15, 111, 0, 36];
const matches = (sha) => typeof sha === "string" && /^[a-f0-9]{64}$/.test(sha);
function list(a, n) {
  assert.ok(Array.isArray(a));
  assert.equal(a.length, n);
}
function vector(a, n) {
  list(a, n);
  assert.ok(a.every(Number.isFinite));
}
function orientation(q) {
  vector(q, 4);
  assert.ok(Math.abs(Math.hypot(...q) - 1) < 0.000002, "Quaternion length");
}
function trajectory(a, b) {
  const [x0, y0, h] = a.origin;
  const c = Math.cos(h),
    s = Math.sin(h);
  for (const [i, p] of b.poses.entries()) {
    vector(p, a.fixture.names.length * 7);
    for (let j = 3; j < p.length; j += 7) orientation(p.slice(j, j + 4));
    if (i % 5 !== 0) continue;
    const [x, y, t] = i ? b.path[i / 5 - 1] : [0, 0, 0];
    // Body poses are rounded to six places. Path points are float32 in the launch frame.
    assert.ok(
      Math.hypot(p[0] - x0 - c * x + s * y, p[1] - y0 - s * x - c * y) <
        0.000002,
      "Body center differs from the measured path",
    );
    const [qx, qy, qz, qw] = p.slice(3, 7);
    const delta =
      Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)) - h - t;
    assert.ok(
      Math.abs(Math.atan2(Math.sin(delta), Math.cos(delta))) < 0.000003,
      "Heading differs from the measured path",
    );
  }
}
function flags(a, n) {
  list(a, n);
  assert.ok(a.every((b) => typeof b === "boolean"));
}
function rgb(data, n) {
  assert.ok(typeof data === "string" && data.length === 4 * Math.ceil(n / 3));
  const raw = Buffer.from(data, "base64");
  assert.equal(raw.byteLength, n);
  assert.equal(raw.toString("base64"), data);
}
function choices(a, allowed, baseline) {
  assert.deepEqual(
    Object.keys(a).sort(),
    baseline ? ["endpoint"] : ["direct", "endpoint", "latent"],
  );
  for (const picks of Object.values(a)) {
    list(picks, 5);
    for (const p of picks)
      assert.ok(
        Number.isInteger(p) &&
          (allowed.some(Boolean) ? p >= 0 && p < 7 && allowed[p] : p === -1),
      );
  }
}
export function check(book) {
  assert.equal(book.format, "drive-choices-1");
  assert.equal(book.scope, "simulation-development");
  const e = book.evidence;
  assert.equal(
    e.models,
    "462980696e02bb7885f2052ccaa308bca6c6eb4f83e3e41e4be96995c130c6d1",
  );
  assert.equal(
    e.restored,
    "093bc9b4d029d162b978835a96da08a24b4fb959d62a4460684ddbb2a5802641",
  );
  assert.equal(
    e.source,
    "c2379e71fbb35acc1686584f98e29ec59e2fab31ce398e1833f2eb91b4626353",
  );
  assert.equal(
    e.forecasts,
    "b375410f8d696b327b1159e8248c2df28e1b8217122e15124f44ecc3dd2c8457",
  );
  assert.ok(
    (e.calibration === null && e.video === null) ||
      (matches(e.calibration) && matches(e.video)),
  );
  if (e.generator !== null)
    assert.equal(
      e.generator,
      "e69d8861a6a14b5386774030ed00bbf297d5d03d1c9abd0e8f730cca2dbcd3c1",
    );
  list(book.goals, 5);
  assert.deepEqual(
    book.goals,
    [0, -0.3, -0.15, 0.15, 0.3].map((y) => [1.2, y, 0]),
  );
  list(book.cards, starts.length);
  for (const [i, a] of book.cards.entries()) {
    assert.equal(a.part, "dev");
    assert.equal(a.source, e.source);
    assert.equal(a.index, starts[i]);
    assert.equal(a.clock_ms, 20);
    assert.equal(a.simulation, true);
    assert.equal(a.format, "restored-drives-1");
    vector(a.origin, 3);
    flags(a.support, 7);
    vector(a.strip, 7);
    assert.ok(a.strip.every((v) => v >= 0 && v <= 1));
    assert.ok(matches(a.shard));
    list(a.options, 7);
    const f = a.fixture;
    assert.equal(f.names[0], "base_link");
    assert.ok(Number.isFinite(f.mass) && f.mass > 0);
    assert.equal(new Set(f.parts.map((p) => p.id)).size, f.parts.length);
    assert.equal(new Set(f.names).size, f.names.length);
    assert.ok(
      f.names.length >= 10 && f.names.length <= 14 && f.parts.length < 30,
    );
    for (const shape of f.parts) {
      vector(shape.size, 3);
      vector(shape.p, 3);
      orientation(shape.q);
      assert.ok(["sphere", "box", "cylinder", "capsule"].includes(shape.kind));
      assert.ok(shape.size[0] > 0 && shape.size.every((x) => x >= 0));
      assert.ok(
        Number.isInteger(shape.body) &&
          shape.body >= -1 &&
          shape.body < f.names.length,
      );
    }
    rgb(a.camera, 4 * 60 * 96 * 3);
    if (e.generator === null) assert.equal(a.generated, null);
    else {
      assert.equal(a.generated.draw, 0);
      for (const name of ["mean", "flow"])
        rgb(a.generated[name], 7 * 4 * 15 * 24 * 3);
    }
    list(a.disagreement, 7);
    for (const [index, b] of a.options.entries()) {
      vector(a.disagreement[index], 4);
      assert.equal(b.slot, index);
      list(b.poses, 101);
      assert.deepEqual(b.poses[0], a.options[0].poses[0]);
      assert.ok(a.disagreement[index].every((v) => v >= 0));
      assert.ok(Number.isFinite(b.peak) && b.peak >= 0);
      list(b.path, 20);
      list(b.commands, 20);
      vector(b.slip, 20);
      vector(b.tilt, 20);
      for (const t of b.path) vector(t, 3);
      trajectory(a, b);
      for (const t of b.commands) vector(t, 2);
      rgb(b.measured, 4 * 15 * 24 * 3);
      if (b.contact) {
        const { ms, n, point, part } = b.contact;
        assert.ok(
          ms >= 0 && ms <= 2000 && ms % 2 === 0 && n > 1 && n <= b.peak + 0.001,
        );
        vector(point, 3);
        assert.ok(
          f.parts.some((p) => p.id === part) && !part.startsWith("tire"),
        );
      } else {
        assert.equal(b.contact, null);
        assert.ok(b.peak <= 1);
      }
    }
    assert.deepEqual(Object.keys(a.predictions).sort(), [...keys].sort());
    for (const name of keys) {
      const p = a.predictions[name];
      vector(p.score, 7);
      assert.ok(p.score.every((s) => s >= 0 && s <= 1));
      list(p.states, 7);
      for (const curve of p.states) {
        list(curve, 4);
        for (const t of curve) vector(t, 5);
      }
      choices(p.raw, a.support, name === "paired");
      if (e.calibration === null) assert.equal(p.guard, undefined);
      else {
        const g = p.guard;
        assert.ok(
          [g.height, g.threshold].every(
            (v) => Number.isFinite(v) && v >= 0 && v <= 1,
          ),
        );
        for (const mask of [g.options, g.geometry, g.individual])
          flags(mask, 7);
        list(g.radius, 7);
        for (let j = 0; j < 7; j++) {
          vector(g.radius[j], 4);
          assert.ok(g.radius[j].every((r) => r >= 0));
          assert.equal(g.geometry[j], a.support[j] && a.strip[j] < g.height);
          assert.equal(
            g.individual[j],
            a.support[j] && p.score[j] < g.threshold,
          );
          assert.equal(g.options[j], g.geometry[j] && g.individual[j]);
        }
        assert.equal(
          g.status,
          !a.support.some(Boolean)
            ? "no_image_support"
            : !g.geometry.some(Boolean)
              ? "geometry_veto"
              : !g.options.some(Boolean)
                ? "risk_veto"
                : "simulation_choices",
        );
        choices(g.selected, g.options, name === "paired");
      }
    }
  }
}

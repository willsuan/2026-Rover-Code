// Independent consistency checks on both selected simulation fixtures.
import { strict as assert } from "node:assert";

const cases = [
  ["B/129", 3400, [3802, null, null, 3816, 3802]],
  ["D/172", 2400, [null, 3558, 3072, 3046, 3102]],
];
function matrix(data, n, m) {
  assert.equal(data.length, n);
  for (const row of data)
    assert.ok(row.length === m && row.every(Number.isFinite));
}
export function check(a) {
  assert.equal(a.format, "passive-braking-1");
  assert.equal(a.scope, "selected-simulation");
  assert.equal(a.threshold, 1);
  assert.equal(a.sample, 20);
  assert.deepEqual(a.delay, [0, 100, 200, 400]);
  assert.equal(a.cases.length, 2);
  assert.equal(
    a.grid.source,
    "eea459e3d5337c69daadd8da29211988c67e68afccbafa8aec6a8eabd4e1c584",
  );
  assert.equal(a.grid.rows.length, 66);
  for (const [i, scene] of a.cases.entries()) {
    const [name, at, events] = cases[i];
    assert.equal(scene.name, name);
    const { ms, observed, gap } = scene.signal;
    assert.equal(ms, at);
    assert.equal(scene.signal.horizon, 600);
    assert.ok(observed.length > 1 && Number.isFinite(gap) && gap <= 0);
    assert.deepEqual(observed.at(-1), [at, gap]);
    assert.ok(
      observed.every(
        ([t, v], n) =>
          Number.isFinite(v) && n * 200 === t && (t === at || v > 0),
      ),
    );
    const [ref] = scene.runs;
    const grid = a.grid.rows.filter((row) => row.road === name);
    assert.equal(grid.length, 33);
    const base = grid.find(
      (row) => row.step === 2 && row.change === "baseline",
    );
    const changes = new Set(grid.map((x) => x.change));
    assert.equal(changes.size, 11);
    for (const step of [1, 2, 4]) {
      const rows = grid.filter((r) => r.step === step);
      assert.deepEqual(new Set(rows.map((x) => x.change)), changes);
      for (const { original, delays } of rows) {
        assert.equal(delays.length, 31);
        for (const t of [original, ...delays])
          assert.ok(
            t === null ||
              (Number.isInteger(t) && t >= 0 && t <= 8200 && t % step === 0),
          );
      }
    }
    assert.equal(scene.runs.length, 5);
    for (const [j, r] of scene.runs.entries()) {
      matrix(r.poses, 411, scene.fixture.names.length * 7);
      matrix(r.requests, 410, 4);
      matrix(r.motion, 411, 6);
      assert.equal(r.cut, j ? at + a.delay[j - 1] : null);
      assert.equal(r.contact.first_ms, events[j]);
      assert.equal(
        r.contact.first_ms,
        j ? base.delays[a.delay[j - 1] / 20] : base.original,
      );
      assert.equal(r.impacts[0]?.ms ?? null, events[j]);
      for (const h of r.impacts) {
        assert.ok(h.ms % 2 === 0 && h.n > 1 && !h.part.startsWith("tire"));
        assert.ok(scene.fixture.parts.some((p) => p.id === h.part));
      }
      const end = r.poses.at(-1);
      assert.ok(
        Math.abs(
          Math.hypot(end[0] - scene.goal[0], end[1] - scene.goal[1]) -
            r.endpoint.error,
        ) < 2e-6,
      );
      if (!j) continue;
      const u = r.cut / 20;
      for (const source of ["requests", "motion", "poses"]) {
        const k = source === "requests" ? u : u + 1;
        assert.deepEqual(r[source].slice(0, k), ref[source].slice(0, k));
      }
      assert.ok(r.requests.slice(u).every(([l, h]) => l === 0 && h === 0));
      for (let n = 0; n < 2; n++) {
        const first = r.requests.findIndex(
          (row, t) => row[2 + n] !== ref.requests[t][2 + n],
        );
        assert.equal(r.servo[n], first * 20);
      }
      assert.ok(
        Math.abs(r.motion.at(-1)[4] - r.motion[u][4] - r.travel) < 1.1e-6,
      );
    }
  }
}

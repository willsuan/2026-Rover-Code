import test from "node:test";
import assert from "node:assert/strict";
import { gunzipSync } from "node:zlib";
import { readFile } from "node:fs/promises";
import { build } from "esbuild";
import { check } from "./check.mjs";
import { sha } from "../pack.mjs";

const src = (file) => readFile(new URL(file, import.meta.url));
const input = gunzipSync(await src("eyes.json.gz"));
const book = JSON.parse(input);
const { outputFiles } = await build({
  entryPoints: ["film/sightlines/geometry.ts"],
  bundle: true,
  platform: "node",
  format: "esm",
  write: false,
});
const { inspect, center, ray, project, shift } = await import(
  "data:text/javascript;base64," +
    Buffer.from(outputFiles[0].contents).toString("base64")
);

test("all 30 exposures retain the recorded pixels", () => {
  assert.equal(
    sha(input),
    "f70c14cfcdad1d0e91aaa45e583eec93ffb25df725186c0a2305ad2fdffd17ce",
  );
  check(book);
  const cloned = JSON.parse(input);
  const p = cloned.album[cloned.episodes[0].views[0].images[0]];
  p.bytes = p.bytes.slice(0, 70) + "????" + p.bytes.slice(74);
  assert.throws(() => check(cloned), /compressed/);
});
test("the shared yaw fault and lost reads are mandatory", () => {
  for (const change of [
    (data) => {
      data.episodes[1].truth.hit = true;
    },
    (data) => {
      data.episodes[3].views[1].depth = "a".repeat(64);
    },
    (data) => {
      data.episodes.at(-1).views[3].tracking.requested =
        data.episodes.at(-1).views[2].tracking.requested;
    },
    (data) => {
      data.episodes[0].views[0].images[0] = "https://invalid.example";
    },
    (data) => {
      data.decode.appearance.readable.least_ink_hidden.push(17);
    },
    (data) => {
      data.approval = true;
    },
    (data) => {
      data.episodes[3].extra.views[1].camera.origin[0] += 1;
    },
  ]) {
    const data = JSON.parse(input);
    change(data);
    assert.throws(() => check(data));
  }
});
test("disjoint browser clips match integrated areas on 264 views", async () => {
  const evidence = async (name) =>
    JSON.parse(
      await src("../../../../experiments/sightlines/data/" + name + ".json"),
    );
  const scenes = await evidence("geometry"),
    limits = await evidence("limits");
  let seen = 0,
    max = 0;
  for (const item of scenes.items)
    for (const t of item.tests) {
      const r = limits.items.find(
        (r) =>
          r.index === item.index &&
          r.part === item.part &&
          r.eye === t.eye &&
          r.code === t.code,
      );
      const solids = item.boxes.map((o) => ({
        ...o,
        name: o.name.replace("barrier_", "block"),
        size: o.half.map((v) => 2 * v),
      }));
      for (const p of r.options) {
        const actual = inspect(
          solids,
          t.corners,
          shift(t.camera, p.shift),
          book.cells[t.code - 40],
        );
        assert.ok(Number.isFinite(actual.fraction));
        max = Math.max(max, Math.abs(actual.fraction - p.value));
        seen++;
      }
    }
  assert.equal(seen, 264);
  assert.ok(max < 1e-8, String(max));
});
test("projection distinguishes same marker corners and different optical setups", () => {
  const [a, , , , , z] = book.episodes;
  for (let i = 0; i < 2; i++) {
    for (let k = 0; k < 10; k++)
      for (let j = 0; j < 4; j++) {
        const points = z.views
          .slice(1, 3)
          .map((v) => project(v.cameras[i], v.corners[k][j]));
        assert.ok(
          Math.hypot(...points[0].map((p, t) => p - points[1][t])) < 1e-5,
        );
      }
    const object = (v) =>
      ray(a.solids, v.cameras[i].origin, center(v.corners[9])).object;
    assert.equal(object(a.views[0]), "head");
    assert.equal(object(a.views[1]), "");
  }
});

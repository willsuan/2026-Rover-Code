"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const P = require("../project.js");
globalThis.RoverProject = P;
require("../demo.js");

const text = "\uFEFFwavelength_nm,absorbance_od\r\n405,-2.3e-1\r\n807,0.0100\r\n";
const second = "wavelength_nm,intensity_counts\n500,0\n540,33\n";
const receipt = {
  schema: "rover-site-receipt-v1",
  run: "r1",
  site: "alpha",
  revision: 1,
  epoch: 2,
  subject: "stone",
  fingerprint: "ab".repeat(32),
  flags: [],
};
async function create() {
  const p = P.newProject("r1");
  const scan = await P.reading(
    "original.csv",
    text,
    P.metadata({
      id: "first",
      capturedAt: "2024-02-29T11:59:58Z",
      instrument: "dev2",
      dark: "dark1",
      reference: "ref1",
      settings: "configuration A",
      positionSource: "measured",
      positionMm: 0,
    }),
  );
  const s = P.sample({
    id: "sample-01",
    site: "alpha",
    slot: "03",
    container: "C-1",
    depthCm: 0,
    depthEvidence: "surface record",
    reason: "Initial site",
    handoff: "H",
    receipt: structuredClone(receipt),
    scans: [scan],
  });
  p.samples.push(s);
  return p;
}

test("Checksummed packets recover UTF-8 BOM, signed readings and line endings byte for byte", async () => {
  const p = await create(),
    bytes = Buffer.from(text);
  assert.equal(P.decode(bytes), text);
  const scan = p.samples[0].scans[0];
  assert.equal(scan.bytes, bytes.length);
  assert.equal(scan.sha256, createHash("sha256").update(bytes).digest("hex"));
  assert.equal(scan.kind, "absorbance");
  assert.equal(scan.unit, "OD");
  assert.equal(scan.rows, 2);
  const result = await P.deserialize(await P.serialize(p));
  assert.deepEqual(result, p);
  assert.deepEqual(Buffer.from(result.samples[0].scans[0].text), bytes);
  assert.equal(await P.serialize(result), await P.serialize(p));
  assert.throws(() => P.decode(Uint8Array.of(0xff)));
});
test("Sample IDs are independent of slots, files, depth, and the return record", async () => {
  const p = await create();
  p.samples.push(P.sample({ id: "sample-02", site: "beta", slot: "03", container: "C-2" }));
  p.cache = { id: "ret1", sampleId: "sample-02", massG: 0, state: "recorded", note: "unconfirmed" };
  const result = await P.deserialize(await P.serialize(p));
  assert.equal(result.cache.sampleId, "sample-02");
  assert.equal(result.samples[1].depthCm, null);
  assert.equal(result.samples[0].depthCm, 0);
  assert.deepEqual(P.issues(result.samples[0]), ["Missing intensity"]);
  assert.ok(P.issues(result.samples[1]).includes("Depth evidence incomplete"));
  p.samples[1].id = p.samples[0].id;
  await assert.rejects(P.validateProject(p), /Duplicate sample/);
});
test("Unknown, commanded and measured are independent of the numeric value", async () => {
  const p = await create(),
    s = p.samples[0];
  const meta = P.metadata({
    ...s.scans[0].info,
    id: "second",
    positionSource: "commanded",
    positionMm: 11,
  });
  s.scans.push(await P.reading("counts.csv", second, meta));
  assert.deepEqual(P.issues(s), ["Position unconfirmed"]);
  meta.positionSource = "measured";
  assert.deepEqual(P.issues(s), []);
  meta.positionMm = null;
  await assert.rejects(P.serialize(p), /position in mm/);
  meta.positionSource = "unknown";
  await P.validateProject(p);
  meta.positionMm = 0;
  await assert.rejects(P.validateProject(p), /position in mm/);
  meta.positionSource = "guessed";
  await assert.rejects(P.validateProject(p), /position source/);
});
test("Repeated capture IDs and reused source bytes are refused", async () => {
  const p = await create(),
    s = p.samples[0];
  s.scans.push(await P.reading("other.csv", second, P.metadata({ id: "first" })));
  await assert.rejects(P.serialize(p), /Duplicate reading/);
  s.scans.pop();
  p.samples.push(
    P.sample({
      id: "beta",
      site: "site2",
      scans: [await P.reading("renamed.txt", text, P.metadata({ id: "different" }))],
    }),
  );
  await assert.rejects(P.serialize(p), /already linked/);
});
test("Receipt belongs to this run and site, with all archive flags preserved", async () => {
  const p = await create(),
    s = p.samples[0];
  s.receipt.flags = ["unverified_depth", "no-image"];
  assert.deepEqual(P.issues(s).slice(-2), ["Site · unverified_depth", "Site · no-image"]);
  assert.deepEqual((await P.deserialize(await P.serialize(p))).samples[0].receipt, s.receipt);
  for (const bad of [
    { run: "x" },
    { site: "beta" },
    { schema: "unknown" },
    { revision: 0 },
    { epoch: Number.MAX_SAFE_INTEGER + 1 },
    { subject: "UPPER" },
    { fingerprint: "a" },
    { flags: ["bad data"] },
    { fake: true },
  ]) {
    s.receipt = { ...receipt, ...bad };
    await assert.rejects(P.validateProject(p));
  }
});
test("Every trace and the entire review must pass independent integrity checks", async () => {
  const p = await create(),
    json = await P.serialize(p);
  const change = (fn) => {
    const packet = JSON.parse(json);
    fn(packet, packet.project.samples[0].scans[0]);
    return P.deserialize(JSON.stringify(packet));
  };
  await assert.rejects(
    change((p, t) => (t.text = t.text.replace("405", "403"))),
    /bytes/,
  );
  await assert.rejects(
    change((p, t) => t.rows++),
    /metadata/,
  );
  await assert.rejects(
    change((p, t) => (t.unit = "counts")),
    /metadata/,
  );
  await assert.rejects(
    change((p, t) => (t.info.positionMm = 35)),
    /checksum/,
  );
  await assert.rejects(
    change((p) => (p.project.samples[0].notes = "Edited after saving")),
    /checksum/,
  );
  await assert.rejects(
    change((p) => (p.format = "v0")),
    /saved review/,
  );
  await assert.rejects(
    change((p) => (p.flag = false)),
    /fields/,
  );
  await assert.rejects(
    change((p) => (p.project.samples[0].extra = true)),
    /fields/,
  );
  const packet = JSON.parse(json);
  packet.project = Object.fromEntries(Object.entries(packet.project).reverse());
  assert.deepEqual(await P.deserialize(JSON.stringify(packet)), p);
});
test("Invalid timestamps, filenames, site names and partial inputs fail cleanly", async () => {
  for (const value of [
    "",
    "-1",
    ".",
    "foo.",
    "../abc",
    "string/abc",
    "foo bar",
    "alpha\n",
    "x".repeat(64),
    null,
    42,
  ]) {
    assert.throws(() => P.newProject(value));
  }
  for (const capturedAt of [
    "2024-02-30T04:00:00Z",
    "2025-02-29T11:03:04Z",
    "1998-01-01T24:00:00Z",
    "2025-12-31 13:12:00",
    "01/12/2030",
    "2020-01-01T12:00:00-04:00",
  ]) {
    assert.throws(() => P.validateMetadata(P.metadata({ id: "read", capturedAt })), /UTC/);
  }
  for (const name of ["", "../trace", "with\nbreak", "a\\b.csv", "a\u202e.csv"]) {
    await assert.rejects(P.reading(name, text, P.metadata({ id: "a" })), /filename/);
  }
  await assert.rejects(
    P.reading("a.csv", "wavelength,signal\n300,1", P.metadata({ id: "a" })),
    /headers/,
  );
  await assert.rejects(P.deserialize("null"), /fields/);
  await assert.rejects(P.deserialize(JSON.stringify({})), /fields/);
});
test("Capacity, finite values and return links are checked", async () => {
  const p = await create(),
    s = p.samples[0];
  for (const bad of [
    { depthCm: -1 },
    { depthCm: Infinity },
    { depthCm: "2" },
    { site: "a<svg>" },
    { scans: Array(101) },
    { notes: "x".repeat(3001) },
    { handoff: "x\u2068" },
  ]) {
    await assert.rejects(P.validateProject({ ...p, samples: [{ ...s, ...bad }] }));
  }
  await assert.rejects(P.serialize({ ...p, samples: Array(49) }), /48/);
  const c = { id: "ret1", sampleId: s.id, massG: null, state: "unknown", note: "" };
  for (const bad of [{ sampleId: "absent" }, { id: "" }, { massG: -1 }, { state: "guessed" }]) {
    await assert.rejects(P.serialize({ ...p, cache: { ...c, ...bad } }));
  }
});
test("The rehearsal never manufactures a missing file", async () => {
  const d = await globalThis.RoverDemo();
  const r = await P.deserialize(await P.serialize(d));
  assert.equal(r.origin, "simulation");
  assert.deepEqual(
    r.samples.map((s) => s.slot),
    ["03", "03"],
  );
  assert.deepEqual(
    r.samples.map((s) => s.scans.length),
    [6, 1],
  );
  assert.ok(P.issues(r.samples[1]).includes("Missing intensity"));
  assert.ok(P.issues(r.samples[1]).includes("Position unconfirmed"));
  assert.equal(r.cache.massG, null);
});

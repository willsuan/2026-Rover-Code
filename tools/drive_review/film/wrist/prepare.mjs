// Extract only pinned, selected simulation cases for the local player.
import { readFile, writeFile } from "node:fs/promises";
import { gzipSync } from "node:zlib";
import path from "node:path";
import { sha, requireThat as need } from "../pack.mjs";
import { check } from "./check.mjs";

const [root, out, verify, ...other] = process.argv.slice(2);
need(
  root &&
    out?.endsWith(".json.gz") &&
    (!verify || verify === "--verify") &&
    !other.length,
  "Expected wrist study, new .json.gz file and optional --verify",
);
const index =
  "10f96255244c8f44b1a1c4065f7e2a4aa484dba024d93c4075652c81f91a885a";
const report =
  "69ae7ec1c5ce22e45e9dc8cff517bafd328cd26191d4cfede711999a9cd831e0";
const parts = ["bridge", "handle", "head", "left_pad", "right_pad", "stem"];
const methods = ["fixed", "guarded", "coarse", "fine", "limited"];
const read = async (file, digest) => {
  const bytes = await readFile(path.join(root, file));
  need(sha(bytes) === digest, "Different input " + file);
  return bytes;
};
async function record(file, digest) {
  const entry = JSON.parse(await read(file, digest));
  need(
    entry.approval === false &&
      entry.scope === "synthetic" &&
      entry.pilot === false,
    "Require final simulation",
  );
  return entry;
}
const book = await record("demo/index.json", index);
const scores = await record("report.json", report);
const totals = {};
for (const part of ["matched", "appearance", "negative"]) {
  const s = scores.groups[part];
  const rows = {};
  for (const key of [...methods, "guarded_veto"]) {
    const r = s.methods[key];
    rows[key] = {
      at5: r.within_5,
      at1: r.within_1,
      verified: r.verified,
      held: r.holds,
      veto: r.veto,
      changed: r.changed,
    };
  }
  totals[part] = { n: s.starts, rows };
}
function vector(values) {
  return values.map((x) => {
    need(Number.isFinite(x), "Nonfinite observation");
    return Math.round(x * 1e8) / 1e8;
  });
}
function point(raw, sizes) {
  const boxes = parts.flatMap((k, i) => {
    const box = raw.boxes[k];
    need(
      JSON.stringify(sizes[i]) === JSON.stringify(box.size_m),
      "Size changed",
    );
    return [...box.center_m, ...box.rotation.flat()];
  });
  return [
    raw.ms,
    raw.phase,
    ...vector([
      raw.load_n,
      raw.bottom_m,
      ...raw.jaw_m,
      ...raw.tip_m,
      ...raw.load_m,
      ...raw.joints_m.flat(),
      ...boxes,
    ]),
  ];
}
const cases = [];
for (const entry of book.episodes) {
  const a = await record("demo/" + entry.file, entry.sha256);
  need(
    a.id === entry.id &&
      a.orientation_free === true &&
      a.part === "matched" &&
      a.radius_m === 0.005,
    "Wrong task",
  );
  const previews = [];
  for (const view of a.views) {
    const image = await read("demo/" + view.fused, view.sha256.fused);
    need(
      image[0] === 137 && image.subarray(1, 4).toString() === "PNG",
      "Wrong camera",
    );
    previews.push(image.toString("base64"));
  }
  const b = {
    index: a.index,
    source: entry.sha256,
    kind: a.kind,
    previews,
    initial: a.evidence.grip.initial,
  };
  if (!a.evidence.grip.proposed) {
    need(
      !a.branches.length && methods.every((k) => a.indices[k] === null),
      "Earlier hold was changed",
    );
    cases.push({ ...b, held: true });
    continue;
  }
  const f = a.evidence.families.camera;
  const first = a.branches[a.indices.fixed];
  const key = first.result.prefix;
  const sizes = parts.map((k) => first.trace[0].boxes[k].size_m);
  const shared = first.trace.findIndex((p) => p.phase === "depart") + 1;
  need(shared > 0, "No departure");
  const head = first.trace.slice(0, shared);
  const trace = {};
  const proposals = {};
  const zones = {};
  for (const kind of methods) {
    const id = a.indices[kind],
      raw = a.branches[id],
      r = raw.result,
      i = f.indices[kind],
      v = i === "fixed" ? f.fixed : f.options[i];
    need(
      r.prefix === key &&
        r.turn === v.turn &&
        r.verified === true &&
        r.mechanical === true &&
        !r.lost &&
        !r.unintended_contact &&
        !raw.impact,
      "Unsupported outcome",
    );
    need(
      JSON.stringify(head) === JSON.stringify(raw.trace.slice(0, shared)),
      "Grip prefix changed",
    );
    const z = a.domains[raw.domain];
    zones[raw.domain] = {
      turn: z.turn,
      axes: z.axes,
      disks: z.disks_mm,
      boxes: z.forbidden_xyxy_mm,
      supported: z.supported,
    };
    trace[id] = {
      zone: raw.domain,
      transfer: r.transfer,
      error: r.error_mm,
      duration: r.elapsed_ms,
      tail: raw.trace.slice(shared).map((p) => point(p, sizes)),
    };
    proposals[kind] = {
      id,
      turn: v.turn,
      goal: v.request_mm,
      pick: v.chosen_mm,
      forecast: v.error_mm,
      spread: v.radius_mm,
      guard: v.guarded,
      checks: v.checks ?? 0,
      inset: v.inset_mm,
    };
  }
  const sweep = [
    { turn: f.fixed.turn, status: "fixed", error: f.fixed.error_mm },
  ];
  for (const h of f.history) {
    const sample = h.tested[0];
    const best =
      sample.index === null ? null : f.options[sample.index].error_mm;
    sweep.push({ turn: h.turn, status: sample.status, error: best });
  }
  cases.push({
    ...b,
    held: false,
    sizes,
    head: head.map((p) => point(p, sizes)),
    prefix: key,
    marker: a.marker_m,
    table: a.table_z_m,
    obstacles: a.obstacles,
    zones,
    proposals,
    trace,
    veto: a.indices.guarded_veto === null,
    sweep: sweep.sort((a, b) => a.turn - b.turn),
  });
}
const tape = {
  format: "wrist-replay-1",
  scope: "selected-simulation",
  radius: 5,
  parts,
  index,
  report,
  totals,
  cases,
};
check(tape);
const raw = Buffer.from(JSON.stringify(tape));
const zip = gzipSync(raw, { level: 9 });
if (verify) need(zip.equals(await readFile(out)), "Camera archive changed");
else await writeFile(out, zip, { flag: "wx" });
console.log(raw.length, zip.length, sha(raw));

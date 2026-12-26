// Only the fields used in the reconstruction enter the distributable bundle.
// Inputs are locally generated synthetic experiments, never browser-provided URLs.
import { createHash } from "node:crypto";
import { readFile, realpath } from "node:fs/promises";
import path from "node:path";

export const sha = (data) => createHash("sha256").update(data).digest("hex");
export function requireThat(test, reason) {
  if (!test) throw Error(reason);
}
const vec = (x, n) =>
  Array.isArray(x) && x.length === n && x.every(Number.isFinite);
export function provenance(cfg) {
  requireThat(
    cfg.kind === "development" &&
      /^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) 20\d\d$/.test(
        cfg.month,
      ),
    "Missing development provenance",
  );
}
function one(items, predicate, msg) {
  const hits = items.filter(predicate);
  requireThat(hits.length === 1, msg);
  return hits[0];
}

async function child(directory, file) {
  requireThat(
    typeof file === "string" && !path.isAbsolute(file),
    "Use paths relative to the evidence directory",
  );
  const target = await realpath(path.resolve(directory, file));
  requireThat(
    target.startsWith((await realpath(directory)) + path.sep),
    "Unexpected input location",
  );
  return target;
}

export function png(data, width, height) {
  const raw = Buffer.from(data, "base64");
  requireThat(
    raw.length >= 32 &&
      raw.length < 2000000 &&
      raw.subarray(0, 8).equals(Buffer.from("89504e470d0a1a0a", "hex")) &&
      raw.readUInt32BE(16) === width &&
      raw.readUInt32BE(20) === height &&
      raw.toString("base64") === data,
    "Unexpected sensor image",
  );
  return "data:image/png;base64," + data;
}

export function alternatives(pool, after) {
  if (pool === undefined) return;
  const { curves, total, searched } = pool;
  requireThat(
    total === after.candidates &&
      typeof searched === "boolean" &&
      Array.isArray(curves) &&
      curves.length <= Math.min(total, 48) &&
      searched === curves.length > 0 &&
      new Set(curves.map((c) => c.id)).size === curves.length &&
      curves.every(
        (c) =>
          Number.isInteger(c.id) &&
          c.id >= 0 &&
          c.id < total &&
          typeof c.chosen === "boolean" &&
          vec(c.knots, 3) &&
          Number.isFinite(c.coarseCost) &&
          Number.isFinite(c.coarseGap) &&
          c.poses.length === 49 &&
          c.poses.every((q) => vec(q, 3)),
      ) &&
      curves.filter((c) => c.chosen).length ===
        Number(searched && !after.declined),
    "Invalid search sample",
  );
  return { total, searched, curves };
}

export function drive(panel, [part, index], strike) {
  requireThat(
    panel.format === "swept-clearance-view-1" &&
      panel.sampleMs === 20 &&
      panel.stepMs === 2 &&
      panel.thresholdN === 1,
    "Unknown clearance replay",
  );
  const c = one(
    panel.courses,
    (x) => (x.block ?? x.part) === part && x.index === index,
    "Unidentified road",
  );
  const data = c.fixture;
  requireThat(
    new Set(data.names).size === data.names.length &&
      data.names[0] === "base_link" &&
      data.parts.length &&
      data.parts.every(
        (p) =>
          vec(p.p, 3) &&
          vec(p.q, 4) &&
          vec(p.size, 3) &&
          Number.isInteger(p.body) &&
          p.body >= -1 &&
          p.body < data.names.length,
      ),
    "Invalid geometry frame",
  );
  function run(id) {
    const ab = one(c.runs, (r) => r.id === id, "Unpaired vehicle run");
    const { poses, route, duration, loads, motion, contact, impacts, key } = ab;
    requireThat(
      duration === 8200 &&
        poses.length === 411 &&
        poses.length === motion.length &&
        loads.length === poses.length &&
        poses.every((p) => vec(p, 7 * data.names.length)) &&
        loads.every((p) => vec(p, 6)) &&
        motion.every((p) => vec(p, 6)) &&
        route.length === 83 &&
        route.every((p) => vec(p, 2)),
      "Incomplete vehicle samples",
    );
    for (const pose of poses) {
      for (let i = 3; i < pose.length; i += 7)
        requireThat(
          Math.abs(Math.hypot(...pose.slice(i, i + 4)) - 1) < 1e-4,
          "Damaged vehicle attitude",
        );
    }
    const fact = ab.verdict.summary;
    requireThat(
      Number.isInteger(fact.candidates) &&
        Number.isInteger(fact.eligible) &&
        fact.eligible >= 0 &&
        fact.eligible <= fact.candidates &&
        Number.isFinite(fact.end_m) &&
        fact.end_m >= 0,
      "Invalid route summary",
    );
    requireThat(
      fact.impact.first_ms === contact.first_ms &&
        (contact.first_ms === null
          ? !impacts.length
          : impacts[0].ms === contact.first_ms &&
            vec(impacts[0].point, 3) &&
            Number.isFinite(impacts[0].n) &&
            impacts[0].n > panel.thresholdN &&
            impacts[0].ms % panel.stepMs === 0),
      "Contact record differs",
    );
    let gap;
    if (ab.probe) {
      const { first, tip_m, overlap_m } = ab.probe;
      requireThat(
        impacts.length &&
          first.ms === impacts[0].ms &&
          first.component === impacts[0].part &&
          first.normal_n === impacts[0].n &&
          Number.isFinite(tip_m) &&
          Number.isFinite(overlap_m) &&
          overlap_m <= tip_m + 1e-8,
        "Contact probe differs",
      );
      gap = { tip: tip_m, shaft: overlap_m };
    }
    return {
      gap,
      poses,
      route,
      duration,
      loads,
      motion,
      contact,
      impacts,
      key,
      finished: fact.no_contact_success,
      declined: fact.declined,
      miss: fact.end_m,
      minGap: fact.clearance_m,
      candidates: fact.candidates,
      eligible: fact.eligible,
      rerouted: fact.rerouted,
    };
  }
  const before = run("selected"),
    after = run("candidate");
  requireThat(
    JSON.stringify(before.poses[0]) === JSON.stringify(after.poses[0]) &&
      !before.finished &&
      after.contact.first_ms === null &&
      (strike
        ? before.contact.first_ms !== null && after.declined && !after.finished
        : after.finished && !after.declined && after.miss <= 0.08),
    "Requested comparison is not supported by outcomes",
  );
  if (strike) {
    const first = before.impacts[0];
    requireThat(
      /^arm_wheel_rear_(right|left)$/.test(first.part) &&
        first.ms >= 2700 &&
        after.eligible === 0 &&
        after.poses.every(
          (p) =>
            Math.hypot(p[0] - after.poses[0][0], p[1] - after.poses[0][1]) <
            0.001,
        ),
      "Expected a rear suspension strike and a parked alternative",
    );
  }
  const { pair, boxes, start, origin, endGaps, forecast } = c.survey;
  const pool = alternatives(c.survey.pool, after);
  requireThat(
    !forecast || (forecast.length === 97 && forecast.every((p) => vec(p, 3))),
    "Invalid path prediction",
  );
  requireThat(
    c.survey.frame === "parked" &&
      vec(start, 3) &&
      vec(origin, 3) &&
      pair.length === 2 &&
      boxes.length === endGaps.length &&
      boxes.every((b) => vec(b, 5) && b[0] < b[2] && b[1] < b[3] && b[4] > 0) &&
      endGaps.every((b) => vec(b, 2)) &&
      c.request.length === 83 &&
      c.request.every((p) => vec(p, 3)),
    "Invalid survey",
  );
  const envelope = forecast
    ? shapeOfForecast(panel.nominal, c.survey, after)
    : undefined;
  return {
    part,
    index,
    seed: c.seed,
    fixture: data,
    request: c.request,
    before,
    after,
    survey: {
      pair: pair.map((x) => png(x, 192, 120)),
      boxes,
      start,
      origin,
      endGaps,
      pool,
      forecast,
      envelope,
    },
  };
}

export function shapeOfForecast(body, survey, after) {
  const { margins, required, sampling, boxes } = survey;
  requireThat(
    Array.isArray(margins) &&
      margins.length === boxes.length &&
      margins.length &&
      margins.every((row) => vec(row, 2)) &&
      Number.isFinite(required) &&
      required > 0 &&
      Number.isFinite(sampling) &&
      sampling >= 0,
    "Missing route constraints",
  );
  const smallest = Math.min(...margins.flat());
  requireThat(
    smallest === after.minGap &&
      smallest >= required &&
      smallest > sampling &&
      body.hubs.length === 6 &&
      body.hubs.every((p) => vec(p, 2)) &&
      body.shafts.length === 8 &&
      body.shafts.every(
        (p) =>
          vec(p, 6) &&
          Math.hypot(p[0] - p[3], p[1] - p[4], p[2] - p[5]) > 0.001,
      ) &&
      [body.radius, body.halfWidth, body.halfLength].every(
        (v) => Number.isFinite(v) && v > 0 && v < 0.5,
      ),
    "Different clearance envelope",
  );
  // This shot explains straddling. The recorded center projection must really
  // enter an inferred block while one complete row of tires stays on either side.
  let entered = false;
  for (const [x, y, yaw] of survey.forecast) {
    const cos = Math.cos(yaw),
      sin = Math.sin(yaw);
    for (const [x0, y0, x1, y1] of boxes) {
      if (x < x0 || x > x1 || y < y0 || y > y1) continue;
      const projected = body.hubs.map(([hx, hy]) => y + sin * hx + cos * hy);
      const width =
        Math.abs(sin) * body.halfLength + Math.abs(cos) * body.halfWidth;
      if (
        projected.filter((q) => q + width < y0).length === 3 &&
        projected.filter((q) => q - width > y1).length === 3
      )
        entered = true;
    }
  }
  requireThat(entered, "No supported straddling example");
  return { rig: body, required, sampling, smallest };
}

function shaped(x) {
  if (
    !vec(x.center_m, 3) ||
    !vec(x.size_m, 3) ||
    !x.size_m.every((v) => v > 0) ||
    x.rotation.length !== 3 ||
    !x.rotation.every((r) => vec(r, 3))
  )
    return false;
  const [a, b, c] = x.rotation;
  const det =
    a[0] * (b[1] * c[2] - b[2] * c[1]) -
    a[1] * (b[0] * c[2] - b[2] * c[0]) +
    a[2] * (b[0] * c[1] - b[1] * c[0]);
  return (
    Math.abs(det - 1) < 1e-5 &&
    x.rotation.every((r) => Math.abs(Math.hypot(...r) - 1) < 1e-5)
  );
}

export function validateGrip(d, pickup) {
  const a = d.decisions.baseline,
    b = d.decisions.fused;
  requireThat(
    d.format === "paired-grip-demo-v1" &&
      d.scope === "synthetic" &&
      d.views.length === 2 &&
      d.frames_per_camera === 9 &&
      !d.approval &&
      d.obstacles.every(shaped) &&
      vec(d.destination_m, 3) &&
      Number.isFinite(d.table_z_m),
    "Unsupported grip record",
  );
  requireThat(
    pickup
      ? !a.verified &&
          !a.proposed &&
          b.verified &&
          b.proposed &&
          !b.contact &&
          !b.lost &&
          b.trace.length > 2 &&
          b.trace.at(-1).phase === "verify" &&
          Number.isFinite(b.error_m) &&
          b.error_m >= 0
      : !b.proposed && !b.verified && !b.trace.length,
    "Unsupported grip outcome",
  );
  for (const [i, r] of b.trace.entries()) {
    requireThat(
      Number.isFinite(r.ms) &&
        r.ms >= 0 &&
        (!i || (r.ms > b.trace[i - 1].ms && r.ms - b.trace[i - 1].ms <= 25)) &&
        vec(r.tip_m, 3) &&
        vec(r.jaw_m, 2) &&
        vec(r.load_m, 3) &&
        Number.isFinite(r.load_n) &&
        r.load_n >= 0 &&
        Number.isFinite(r.bottom_m) &&
        r.joints_m.length === 4 &&
        r.joints_m.every((p) => vec(p, 3)) &&
        ["bridge", "left_pad", "right_pad", "handle", "stem", "head"].every(
          (k) => shaped(r.boxes[k]),
        ),
      "Invalid manipulation trace",
    );
  }
}

async function grip(index, directory, id, pickup, sources) {
  requireThat(
    typeof id === "string" && id.startsWith("pilot-"),
    "Only development grip examples",
  );
  const target = one(index.episodes, (x) => x.id === id, "Unknown grasp");
  const raw = await readFile(await child(directory, target.file));
  requireThat(sha(raw) === target.sha256, "Changed grasp trace");
  sources[pickup ? "pickup" : "hold"] = sha(raw);
  const d = JSON.parse(raw);
  requireThat(d.id === id && d.kind === target.kind, "Different grip example");
  validateGrip(d, pickup);
  if (!pickup)
    requireThat(
      d.counts.tested > 0 &&
        Number.isInteger(d.counts.tested) &&
        d.counts.tested === d.counts.sweep,
      "Expected raw sweep refusals",
    );
  const views = [];
  for (const row of d.views) {
    const { anchors, missing_fraction } = row,
      images = {};
    for (const channel of ["rgb", "depth", "baseline", "fused"]) {
      const sensor = await readFile(await child(directory, row[channel]));
      requireThat(
        sha(sensor) === row.sha256[channel],
        "Changed grasp measurement",
      );
      images[channel] = png(sensor.toString("base64"), 160, 160);
    }
    views.push({ anchors, missing_fraction, ...images });
  }
  const {
    frames_per_camera,
    source_m,
    destination_m,
    table_z_m,
    obstacles,
    decisions,
    stage,
  } = d;
  return {
    id,
    input: d.input,
    frames_per_camera,
    source_m,
    destination_m,
    table_z_m,
    obstacles,
    decisions,
    stage,
    views,
    counts: d.counts,
    stability: pickup ? await stability(directory, d, sources) : undefined,
  };
}

async function stability(directory, entry, sources) {
  const trial = entry.motion_challenge;
  requireThat(
    trial.affected === "last_four_depth_exposures_only" &&
      trial.views === 2 &&
      entry.views.length === 2 &&
      Number.isFinite(trial.fault_yaw_deg) &&
      trial.limit > 0,
    "Unexpected motion test",
  );
  for (const k of ["observed", "fault"]) {
    const peak = Math.max(...entry.views.map((v) => v.motion[k].score));
    requireThat(
      Number.isFinite(peak) &&
        peak === trial.scores[k] &&
        peak > trial.limit === trial.stopped[k],
      "Motion decision is not supported by the input",
    );
  }
  requireThat(
    trial.stopped.fault && !trial.stopped.observed,
    "Expected a hold under the camera fault only",
  );
  const views = [];
  for (const v of entry.views) {
    const images = {};
    for (const channel of [
      "early",
      "late",
      "yaw_fault",
      "observed_change",
      "fault_change",
    ]) {
      const data = await readFile(await child(directory, v[channel]));
      requireThat(sha(data) === v.sha256[channel], "Changed stability map");
      images[channel] = png(data.toString("base64"), 160, 160);
    }
    views.push({ ...images, motion: v.motion });
  }
  sources.stability = sha(
    JSON.stringify([trial, entry.views.map((v) => v.sha256)]),
  );
  return { ...trial, images: views };
}

export function compact(d, raw, rgb, confidence) {
  const names = "x y z gray confidence radius_m first last nx ny nz";
  requireThat(
    d.kind === "procedural" &&
      d.columns.join(" ") === names &&
      d.stride_f32 === 11 &&
      d.count > 0 &&
      raw.length === d.count * 44 &&
      rgb.length === d.count * 3 &&
      d.frames.length <= 256 &&
      Number.isFinite(confidence) &&
      confidence >= 0 &&
      confidence <= 1,
    "Incompatible synthetic map",
  );
  const bytes = Buffer.alloc(d.count * 16);
  let count = 0;
  for (let i = 0; i < d.count; i++) {
    const q = (k) => raw.readFloatLE(44 * i + 4 * k);
    const conf = q(4);
    requireThat(conf >= 0 && conf <= 1, "Invalid map confidence");
    if (conf < confidence) continue;
    const k = 16 * count++;
    requireThat(
      Number.isInteger(q(6)) &&
        Number.isInteger(q(7)) &&
        q(6) >= 0 &&
        q(6) <= q(7) &&
        q(7) < d.frames.length &&
        q(5) > 0.0005 &&
        q(5) < 0.255,
      "Invalid reconstruction chronology",
    );
    for (let j = 0; j < 3; j++) {
      requireThat(
        Math.abs(q(j)) < 65.53 && Math.abs(q(j + 8)) <= 1.0001,
        "Invalid map coordinates",
      );
      bytes.writeInt16LE(Math.round(q(j) * 500), k + 2 * j);
      bytes[k + 6 + j] = rgb[3 * i + j];
      bytes.writeInt8(Math.round(q(j + 8) * 127), k + 13 + j);
    }
    bytes[k + 9] = Math.round(255 * conf);
    bytes[k + 10] = Math.round(1000 * q(5));
    bytes[k + 11] = q(6);
    bytes[k + 12] = q(7);
  }
  requireThat(count > 0, "No supported points");
  return {
    count,
    total: d.count,
    confidence,
    cloud: bytes.subarray(0, count * 16).toString("base64"),
  };
}

async function terrain(directory, cfg, sources) {
  const f = await child(directory, cfg.manifest),
    home = path.dirname(f);
  const raw = await readFile(f),
    d = JSON.parse(raw);
  requireThat(
    d.kind === "procedural" &&
      d.dataset === "Procedural rock valley" &&
      d.width === 512 &&
      d.height === 384 &&
      d.frames.length > 1 &&
      d.fx > 0 &&
      d.fy > 0 &&
      d.baseline_m > 0,
    "Only the original synthetic valley can enter this bundle",
  );
  const bytes = async (name) => readFile(await child(home, name));
  const xyz = await bytes(d.cloud),
    rgb = await bytes(d.cloud_rgb);
  const mesh = compact(d, xyz, rgb, cfg.confidence);
  const hash = createHash("sha256").update(raw).update(xyz).update(rgb);
  const image = async (key) => {
    const bytes_ = await bytes(key);
    hash.update(bytes_);
    return png(bytes_.toString("base64"), d.width, d.height);
  };
  const frames = [];
  let length = 0;
  for (const [i, v] of d.frames.entries()) {
    requireThat(
      i === v.index &&
        vec(v.T_world_left, 16) &&
        vec(v.T_world_left_reference, 16) &&
        Math.abs(v.t_s - i * 0.2) < 1e-5,
      "Inconsistent map clock",
    );
    const a = v.T_world_left;
    if (i)
      length += Math.hypot(
        ...[3, 7, 11].map((j) => a[j] - frames[i - 1].pose[j]),
      );
    frames.push({ pose: a, rgb: await image(v.rgb), time: v.t_s });
  }
  requireThat(
    Number.isInteger(cfg.frame) &&
      cfg.frame > 0 &&
      (d.model_sha256 === null || /^[0-9a-f]{64}$/.test(d.model_sha256)),
    "Invalid prediction provenance",
  );
  const row = d.frames[cfg.frame];
  requireThat(
    row &&
      row.pred &&
      row.right &&
      row.left &&
      row.stats.pred_mae >= 0 &&
      row.stats.pred_mae <= 255,
    "Missing withheld camera evaluation",
  );
  const pair = {
    index: cfg.frame,
    expected: await image(row.right),
    predicted: await image(row.pred),
    current: await image(row.left),
    support: await image(row.support),
    stats: row.stats,
  };
  sources.map = hash.digest("hex");
  return {
    ...mesh,
    frames,
    pair,
    length,
    renderer: d.renderer,
    model: d.model_sha256,
    fx: d.fx,
    fy: d.fy,
    cx: d.cx,
    cy: d.cy,
    baseline: d.baseline_m,
  };
}

export async function pack(config) {
  const directory = path.dirname(await realpath(config));
  const cfg = JSON.parse(await readFile(config));
  provenance(cfg);
  const source = await readFile(await child(directory, cfg.drive.source));
  const panel = JSON.parse(source);
  requireThat(
    panel.scope === "synthetic" &&
      panel.courses.every((c) => ["devA", "devB"].includes(c.block)),
    "Expected development clearance cases",
  );
  const file = await child(directory, cfg.grip.index);
  const list = await readFile(file);
  const index = JSON.parse(list);
  requireThat(
    index.scope === "synthetic" && index.format === "paired-grip-examples-v1",
    "Unknown grip source",
  );
  const sources = { road: sha(source), arm: sha(list) };
  const result = {
    format: "rover-reel-1",
    scope: "synthetic",
    month: cfg.month,
    kind: cfg.kind,
    sources,
    strike: drive(panel, cfg.drive.strike, true),
    arrival: drive(panel, cfg.drive.arrival, false),
    pickup: await grip(
      index,
      path.dirname(file),
      cfg.grip.pickup,
      true,
      sources,
    ),
    hold: await grip(index, path.dirname(file), cfg.grip.hold, false, sources),
  };
  if (result.arrival.survey.pool?.searched)
    sources.search = sha(JSON.stringify(result.arrival.survey.pool));
  if (result.arrival.survey.envelope)
    sources.geometry = sha(JSON.stringify(result.arrival.survey.envelope));
  result.stability = result.pickup.stability;
  delete result.pickup.stability;
  if (cfg.map) result.map = await terrain(directory, cfg.map, sources);
  return result;
}

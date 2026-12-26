import { inflateSync } from "node:zlib";
import { requireThat as need, sha } from "../pack.mjs";

const vec = (v, n) =>
  Array.isArray(v) && v.length === n && v.every(Number.isFinite);
const digest = (s) => /^[a-f0-9]{64}$/.test(s);
const eq = (a, b) => Math.abs(a - b) < 1e-7;
function axes(m) {
  need(m.length === 3 && m.every((r) => vec(r, 3)), "Missing axes");
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      need(
        eq(
          m[i].reduce((s, v, k) => s + v * m[j][k], 0),
          +(i === j),
        ),
        "Invalid axes",
      );
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  need(
    eq(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g), 1),
    "Reflection",
  );
}
function eye(c) {
  need(
    c.focal === 712 && vec(c.origin, 3) && c.origin[2] > 500,
    "Changed lens",
  );
  axes(c.axes);
}
function images(all, refs) {
  const count = 640 * 640;
  need(Object.keys(all).length === 30 && refs.size === 30, "Exposure count");
  const extracted = new Map();
  for (const k of refs) {
    need(digest(k) && Object.hasOwn(all, k), "Missing exposure");
    const b = all[k],
      bytes = Buffer.from(b.bytes, "base64");
    need(
      bytes.toString("base64") === b.bytes && bytes.length < count,
      "Invalid compressed image",
    );
    const data = inflateSync(bytes, { maxOutputLength: count });
    need(data.length === count, "Image dimensions");
    extracted.set(k, data);
  }
  for (const [k, v] of extracted) {
    const parent = all[k].parent;
    if (parent !== null) {
      need(extracted.has(parent) && all[parent].parent === null, "Delta base");
      const prev = extracted.get(parent);
      for (let i = 0; i < v.length; i++) v[i] ^= prev[i];
    }
    need(sha(v) === k, "Changed pixels");
  }
}
function endpoint(task, p) {
  need(
    vec(p.xy, 2) &&
      eq(
        Math.hypot(p.xy[0] - task.marker[0], p.xy[1] - task.marker[1]),
        p.distance,
      ),
    "Bad endpoint",
  );
}
function study(book) {
  for (const k of ["matched", "appearance"]) {
    const n = k === "matched" ? 144 : 96;
    for (const group of [book.placement, book.servo]) {
      need(group[k].starts === n, "Study population");
      for (const a of Object.values(group[k].table))
        need(
          a.length === 2 &&
            a.every(
              (z) =>
                [z.accepted, z.true, z.false].every(
                  (v) => Number.isInteger(v) && v >= 0 && v <= n,
                ) && z.true + z.false <= z.accepted,
            ),
          "Invalid tallies",
        );
    }
    const s = book.travel[k][1];
    need(
      s.n === 44 &&
        s.radius === 50 &&
        s.lower[0] === 43 &&
        s.upper[0] === 43 &&
        s.lower[2] === (k === "matched" ? 19 : 22),
      "Visibility cohort",
    );
    const d = book.decode[k];
    need(
      d.n === 23 &&
        d.readable.translated.length === (k === "matched" ? 0 : 3) &&
        d.readable.least_ink_hidden.length === (k === "matched" ? 0 : 2),
      "Decode cohort",
    );
  }
}
export function check(book) {
  need(
    book.version === 1 && book.scope === "synthetic" && book.approval === false,
    "Synthetic evidence only",
  );
  need(
    book.reports.length === 5 &&
      book.indices.length === 3 &&
      [...book.reports, ...book.indices].every(digest),
    "Missing source hash",
  );
  need(
    book.episodes.map((e) => e.index).join() === "122,118,70,127,83,143",
    "Missing counterexample",
  );
  need(
    book.cells.length === 10 && book.cells.every((c) => /^[01]{36}$/.test(c)),
    "Expected ten printed codes",
  );
  study(book);
  const exposures = new Set();
  for (const a of book.episodes) {
    const servo = a.index === 143;
    need(
      a.part === (a.index === 83 ? "appearance" : "matched") &&
        digest(a.digest) &&
        a.at > 0 &&
        vec(a.marker, 2) &&
        vec(a.goal, 3),
      "Bad snapshot",
    );
    endpoint(a, a.truth);
    need(a.truth.hit === a.truth.distance <= 5, "Hit label");
    need(
      a.solids.map((s) => s.name).join() ===
        "bridge,handle,head,left_pad,right_pad,stem,block0",
      "Body inventory",
    );
    for (const s of a.solids) {
      need(
        vec(s.center, 3) && vec(s.size, 3) && s.size.every((v) => v > 0),
        "Invalid solid",
      );
      axes(s.axes);
    }
    need(
      a.links.length === 4 &&
        a.at - a.link_time === 700 &&
        a.links.every((p) => vec(p, 3)) &&
        Math.hypot(...a.links[3].map((v, i) => v - a.solids[0].center[i])) <
          0.001,
      "Wrist does not meet recorded bridge",
    );
    const handle = a.solids[1].center;
    for (let i = 0; i < 2; i++)
      need(
        eq(handle[i] - a.goal[i], a.truth.xy[i] - a.marker[i]),
        "Mismatched handle",
      );
    need(
      a.views.map((v) => v.name).join() ===
        (servo ? "nominal,moved,coupled,common" : "native,relocated"),
      "Observation labels",
    );
    for (const view of a.views) {
      need(
        view.cameras.length === 2 &&
          view.images.length === 2 &&
          digest(view.depth),
        "Camera pair",
      );
      view.cameras.forEach(eye);
      view.images.forEach((k) => exposures.add(k));
      if (view.name !== "moved")
        need(view.depth === a.views[0].depth, "Changed depth control");
      need(
        view.corners.length === 10 &&
          view.corners.every(
            (row) =>
              row.length === 4 &&
              row.every(
                (p, i) =>
                  vec(p, 3) &&
                  eq(
                    Math.hypot(...p.map((v, j) => v - row[(i + 1) % 4][j])),
                    36,
                  ),
              ),
          ),
        "Changed print",
      );
      for (const p of view.poses) endpoint(a, p);
      const roles = servo
        ? ["independent", "history"]
        : ["raw", "witness", "independent"];
      for (const key of roles) {
        const m = view.methods[key],
          p = view.poses[m.frame];
        need(
          ["confirmed", "outside", "withheld"].includes(m.state),
          "Unknown verdict",
        );
        if (m.state !== "withheld") {
          need(
            p &&
              m.reason === "accepted" &&
              Number.isFinite(m.radius_mm) &&
              m.radius_mm >= 0,
            "Missing accepted estimate",
          );
          need(
            m.state === "confirmed"
              ? p.distance + m.radius_mm <= 5
              : p.distance - m.radius_mm > 5,
            "Estimate cannot support verdict",
          );
        } else need(m.reason !== "accepted", "Invalid withdrawal");
      }
      if (servo) {
        const t = view.tracking;
        need(
          !view.detected &&
            t.time.join() === "-80,-60,-40,-20,0" &&
            vec(t.measured, 5) &&
            vec(t.discrepancy, 5) &&
            Number.isFinite(t.requested),
          "Invalid telemetry",
        );
        need(t.discrepancy.filter((x) => x <= 1.5).length === t.votes, "Votes");
        need(
          (view.methods.history.state === "withheld") ===
            (t.votes < 3 || t.discrepancy[4] > 3.5),
          "History check",
        );
      } else {
        need(
          !view.tracking &&
            view.detected.length === 2 &&
            view.detected.every((ms) =>
              ms.every(
                (m) =>
                  m.code >= 40 &&
                  m.code <= 49 &&
                  m.pixels.length === 4 &&
                  m.pixels.every((p) => vec(p, 2)),
              ),
            ),
          "Invalid image marks",
        );
      }
    }
    if (servo) {
      const [, , coupled, common] = a.views;
      need(
        coupled.images.join() === common.images.join() &&
          coupled.tracking.measured.join() ===
            common.tracking.measured.join() &&
          eq(common.tracking.requested - coupled.tracking.requested, 0.015),
        "Common log experiment",
      );
    }
    if (a.extra) {
      const q = a.extra;
      need(
        [83, 127].includes(a.index) &&
          q.views.length === 2 &&
          eq(Math.hypot(...q.shift), 50),
        "Unexpected extra view",
      );
      q.views.forEach((e, i) => {
        eye(e.camera);
        exposures.add(e.image);
        for (let j = 0; j < 3; j++)
          need(
            eq(
              e.camera.origin[j] - a.views[0].cameras[q.eye].origin[j],
              i && j < 2 ? q.shift[j] : 0,
            ),
            "Translation mismatch",
          );
        need(
          e.read === (e.error !== null && e.error >= 0 && e.error <= 1.5),
          "Extra exposure label",
        );
      });
    }
    for (const b of a.bounds) {
      need(
        b.cells === book.cells[b.tag - 40].split("1").length - 1 &&
          b.bounds.map((row) => row[0]).join() === "0,25,50,100,200",
        "Occlusion count",
      );
      need(
        b.disk.map((row) => row.radius).join() === "0,50,200",
        "Travel limits",
      );
      for (const p of b.disk)
        need(
          p.lower >= 0 &&
            p.lower <= p.value + 1e-9 &&
            p.value <= p.upper &&
            p.upper <= 1 &&
            eq(p.prior, b.bounds.find((r) => r[0] === p.radius)[1] / b.cells) &&
            Math.hypot(...p.shift) <= p.radius + 1e-7,
          "Invalid visibility bound",
        );
    }
  }
  images(book.album, exposures);
}

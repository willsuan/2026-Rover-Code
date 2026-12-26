import { requireThat as need } from "../pack.mjs";
const vector = (v, n) =>
  Array.isArray(v) && v.length === n && v.every(Number.isFinite);
const digest = (s) => /^[a-f0-9]{64}$/.test(s);
const methods = ["fixed", "guarded", "coarse", "fine", "limited"];
export function check(t) {
  need(
    t.format === "wrist-replay-1" &&
      t.scope === "selected-simulation" &&
      t.radius === 5 &&
      digest(t.index) &&
      digest(t.report),
    "Unrecognized wrist study",
  );
  need(
    t.parts.join(",") === "bridge,handle,head,left_pad,right_pad,stem",
    "Part order",
  );
  need(
    t.cases.map((r) => r.index).join(",") === "57,133,47,55,61,1",
    "Selected episodes",
  );
  for (const [part, n, hits, held] of [
    ["matched", 192, [107, 119, 122, 122, 118], 63],
    ["appearance", 192, [147, 156, 158, 158, 158], 34],
    ["negative", 72, [0, 0, 0, 0, 0], 72],
  ]) {
    const g = t.totals[part];
    need(
      g.n === n &&
        methods.every(
          (k, i) =>
            g.rows[k].at5 === hits[i] &&
            g.rows[k].held === held &&
            g.rows[k].verified === n - held,
        ),
      "Population counts changed",
    );
  }
  for (const a of t.cases) {
    need(
      digest(a.source) &&
        a.previews.length === 2 &&
        a.previews.every((p) => /^iVBORw0[A-Za-z0-9+/=]+$/.test(p)),
      "Missing camera reference",
    );
    if (a.index === 1) {
      need(
        a.held === true && !a.trace && !a.proposals,
        "Invented motion on refusal",
      );
      continue;
    }
    need(
      !a.held &&
        a.table === 0.26 &&
        digest(a.prefix) &&
        a.head.at(-1)[1] === "depart" &&
        vector(a.marker, 3),
      "Missing common grip",
    );
    need(
      a.sweep.length === 41 &&
        a.sweep.every(
          (h, k) =>
            h.turn === (k - 20) / 20 &&
            [
              "fixed",
              "inside",
              "boundary",
              "blocked",
              "outside",
              "out_of_reach",
              "screen",
            ].includes(h.status) &&
            (h.error === null || (Number.isFinite(h.error) && h.error >= 0)),
        ),
      "Incomplete search",
    );
    need(
      a.sizes.length === 6 &&
        a.sizes.every((s) => vector(s, 3) && s.every((x) => x > 0)),
      "Size",
    );
    const ids = new Set();
    for (const k of methods) {
      const p = a.proposals[k],
        r = a.trace[p.id],
        z = a.zones[r.zone];
      need(
        digest(r.transfer) &&
          p.turn === z.turn &&
          z.supported &&
          p.turn >= -1 &&
          p.turn <= 1,
        "Motion inputs",
      );
      need(
        vector(p.goal, 2) &&
          vector(p.pick, 2) &&
          p.spread >= 0 &&
          Number.isFinite(p.spread) &&
          Math.abs(
            Math.hypot(p.pick[0] - p.goal[0], p.pick[1] - p.goal[1]) -
              p.forecast,
          ) < 1e-6,
        "Wrong forecast",
      );
      const [x, y] = p.pick;
      need(
        z.disks.length === 2 &&
          z.disks.every(([i, j, d]) => Math.hypot(x - i, y - j) <= d + 1e-8) &&
          z.boxes.every(
            ([i, j, m, n]) => Math.min(x - i, y - j, m - x, n - y) <= 1e-12,
          ),
        "Inadmissible placement",
      );
      if (ids.has(p.id)) continue;
      ids.add(p.id);
      const frames = [...a.head, ...r.tail];
      let last = null;
      for (const row of frames) {
        need(
          row.length === 96 &&
            Number.isInteger(row[0]) &&
            typeof row[1] === "string" &&
            row.slice(2).every(Number.isFinite),
          "Lost pose",
        );
        if (last !== null)
          need(
            row[0] >= last + 10 && row[0] <= last + 28 && row[0] % 2 === 0,
            "Motion clock",
          );
        last = row[0];
        for (let j = 27; j < row.length; j += 12) {
          const [x, y, z, p, q, r, u, v, w] = row.slice(j, j + 9);
          const det =
            x * (q * w - r * v) - y * (p * w - r * u) + z * (p * v - q * u);
          need(Math.abs(det - 1) < 1e-6, "Nonrigid rotation");
        }
      }
      const end = frames.at(-1);
      need(
        end[1] === "verify" && end[0] === r.duration,
        "No final settled pose",
      );
      need(
        Math.abs(
          1000 * Math.hypot(end[9] - a.marker[0], end[10] - a.marker[1]) -
            r.error,
        ) < 0.00001,
        "Landing changed",
      );
    }
    need(ids.size === Object.keys(a.trace).length, "Unexpected counterfactual");
  }
}

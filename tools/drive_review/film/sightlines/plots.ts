import {
  badge,
  W,
  H,
  ice,
  warn,
  paper,
  gold,
  text,
  tag,
  dot,
  line,
  wash,
} from "../frame";
import type { Ctx, Point } from "../frame";
import type { Case, Album, Book, Evidence, Optics, Method } from "./model";
import { label, mm, ratio, verdict, describe } from "./model";
import { project, center, inspect, shift } from "./geometry";
import { clamp } from "../data";
export const dim = "#adc0cd",
  blue = "#8abafb",
  dark = "#0c131a";
export function back(c: Ctx) {
  c.fillStyle = dark;
  c.fillRect(0, 0, W, H);
  wash(c, [0, 0], [1660, 1080], "#273946", "#0c131a");
  for (let x = 0; x < W; x += 54) line(c, [x, 0], [x, H], "#ddeeff08", 1);
  for (let y = 0; y < H; y += 54) line(c, [0, y], [W, y], "#ddeeff08", 1);
}
export function poly(
  c: Ctx,
  p: Point[],
  fill: string | null = null,
  stroke?: string,
  lw = 1,
) {
  if (p.length < 3) return;
  c.beginPath();
  c.moveTo(...p[0]);
  for (const q of p.slice(1)) c.lineTo(...q);
  c.closePath();
  if (fill) {
    c.fillStyle = fill;
    c.fill();
  }
  if (stroke) {
    c.strokeStyle = stroke;
    c.lineWidth = lw;
    c.stroke();
  }
}
function plus(c: Ctx, x: number, y: number, r: number, color: string, lw = 3) {
  line(c, [x - r, y], [x + r, y], color, lw);
  line(c, [x, y - r], [x, y + r], color, lw);
}
export function top(c: Ctx, a: Case, v: Evidence, note?: string) {
  badge(
    c,
    "Sightlines   /   " + label(a),
    note || describe[v.name],
    (a.at / 1000).toFixed(3) + " s",
  );
}
export function shade(
  c: Ctx,
  x: number,
  y: number,
  w: number,
  h: number,
  fill = "#0a1118ed",
) {
  c.fillStyle = fill;
  c.fillRect(x, y, w, h);
  c.strokeStyle = "#c2dce72a";
  c.lineWidth = 1;
  c.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
}
export function decision(m: Method, hit: boolean) {
  return m.state === "withheld"
    ? gold
    : (m.state === "outside") === hit
      ? warn
      : ice;
}
export function bracket(
  c: Ctx,
  x: number,
  y: number,
  size: number,
  color: string,
  width = 4,
) {
  for (const i of [-1, 1])
    for (const j of [-1, 1]) {
      const end: Point = [x + i * size, y + j * size];
      line(c, end, [x + i * size * 0.4, end[1]], color, width);
      line(c, end, [end[0], y + j * size * 0.4], color, width);
    }
}
export function camera(
  c: Ctx,
  photos: Album,
  id: string,
  lens: Optics,
  v: Evidence,
  eye: number,
  code: number,
  x: number,
  y: number,
  size: number,
  zoom = 1,
  overlay = true,
  extra = false,
) {
  const square = v.corners[code - 40];
  const p = project(lens, center(square));
  const scale = 640 / zoom,
    sx = clamp(p[0] - scale / 2, 0, 640 - scale),
    sy = clamp(p[1] - scale / 2, 0, 640 - scale);
  const screen = ([u, v]: Point): Point => [
    x + (size * (u + 0.5 - sx)) / scale,
    y + (size * (v + 0.5 - sy)) / scale,
  ];
  c.save();
  c.beginPath();
  c.rect(x, y, size, size);
  c.clip();
  c.imageSmoothingEnabled = zoom < 2;
  c.drawImage(photos.get(id)!, sx, sy, scale, scale, x, y, size, size);
  const detected = !extra && v.detected?.[eye].find((m) => m.code === code);
  if (overlay) {
    if (!extra)
      for (const m of v.detected?.[eye] || []) {
        if (m.code === code || zoom < 2)
          poly(
            c,
            m.pixels.map(screen),
            m.code === code ? "#0f958544" : null,
            m.code === code ? "#00ffe6" : "#1343489c",
            m.code === code ? 3.5 : 2,
          );
      }
    const [a, b] = screen(p);
    const r = (size / scale) * 34;
    bracket(c, a, b, r + 2, "#11161c", 7);
    bracket(c, a, b, r + 2, gold, 3.2);
    if (zoom <= 1.5) {
      const left = clamp(a - r - 2, x + 3, x + size - 62),
        bottom = b - r > y + 40 ? b - r - 9 : b + r + 43;
      c.fillStyle = "#10171d";
      c.fillRect(left, bottom - 35, 59, 35);
      text(c, String(code), left + 29, bottom - 8, 25, {
        color: gold,
        mono: true,
        align: "center",
      });
    }
  }
  c.restore();
  c.lineWidth = 1;
  c.strokeStyle = "#ede8dc70";
  c.strokeRect(x, y, size, size);
  return detected;
}
export function fittedCamera(
  c: Ctx,
  album: Album,
  v: Evidence,
  eye: number,
  code: number,
  x: number,
  y: number,
  size: number,
  zoom = 1,
  overlay = true,
) {
  return camera(
    c,
    album,
    v.images[eye],
    v.cameras[eye],
    v,
    eye,
    code,
    x,
    y,
    size,
    zoom,
    overlay,
  );
}
export function photographs(
  c: Ctx,
  album: Album,
  a: Case,
  v: Evidence,
  code: number,
  zoom = 1,
  overlay = true,
) {
  back(c);
  for (const i of [0, 1]) {
    const x = 145 + i * 870,
      y = 165,
      size = 760;
    const found = fittedCamera(c, album, v, i, code, x, y, size, zoom, overlay);
    tag(
      c,
      "Lens 0" + (i + 1) + "   /   " + zoom.toFixed(1) + "×",
      x,
      142,
      paper,
      "left",
      25,
    );
    tag(
      c,
      v.detected
        ? found
          ? "Mark " + code + " decoded"
          : "Mark " + code + " missed"
        : "Recorded exposure",
      x + size,
      142,
      v.detected && !found ? warn : ice,
      "right",
      25,
    );
  }
  text(
    c,
    overlay
      ? v.detected
        ? "Gold shows the true projection. Outlines trace decoded corners."
        : "Gold shows the true projection. Detection outlines are unavailable."
      : "Original simulated grayscale. Overlays are hidden.",
    960,
    1002,
    34,
    { align: "center", color: dim, weight: 450 },
  );
  top(c, a, v);
}
export function compareExtra(
  c: Ctx,
  album: Album,
  a: Case,
  overlay = true,
  zoom = 4,
) {
  back(c);
  const e = a.extra!,
    v = a.views[0];
  for (const [i, q] of e.views.entries()) {
    const x = 190 + 830 * i,
      size = 705;
    camera(
      c,
      album,
      q.image,
      q.camera,
      v,
      e.eye,
      e.tag,
      x,
      175,
      size,
      zoom,
      overlay,
      true,
    );
    tag(c, i ? "50 mm travel" : "Fixed repeat", x, 153, paper, "left", 26);
    tag(
      c,
      q.read ? "Read   " + mm(q.error!, 3) : "Unreadable",
      x + size,
      153,
      q.read ? ice : warn,
      "right",
      26,
    );
  }
  text(
    c,
    "Both extra exposures use the same noise draw. The release stays fixed.",
    960,
    963,
    38,
    { align: "center" },
  );
  tag(
    c,
    "Mark " +
      e.tag +
      "   /   Single optical check   /   " +
      zoom.toFixed(1) +
      "×",
    960,
    1022,
    dim,
    "center",
    22,
  );
  top(c, a, v, "Separate views");
}

export function panel(
  c: Ctx,
  album: Album,
  a: Case,
  v: Evidence,
  eye: number,
  code: number,
  zoom: number,
  overlay: boolean,
) {
  const x = 1216,
    w = 622,
    y = 140;
  shade(c, x, y, w, 877);
  const d = fittedCamera(
    c,
    album,
    v,
    eye,
    code,
    x + 30,
    y + 86,
    w - 60,
    zoom,
    overlay,
  );
  tag(c, "Lens 0" + (eye + 1), x + 30, y + 53, dim, "left", 24);
  tag(
    c,
    "Mark " +
      code +
      "  /  " +
      (v.detected ? (d ? "read" : "missed") : "projection"),
    x + w - 30,
    y + 53,
    v.detected && !d ? warn : gold,
    "right",
    24,
  );
  const m = v.methods.history ?? v.methods.independent;
  tag(c, "Release check", x + 30, y + 706, dim, "left", 22);
  text(c, verdict(m, a.truth.hit), x + 30, y + 768, 49, {
    color: decision(m, a.truth.hit),
    max: w - 60,
  });
  const note =
    m.state !== "withheld"
      ? mm(v.poses[m.frame!].distance, 3) + " estimated"
      : m.reason === "missing_witness"
        ? "Missing reference"
        : m.reason === "terminal_discrepancy"
          ? "Yaw log disagrees"
          : "Arm disagrees";
  text(c, note, x + 30, y + 824, 31, { color: paper, weight: 450 });
}
export function focusLine(
  c: Ctx,
  point: Point,
  title: string,
  second: string,
  color: string,
  dx = 1,
  dy = -1,
) {
  const x = clamp(point[0] + dx * 138 - (dx < 0 ? 455 : 0), 77, 685),
    y = clamp(point[1] + dy * 167, 192, 850);
  const to: Point = [dx > 0 ? x : x + 449, y];
  line(c, point, to, "#081017", 6);
  line(c, point, to, color, 2);
  dot(c, ...point, 24, color, 2);
  dot(c, ...point, 5, color);
  shade(c, x, y - 57, 452, 114);
  c.fillStyle = color;
  c.fillRect(x, y - 57, 5, 114);
  text(c, title, x + 25, y - 6, 36, { max: 405 });
  tag(c, second, x + 25, y + 30, color, "left", 20);
}
export function target(
  c: Ctx,
  a: Case,
  v: Evidence,
  cx: number,
  cy: number,
  r: number,
  showTruth = true,
  detail = true,
) {
  const scale = r / 11;
  const pt = (p: Point): Point => [
    cx + scale * (p[0] - a.marker[0]),
    cy - scale * (p[1] - a.marker[1]),
  ];
  shade(c, cx - r, cy - r, 2 * r, 2 * r, "#0a1118cb");
  c.save();
  c.beginPath();
  c.rect(cx - r, cy - r, 2 * r, 2 * r);
  c.clip();
  for (let k = -10; k <= 10; k++) {
    const s = k === 0 ? "#bce3f24a" : k % 5 === 0 ? "#bce3f229" : "#bce3f217";
    line(c, [cx + k * scale, cy - r], [cx + k * scale, cy + r], s, 1.4);
    line(c, [cx - r, cy + k * scale], [cx + r, cy + k * scale], s, 1.4);
  }
  dot(c, cx, cy, scale * 5, "#5be6d30c");
  dot(c, cx, cy, scale * 5, ice, 3);
  plus(c, cx, cy, 12, ice, 2);
  const pose = v.poses.at(-1)!,
    estimate = pt(pose.xy),
    truth = pt(a.truth.xy);
  if (v.poses.length === 2) {
    const start = pt(v.poses[0].xy);
    c.setLineDash([9, 9]);
    line(c, start, estimate, blue, 3);
    c.setLineDash([]);
    dot(c, ...start, 10, blue);
  }
  dot(c, ...estimate, Math.max(9, pose.radius * scale), gold + "22");
  dot(c, ...estimate, Math.max(9, pose.radius * scale), gold, 2.5);
  dot(c, ...estimate, 6, gold);
  if (showTruth) {
    line(c, truth, estimate, paper + "8a", 2);
    const k = 14;
    poly(
      c,
      [
        [truth[0], truth[1] - k],
        [truth[0] + k, truth[1]],
        [truth[0], truth[1] + k],
        [truth[0] - k, truth[1]],
      ],
      a.truth.hit ? ice : warn,
      "#061219",
      2.2,
    );
  }
  if (detail) {
    tag(c, "5 mm", cx + scale * 4.5, cy - scale * 3.8, ice, "left", 21);
    tag(c, "1 mm grid", cx - r + 26, cy - r + 50, dim, "left", 20);
  }
  c.restore();
}
export function scatter(c: Ctx, a: Case, v: Evidence) {
  back(c);
  target(c, a, v, 517, 565, 411);
  const x = 1018,
    rows =
      v.poses.length > 1
        ? ["Uncorrected", "After registration"]
        : ["Registered estimate"];
  tag(c, "Distance to target", x, 195, paper, "left", 25);
  const results = [
    ...v.poses.map((p, i) => [
      rows[i],
      mm(p.distance, 3),
      rows.length === 2 && !i ? blue : gold,
    ]),
    ["Settled center", mm(a.truth.distance, 3), a.truth.hit ? ice : warn],
  ];
  results.forEach(([label, s, color], i) => {
    line(c, [x, 229 + i * 98], [1808, 229 + i * 98], "#e2f2f32b");
    text(c, label, x, 294 + i * 98, 34, { color: paper, weight: 500 });
    text(c, s, 1808, 294 + i * 98, 40, { color, align: "right", mono: true });
  });
  const roles = v.tracking
    ? [
        ["independent", "Marks + arm"],
        ["history", "With yaw log"],
      ]
    : [
        ["raw", "Depth only"],
        ["witness", "Optical check"],
        ["independent", "With arm"],
      ];
  tag(c, "Review decisions", x, 611, paper, "left", 25);
  for (const [i, [k, name]] of roles.entries()) {
    const m = v.methods[k];
    line(c, [x, 645 + i * 97], [1808, 645 + i * 97], "#e2f2f32b");
    text(c, name, x, 709 + i * 97, 33, { weight: 500 });
    text(c, verdict(m, a.truth.hit), 1808, 709 + i * 97, 39, {
      color: decision(m, a.truth.hit),
      align: "right",
      max: 412,
    });
  }
  text(
    c,
    "Gold ring shows the camera estimate and its radius. The diamond is simulation truth.",
    960,
    1030,
    31,
    { align: "center", color: dim, weight: 450 },
  );
  top(c, a, v, "5 mm limit");
}
export function tracking(
  c: Ctx,
  v: Evidence,
  x: number,
  y: number,
  w: number,
  h: number,
  u = 1,
) {
  const t = v.tracking!,
    height = 8.7;
  shade(c, x, y, w, h);
  const sx = (i: number) => x + 98 + (i * (w - 184)) / 4,
    sy = (d: number) => y + h - 60 - ((h - 119) * d) / height;
  for (const [mark, color] of [
    [1.5, ice],
    [3.5, warn],
  ] as const) {
    c.setLineDash([12, 9]);
    line(c, [x + 70, sy(mark)], [x + w - 45, sy(mark)], color + "92", 2);
    c.setLineDash([]);
    text(c, mark.toFixed(1), x + 56, sy(mark) + 8, 22, {
      align: "right",
      color,
      mono: true,
    });
  }
  tag(c, "Yaw discrepancy   /   mm", x + 25, y + 38, paper, "left", 19);
  const n = clamp(Math.floor(u * 5) + 1, 1, 5);
  for (let i = 0; i < 5; i++) {
    const d = t.discrepancy[i],
      color = d > 3.5 ? warn : d > 1.5 ? gold : ice;
    text(c, t.time[i] + " ms", sx(i), y + h - 19, 21, {
      align: "center",
      color: dim,
      mono: true,
    });
    if (i < n) {
      if (i)
        line(
          c,
          [sx(i - 1), sy(t.discrepancy[i - 1])],
          [sx(i), sy(d)],
          color,
          4,
        );
      dot(c, sx(i), sy(d), 8, color);
    }
  }
}
export function inkPanel(
  c: Ctx,
  book: Book,
  a: Case,
  v: Evidence,
  eye: number,
  code: number,
  offset: Point,
) {
  const x = 1202,
    y = 135,
    w = 635,
    s = 64,
    at = x + (w - 6 * s) / 2;
  shade(c, x, y, w, 881);
  tag(c, "Hidden ink   /   " + code, x + 38, y + 62, paper, "left", 24);
  const z = inspect(
    a.solids,
    v.corners[code - 40],
    shift(v.cameras[eye].origin, offset),
    book.cells[code - 40],
  );
  const base = y + 109;
  c.fillStyle = "#f1f3e9";
  c.fillRect(at - 16, base - 16, s * 6 + 32, s * 6 + 32);
  for (const [rows, color] of [
    [z.ink, warn],
    [z.clear, "#101820"],
  ] as const) {
    for (const row of rows)
      poly(
        c,
        row.map(([u, v]) => [at + u * s, base + v * s]),
        color,
        color,
        0.55,
      );
  }
  tag(c, "Covered", at + 9, y + 558, warn, "left", 23);
  text(c, ratio(z.fraction), at + 6 * s, y + 560, 40, {
    align: "right",
    mono: true,
    color: warn,
  });
  line(c, [x + 38, y + 592], [x + w - 38, y + 592], "#abcddd33");
  tag(c, "Horizontal travel", x + 38, y + 652, dim, "left", 21);
  text(c, mm(Math.hypot(...offset), 1), x + w - 38, y + 652, 33, {
    align: "right",
    color: gold,
    mono: true,
  });
  const row = a.bounds.find(
    (b) => b.eye === eye && b.tag === code && v.name === "native",
  );
  if (row) {
    tag(c, "Best hidden fraction", x + 38, y + 717, paper, "left", 21);
    for (const [i, p] of row.disk.slice(1).entries()) {
      text(c, "Up to " + p.radius + " mm", x + 38, y + 773 + i * 54, 29, {
        color: dim,
        weight: 450,
      });
      text(c, ratio(p.value), x + w - 38, y + 773 + i * 54, 30, {
        color: ice,
        mono: true,
        align: "right",
      });
    }
  } else {
    text(c, "Only the selected pose is evaluated here.", x + 38, y + 754, 28, {
      color: dim,
      max: w - 76,
    });
    text(c, "The arm and lens crop are excluded.", x + 38, y + 806, 28, {
      color: dim,
      max: w - 76,
    });
  }
  return z;
}

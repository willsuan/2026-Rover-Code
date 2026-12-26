import type { Ctx, Point } from "../frame";
import type { Task, Policy, Library, Heading } from "./model";
import { run, names, turn, distance } from "./model";
import {
  line,
  text,
  tag,
  gold,
  ice,
  warn,
  ink,
  paper,
  H,
  W,
  dot,
} from "../frame";
import { clamp } from "../data";
import { pane, planName } from "./bench";
export const calm = "#acc2c6";
const grid = "#36515e";
export function beneath(c: Ctx) {
  const g = c.createRadialGradient(1230, 295, 160, 1150, 600, 1200);
  g.addColorStop(0, "#1e3741");
  g.addColorStop(1, "#071118");
  pane(c, 0, 0, W, H, g);
}
function plus(c: Ctx, p: Point, size: number, hue: string, width = 3) {
  const [x, y] = p;
  line(c, [x - size, y], [x + size, y], hue, width);
  line(c, [x, y - size], [x, y + size], hue, width);
}
function lattice(c: Ctx, cx: number, cy: number, width: number, pitch: number) {
  c.save();
  c.beginPath();
  c.rect(cx - width / 2, cy - width / 2, width, width);
  c.clip();
  for (let i = -12; i <= 12; i++) {
    const hue = i ? grid : "#5c757a";
    const off = i * pitch;
    line(
      c,
      [cx + off, cy - width / 2],
      [cx + off, cy + width / 2],
      hue,
      i ? 1 : 1.7,
    );
    line(
      c,
      [cx - width / 2, cy + off],
      [cx + width / 2, cy + off],
      hue,
      i ? 1 : 1.7,
    );
  }
  c.restore();
}
export function domain(
  c: Ctx,
  a: Task,
  k: Policy,
  cx: number,
  cy: number,
  width: number,
) {
  const { z, p } = run(a, k);
  const unit = width / 64;
  const at = (x: number, y: number): Point => [x * unit + cx, cy - y * unit];
  c.save();
  c.beginPath();
  c.rect(cx - width / 2, cy - width / 2, width, width);
  c.clip();
  pane(c, cx - width / 2, cy - width / 2, width, width, "#0b171f");
  lattice(c, cx, cy, width, unit * 5);
  c.save();
  for (const [x, y, d] of z.disks) {
    c.beginPath();
    c.arc(...at(x, y), d * unit, 0, 2 * Math.PI);
    c.clip();
  }
  pane(c, cx - width / 2, cy - width / 2, width, width, "#2a797d8a");
  c.beginPath();
  for (const [x, y, i, j] of z.boxes)
    c.rect(...at(x, j), (i - x) * unit, (j - y) * unit);
  c.fillStyle = "#944f3b";
  c.fill();
  c.clip();
  for (let i = -width; i <= width; i += 16)
    line(
      c,
      [cx + i - width * 0.5, cy + width * 0.5],
      [cx + i + width * 0.5, cy - width * 0.5],
      "#ee885e90",
      2,
    );
  c.restore();
  for (const [x, y, d] of z.disks)
    dot(c, ...at(x, y), d * unit, "#a3b2b19c", 2);
  const goal = at(...p.goal),
    chosen = at(...p.pick);
  c.save();
  c.setLineDash([8, 7]);
  line(c, goal, chosen, paper, 3);
  c.restore();
  dot(c, ...goal, unit * 5, "#ffc64e18");
  dot(c, ...goal, unit * 5, gold, 3);
  plus(c, goal, 11, ink, 7);
  plus(c, goal, 10, gold);
  dot(c, ...chosen, 11, ink);
  dot(c, ...chosen, 7, paper);
  c.restore();
}
export function sweep(
  c: Ctx,
  a: Task,
  cx: number,
  cy: number,
  r: number,
  progress: number,
  k: Policy,
) {
  const away = run(a, k).p;
  const n = Math.round(40 * progress);
  const at = (t: number, rad: number): Point => [
    cx + Math.sin(t) * rad,
    cy - Math.cos(t) * rad,
  ];
  const hub: Point = [cx, cy];
  for (let i = 0; i < 41; i++) {
    const v = a.sweep[i];
    const lock = v.turn === away.turn && progress >= 1;
    const grade = i > n ? grid : headingColor(v);
    const inside = v.error !== null && v.error <= 5 && i <= n;
    line(
      c,
      at(v.turn, r - (lock ? 105 : inside ? 64 : i % 5 === 0 ? 46 : 32)),
      at(v.turn, r),
      grade,
      lock ? 9 : 6,
    );
    if (i % 5 === 0) {
      const p = at(v.turn, r + 46);
      text(c, turn(v.turn), p[0], p[1] + 8, 23, {
        align: "center",
        mono: true,
        color: lock ? ice : calm,
      });
    }
  }
  const v = progress === 1 ? away.turn : a.sweep[n].turn;
  const tip = at(v, r - 18);
  line(c, hub, tip, progress === 1 ? ice : paper, 3);
  dot(c, ...tip, 8, ice);
  dot(c, ...hub, 15, ink);
  dot(c, ...hub, 8, ice);
}
export function headingColor(v: Heading) {
  return v.error === null ? "#8a6660" : v.error > 5 ? warn : ice;
}
export function plot(
  c: Ctx,
  a: Task,
  k: Policy,
  x: number,
  y: number,
  radius: number,
  extent: number,
) {
  const { r, p, actual, predicted } = run(a, k);
  const unit = radius / extent;
  const at = ([i, j]: Point): Point => [x + i * unit, y - j * unit];
  c.save();
  c.beginPath();
  c.arc(x, y, radius, 0, 2 * Math.PI);
  c.clip();
  pane(c, x - radius, y - radius, radius * 2, radius * 2, "#0c1a22");
  lattice(c, x, y, 2 * radius, unit * (extent <= 15 ? 2 : 5));
  dot(c, x, y, 5 * unit, "#5cfadb1d");
  dot(c, x, y, 5 * unit, ice, 3);
  plus(c, [x, y], 8, paper, 2);
  const pos = at(actual),
    estimate = at(predicted);
  line(c, [x, y], pos, "#e7e9df82", 2);
  dot(c, ...estimate, p.spread * unit, "#ffce452a");
  c.setLineDash([7, 6]);
  dot(c, ...estimate, p.spread * unit, gold, 3);
  c.setLineDash([]);
  plus(c, estimate, 9, gold);
  dot(c, ...pos, 8, ink);
  dot(c, ...pos, 5, r.error <= 5 ? ice : warn);
  c.restore();
  dot(c, x, y, radius, "#7a929c88", 1.5);
}
export function evidence(c: Ctx, a: Task, k: Policy) {
  beneath(c);
  for (const [i, method] of (["fixed", k] as const).entries()) {
    const x = 510 + i * 900;
    const { r, p } = run(a, method);
    tag(c, planName(a, method), x, 152, i ? ice : gold, "center", 24);
    domain(c, a, method, x, 455, 530);
    text(c, distance(p.forecast), x, 795, 54, {
      align: "center",
      color: p.forecast <= 5 ? ice : warn,
    });
    tag(c, "Predicted miss", x, 837, calm, "center", 19);
    text(c, "Settled    " + distance(r.error), x, 903, 37, { align: "center" });
  }
  for (const [j, [word, hue]] of [
    ["Requested +", gold],
    ["Allowed", ice],
    ["Excluded by obstacle", warn],
    ["Selected •", paper],
  ].entries()) {
    tag(c, word, 335 + j * 412, 1000, hue, "center", 20);
  }
}
export function totals(c: Ctx, book: Library, progress: number) {
  beneath(c);
  text(c, "Every request counts.", 85, 220, 83, { weight: 600 });
  text(
    c,
    "Verified transfers inside the 5 mm circle. Holds and misses score zero.",
    88,
    283,
    34,
    { weight: 400, color: calm },
  );
  const rows: Policy[] = ["fixed", "guarded", "coarse", "fine"];
  for (const [j, key] of (["matched", "appearance"] as const).entries()) {
    const d = book.totals[key];
    const x = 88 + 899 * j;
    tag(
      c,
      j ? "Changed appearance" : "Matched conditions",
      x,
      385,
      j ? gold : ice,
    );
    for (const [i, k] of rows.entries()) {
      const v = d.rows[k].at5;
      const y = 474 + 93 * i;
      const pc = clamp(progress * 1.8 - i * 0.16);
      const hue = i === 0 ? "#b4c2ca" : i === 1 ? ice : gold;
      text(c, names[k], x, y, 35, { weight: 500 });
      pane(c, x + 184, y - 24, 409, 24, "#465c656b");
      pane(c, x + 184, y - 24, ((409 * v) / d.n) * pc, 24, hue);
      text(c, v + " / " + d.n, x + 800, y + 1, 34, {
        color: hue,
        mono: true,
        align: "right",
      });
    }
    tag(
      c,
      d.rows.fixed.held + " earlier holds included",
      x,
      841,
      calm,
      "left",
      20,
    );
  }
  line(c, [86, 900], [1834, 900], grid);
  text(
    c,
    "Nine angles matched the success count from 41 on both sets.",
    86,
    982,
    45,
    { weight: 530 },
  );
}

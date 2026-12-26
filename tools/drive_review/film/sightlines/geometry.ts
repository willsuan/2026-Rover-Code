// Browser-side geometry. Split the exposed regions of each ink cell as solids
// cover them. The analysis code uses inclusion and exclusion instead.
import type { V3 } from "../../src/model";
import type { Point } from "../frame";
import type { Optics, Solid } from "./model";

type Poly = Point[];
export const sub = (a: V3, b: V3): V3 => [
  a[0] - b[0],
  a[1] - b[1],
  a[2] - b[2],
];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const shift = (eye: V3, offset: Point): V3 => [
  eye[0] + offset[0],
  eye[1] + offset[1],
  eye[2],
];
export function project(eye: Optics, p: V3): Point {
  const d = sub(p, eye.origin),
    u = eye.focal / dot(d, eye.axes[2]);
  return [319.5 + u * dot(d, eye.axes[0]), 319.5 + u * dot(d, eye.axes[1])];
}
export function center(p: V3[]): V3 {
  return p[0].map((v, i) => (p[2][i] + v) * 0.5) as V3;
}
export const meters = (v: V3) => v.map((x) => x * 0.001) as V3;
export const along = (a: V3, b: V3, t: number) =>
  a.map((x, i) => x + t * (b[i] - x)) as V3;
export function clipped(s: Solid, z: number): V3[] {
  const points: V3[] = [],
    out: V3[] = [];
  for (let i = 0; i < 8; i++) {
    const p = s.center.map(
      (v, k) =>
        v +
        s.axes[k].reduce(
          (x, w, j) => x + w * s.size[j] * (i & (1 << j) ? 0.5 : -0.5),
          0,
        ),
    ) as V3;
    if (p[2] >= z) out.push(p);
    for (let bit = 1; bit <= 4; bit *= 2)
      if (i & bit) {
        const q = points[i - bit];
        if ((q[2] - z) * (p[2] - z) < 0)
          out.push(along(p, q, (z - p[2]) / (q[2] - p[2])));
      }
    points.push(p);
  }
  return out.some((x) => x[2] > z) ? out : [];
}
const side = (a: Point, b: Point, p: Point) =>
  (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
function hull(points: Poly) {
  function sweep(list: Poly) {
    const path: Poly = [];
    for (const p of list) {
      while (path.length >= 2 && side(path.at(-2)!, path.at(-1)!, p) <= 0)
        path.pop();
      path.push(p);
    }
    path.pop();
    return path;
  }
  points.sort(([x, y], [u, v]) => x - u || y - v);
  return [...sweep(points), ...sweep(points.reverse())];
}
function clip(p: Poly, u: Point, v: Point): Poly {
  if (p.length < 3) return [];
  const result: Poly = [];
  let a = p.at(-1)!,
    s = side(u, v, a);
  for (const b of p) {
    const t = side(u, v, b);
    if (s * t < 0) {
      const k = s / (s - t);
      result.push([a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1])]);
    }
    if (t >= 0) result.push(b);
    a = b;
    s = t;
  }
  return result;
}
function area(r: Poly) {
  if (r.length < 3) return 0;
  let s = 0;
  for (let k = 1; k + 1 < r.length; k++) s += side(r[0], r[k], r[k + 1]);
  return Math.abs(s) * 0.5;
}
function remove(source: Poly[], mask: Poly): Poly[] {
  if (!source.length || area(mask) < 1e-12) return source;
  const output: Poly[] = [];
  for (const r of source) {
    let poly = r,
      prev = mask.at(-1)!;
    for (const p of mask) {
      const outside = clip(poly, p, prev);
      if (area(outside) > 1e-12) output.push(outside);
      poly = clip(poly, prev, p);
      if (poly.length < 3) break;
      prev = p;
    }
  }
  return output;
}
export function inspect(solids: Solid[], corners: V3[], eye: V3, bits: string) {
  const u = sub(corners[1], corners[0]),
    v = sub(corners[3], corners[0]),
    z = corners[0][2];
  const polygons = solids
    .filter((b) => /^(handle|stem|head|block\d+)$/.test(b.name))
    .map((s) => {
      return hull(
        clipped(s, Math.max(z, 0)).map((vertex) => {
          const p = sub(
            along(eye, vertex, (eye[2] - z) / (eye[2] - vertex[2])),
            corners[0],
          );
          return [dot(u, p) / 216, dot(v, p) / 216] as Point;
        }),
      );
    });
  let whole = 0,
    visible = 0;
  const ink: Poly[] = [],
    clear: Poly[] = [];
  for (let i = 0; i < 36; i++)
    if (bits[i] === "1") {
      const x = i % 6,
        y = Math.floor(i / 6);
      const cell: Poly = [
        [x, y],
        [x + 1, y],
        [x + 1, y + 1],
        [x, y + 1],
      ];
      let remaining: Poly[] = [cell];
      for (const p of polygons) remaining = remove(remaining, p);
      whole++;
      visible += remaining.reduce((t, v) => t + area(v), 0);
      ink.push(cell);
      clear.push(...remaining);
    }
  return {
    ink,
    clear,
    fraction: Math.min(1, Math.max(0, 1 - visible / whole)),
  };
}
export type Overlap = ReturnType<typeof inspect>;
export function ray(boxes: Solid[], eye: V3, p: V3) {
  let end = 1,
    object = "";
  for (const b of boxes) {
    if (!/^(handle|stem|head|block\d+)$/.test(b.name)) continue;
    const a = sub(eye, b.center),
      d = sub(p, eye);
    let lo = 0,
      hi = Math.min(1, eye[2] / (eye[2] - p[2]));
    for (let k = 0; k < 3; k++) {
      const axis = b.axes.map((v) => v[k]) as V3;
      const x = dot(axis, a),
        w = dot(axis, d),
        h = b.size[k] / 2;
      if (Math.abs(w) < 1e-12) {
        if (Math.abs(x) > h) hi = -1;
        continue;
      }
      const t = (-h - x) / w,
        u = (h - x) / w;
      lo = Math.max(lo, Math.min(t, u));
      hi = Math.min(hi, Math.max(t, u));
    }
    if (lo < hi && lo < end) {
      end = lo;
      object = b.name;
    }
  }
  return { point: along(eye, p, end), object };
}

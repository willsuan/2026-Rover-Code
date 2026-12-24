import * as T from "three";
import { sampleMs, tick } from "./model";
import type { Course, Fixture, Run, V3 } from "./model";

/** One wire drawing of the comparison run, using its recorded body transforms. */
export function alternative(c: Course, r: Run) {
  if (c.runs.length === 2) return c.runs.find((item) => item !== r)!;
  return c.runs.find(
    (item) => item.id === (r.id === "original" ? "reach_late" : "original"),
  )!;
}

export function delta(r: Run, b: Run, i: number) {
  const a = r.poses[i],
    q = b.poses[i];
  const yaw = r.motion[i][5] - b.motion[i][5];
  return {
    mm: Math.hypot(a[0] - q[0], a[1] - q[1]) * 1000,
    degrees:
      (Math.abs(Math.atan2(Math.sin(yaw), Math.cos(yaw))) * 180) / Math.PI,
  };
}

export class Ghost {
  readonly group = new T.Group();
  private lines: T.LineSegments;
  private bound: T.BufferAttribute;
  private segments: { body: number; points: T.Vector3[] }[] = [];
  private pos = new T.Vector3();
  private v = new T.Vector3();
  private q = new T.Quaternion();
  private next = new T.Quaternion();
  constructor(fixture: Fixture) {
    let size = 0;
    for (const part of fixture.parts) {
      if (part.body < 0) continue;
      const p = new T.Vector3(...part.p),
        q = new T.Quaternion(...part.q).normalize();
      const points: T.Vector3[] = [];
      const add = (...v: V3) =>
        points.push(new T.Vector3(...v).applyQuaternion(q).add(p));
      const [x, y, z] = part.size;
      if (part.kind === "box") {
        for (const u of [-1, 1])
          for (const w of [-1, 1]) {
            add(-x, u * y, w * z);
            add(x, u * y, w * z);
            add(u * x, -y, w * z);
            add(u * x, y, w * z);
            add(u * x, w * y, -z);
            add(u * x, w * y, z);
          }
      } else if (part.kind === "capsule") {
        add(0, 0, -y);
        add(0, 0, y);
      } else {
        for (let i = 0; i < 32; i++) {
          for (const s of [-1, 1]) {
            for (const j of [i, i + 1]) {
              const a = (j * Math.PI) / 16;
              if (part.kind === "sphere" && s === 1)
                add(x * Math.cos(a), 0, x * Math.sin(a));
              else add(x * Math.cos(a), x * Math.sin(a), s * y);
            }
          }
        }
      }
      size += points.length;
      this.segments.push({ body: part.body, points });
    }
    this.bound = new T.BufferAttribute(new Float32Array(size * 3), 3).setUsage(
      T.DynamicDrawUsage,
    );
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", this.bound);
    this.lines = new T.LineSegments(
      geo,
      new T.LineBasicMaterial({
        color: 0x7bf0eb,
        depthWrite: false,
        depthTest: false,
        transparent: true,
        opacity: 0.72,
      }),
    );
    this.lines.frustumCulled = false;
    this.lines.renderOrder = 7;
    this.group.add(this.lines);
    this.group.visible = false;
  }
  update(run: Run, ms: number) {
    this.group.visible = true;
    const i = tick(ms),
      a = run.poses[i],
      b = run.poses[Math.min(i + 1, run.poses.length - 1)];
    const f = ms / sampleMs - i;
    let count = 0;
    for (const { body, points } of this.segments) {
      const k = body * 7;
      this.pos.fromArray(a, k).lerp(this.v.fromArray(b, k), f);
      this.q
        .fromArray(a, k + 3)
        .normalize()
        .slerp(this.next.fromArray(b, k + 3).normalize(), f);
      for (const v of points) {
        this.v.copy(v).applyQuaternion(this.q).add(this.pos);
        this.bound.setXYZ(count++, this.v.x, this.v.y, this.v.z);
      }
    }
    this.bound.needsUpdate = true;
  }
}

import * as T from "three";
import { Bench } from "../arm";
import {
  Lens,
  arc,
  H,
  W,
  ice,
  gold,
  warn,
  text,
  tag,
  line,
  dot,
  wash,
  paper,
  ink,
} from "../frame";
import type { Ctx, Point } from "../frame";
import { clamp, mix } from "../data";
import type { V3 } from "../../src/model";
import { names, run, distance, turn, time } from "./model";
import type { Task, Policy } from "./model";

function create(lens: Lens, d: Task) {
  const rig = new Bench(lens, {
    table_z_m: d.table,
    destination_m: d.marker,
    obstacles: d.obstacles,
    decisions: { fused: { trace: run(d, "fixed").r.poses } },
  });
  // The quartered ring is a locator. Only the thin inner circle is the scoring boundary.
  rig.target.visible = false;
  const mark = new T.Group();
  mark.position.set(d.marker[0], d.marker[1], d.table + 0.00038);
  const light = new T.MeshBasicMaterial({
    color: ice,
    toneMapped: false,
    side: T.DoubleSide,
  });
  const rim = new T.MeshBasicMaterial({
    color: 0x91afa9,
    toneMapped: false,
    side: T.DoubleSide,
    transparent: true,
    opacity: 0.6,
  });
  const ring = (
    lo: number,
    hi: number,
    material: T.Material,
    angle = 0,
    span = 2 * Math.PI,
  ) => {
    const disc = new T.Mesh(
      new T.RingGeometry(lo, hi, 96, 1, angle, span),
      material,
    );
    mark.add(disc);
  };
  ring(0.0047, 0.005, light);
  ring(0, 0.001, light);
  for (let i = 0; i < 4; i++) {
    const a = (i * Math.PI) / 2;
    ring(0.021, 0.0216, rim, a + 0.12, Math.PI / 2 - 0.24);
    const point = new T.Mesh(new T.PlaneGeometry(0.013, 0.0009), light);
    point.position.set(0.029 * Math.cos(a), 0.029 * Math.sin(a), 0);
    point.rotation.z = a;
    mark.add(point);
  }
  rig.scene.add(mark);
  return rig;
}

type Camera = "bench" | "follow" | "overhead" | "split" | "lift" | "land";
type CameraPose = {
  at: V3;
  yaw: number;
  pitch: number;
  length: number;
  fov: number;
  offset: Point;
};
function setup(
  a: Task,
  pc: V3,
  angle: Camera,
  orbit: number,
  zoom: number,
  shift: number,
): CameraPose {
  const p = pc;
  let at: V3,
    yaw: number,
    pitch: number,
    length: number,
    fov: number,
    offset: Point = [shift, 0];
  switch (angle) {
    case "bench":
      at = [0.303, p[1] * 0.38, 0.447];
      yaw = -1.18 + orbit;
      pitch = 0.49;
      length = 1.005;
      fov = 36;
      break;
    case "follow":
      at = [p[0], p[1], p[2] + 0.039];
      yaw = -0.93 + orbit;
      pitch = 0.59;
      length = 0.49;
      fov = 36;
      break;
    case "overhead":
      at = [a.marker[0], mix(a.marker[1], p[1], 0.46), 0.3];
      yaw = -Math.PI / 2 + orbit;
      pitch = 1.564;
      length = 0.625;
      fov = 33;
      break;
    case "split":
      at = [p[0], p[1], p[2] + 0.017];
      yaw = -1.35 + orbit;
      pitch = 1.04;
      length = 0.762;
      fov = 32;
      break;
    case "lift":
      at = [p[0], p[1], p[2] + 0.023];
      yaw = 0.53 + orbit;
      pitch = 0.33;
      length = 0.47;
      fov = 34;
      break;
    case "land":
      at = [a.marker[0], a.marker[1], 0.279];
      yaw = -Math.PI / 2 + orbit;
      pitch = 1.569;
      length = 0.428;
      fov = 32;
      break;
  }
  return { at, yaw, pitch, length: length * zoom, fov, offset };
}
export const planName = (a: Task, k: Policy) =>
  names[k] + "   /   " + turn(run(a, k).p.turn) + " rad";
export function pane(
  c: Ctx,
  x: number,
  y: number,
  w: number,
  h: number,
  bg: string | CanvasGradient = "#091218ed",
) {
  c.fillStyle = bg;
  c.fillRect(x, y, w, h);
}
function indicator(
  c: Ctx,
  project: (v: V3) => Point,
  m: V3,
  pos: V3,
  hit: boolean,
) {
  const from = project(m),
    to = project(pos);
  const edge = hit ? ice : warn;
  c.save();
  c.setLineDash([7, 6]);
  line(c, from, to, edge, 2);
  c.restore();
  // Project the actual 5 mm disc at tool center height.
  const ring = (color: string, thick: number) => {
    c.beginPath();
    for (let j = 0; j <= 64; j++) {
      const t = (Math.PI * j) / 32;
      const p = project([
        m[0] + 0.005 * Math.cos(t),
        m[1] + 0.005 * Math.sin(t),
        pos[2],
      ]);
      if (j === 0) c.moveTo(...p);
      else c.lineTo(...p);
    }
    c.lineWidth = thick;
    c.strokeStyle = color;
    c.stroke();
  };
  ring(ink, 6);
  ring(ice, 2.5);
  dot(c, ...to, 8, ink);
  dot(c, ...to, 5, edge);
}
export class Stage {
  private rigs = new Map<number, ReturnType<typeof create>>();
  constructor(readonly lens: Lens) {}
  view(
    c: Ctx,
    a: Task,
    k: Policy,
    ms: number,
    angle: Camera,
    orbit = 0,
    zoom = 1,
    shift = 0,
  ) {
    let rig = this.rigs.get(a.index);
    if (!rig) {
      rig = create(this.lens, a);
      this.rigs.set(a.index, rig);
    }
    const { r } = run(a, k);
    const { a: pose, pc } = rig.place(ms, r.poses);
    const cut = angle === "land" || angle === "overhead";
    for (const part of [...rig.joints, ...rig.arms]) part.visible = !cut;
    for (const id of ["bridge", "left_pad", "right_pad"])
      rig.shapes.get(id)!.visible = !cut;
    const { at, yaw, pitch, length, fov, offset } = setup(
      a,
      pc,
      angle,
      orbit,
      zoom,
      shift,
    );
    if (angle === "split" || angle === "lift") {
      const center = rig.shapes.get("head")!.position;
      const fraction = angle === "split" ? 0.25 : 0.23;
      at[0] = mix(at[0], center.x, fraction);
      at[1] = mix(at[1], center.y, fraction);
    }
    this.lens.look(at, arc(at, yaw, pitch, length), fov, offset);
    this.lens.draw(rig.scene, c, 1.13);
    return { pose, pc };
  }
  split(
    c: Ctx,
    a: Task,
    k: Policy,
    ms: number,
    detail = false,
    labels = true,
    zoom = 1,
  ) {
    for (const [i, name] of (["fixed", k] as const).entries()) {
      c.save();
      c.beginPath();
      c.rect((i * W) / 2, 0, W / 2, H);
      c.clip();
      c.translate(((i - 0.5) * W) / 2, 0);
      const { r } = run(a, name);
      const end = ms >= r.duration,
        hit = r.error <= 5;
      const { pc, pose } = this.view(
        c,
        a,
        name,
        ms,
        detail ? "land" : "split",
        0,
        zoom,
      );
      if (end)
        indicator(
          c,
          (v) => this.lens.project(v),
          [a.marker[0], a.marker[1], pc[2]],
          pc,
          hit,
        );
      wash(c, [0, 110], [0, 360], "#070e13df", "#070e1300");
      tag(c, planName(a, name), 960, 161, i ? ice : gold, "center", 24);
      if (labels) {
        const title = end ? distance(r.error) : pose.phase.toUpperCase();
        const color = end ? (hit ? ice : warn) : paper;
        text(c, title, 960, 231, end ? 57 : 39, {
          color,
          align: "center",
          weight: 650,
          mono: !end,
          track: 0,
        });
      }
      c.restore();
    }
    line(c, [960, 0], [960, H], ink, 5);
  }
  guide(
    c: Ctx,
    a: Task,
    k: Policy,
    ms: number,
    angle: "bench" | "overhead" | "follow",
    orbit: number,
  ) {
    const { p, r } = run(a, k);
    const { pose, pc } = this.view(c, a, k, ms, angle, orbit);
    if (ms >= r.duration)
      indicator(
        c,
        (v) => this.lens.project(v),
        [a.marker[0], a.marker[1], pc[2]],
        pc,
        r.error <= 5,
      );
    wash(c, [0, H], [0, 690], "#040c12ec", "#040c1200");
    const atEnd = ms >= r.duration;
    const title = atEnd
      ? r.error <= 5
        ? "Inside the circle"
        : "Outside the circle"
      : pose.phase[0].toUpperCase() + pose.phase.slice(1);
    tag(c, planName(a, k), 75, 915, ice);
    text(c, title, 74, 995, 68, { weight: 590 });
    const now = clamp(ms, a.start, r.duration);
    tag(
      c,
      atEnd ? "Settled distance" : "Height above table",
      1845,
      915,
      atEnd ? paper : gold,
      "right",
    );
    text(
      c,
      atEnd ? distance(r.error) : distance(Math.max(0, 1000 * pose.bottom_m)),
      1845,
      995,
      62,
      { align: "right", color: atEnd ? (r.error <= 5 ? ice : warn) : paper },
    );
    return { time: time(now), phase: pose.phase, turn: p.turn };
  }
}

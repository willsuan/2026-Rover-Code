import * as T from "three";
import { Mechanism, FinishSet } from "../../src/mechanism";
import type { V3 } from "../../src/model";
import { range, shadowTexture } from "../range";
import {
  Lens,
  W,
  H,
  arc,
  badge,
  caption,
  dot,
  ink,
  line,
  tag,
  text,
  ice,
  gold,
  warn,
  paper,
  wash,
} from "../frame";
import type { Ctx } from "../frame";
import { clamp, mix } from "../data";
import { at, seconds, mm, profile } from "./model";
import type { Archive, Trace, Road, Angle, Profile } from "./model";

export type View = {
  index: number;
  run: number;
  angle: Angle;
  ms: number;
  exact?: boolean;
  rotate?: number;
  motion?: number;
};
const middle = W / 2;
const active = (r: Trace, t: number) =>
  r.cut === null ? ice : t >= r.cut ? gold : "#e0e0d6";
function verdict(r: Trace, t: number) {
  const visit = at(r, t);
  if (visit.hit) return "Strike  /  " + seconds(visit.hit.ms);
  if (t >= 8200) return "No strike  /  " + mm(r.endpoint.error) + " from goal";
  if (r.cut === null)
    return t < 100 ? "At departure" : "Uses original requests";
  if (!visit.after) return "Cut at " + seconds(r.cut);
  if (!r.servo.some((n) => n !== null && n <= t)) return "Zero requested";
  return mm(visit.travel) + " traveled after cut";
}

function sample(run: Trace, ms: number) {
  const step = clamp(ms / 20, 0, 410),
    i = Math.floor(step);
  const a = run.poses[i],
    b = run.poses[Math.min(410, i + 1)];
  const center: V3 = [
    mix(a[0], b[0], step - i),
    mix(a[1], b[1], step - i),
    mix(a[2], b[2], step - i),
  ];
  return { i, f: step - i, center };
}

export function strip(c: Ctx, row: Profile, y: number, delay: number | null) {
  let struck = 0;
  for (let j = 0; j < 31; j++) {
    const x = 410 + j * 41;
    const hit = row.delays[j] !== null;
    if (hit) struck++;
    c.fillStyle = hit ? warn : ice;
    c.fillRect(x, y, 37, 44);
    if (hit) {
      line(c, [x + 12, y + 15], [x + 25, y + 28], ink, 3.4);
      line(c, [x + 12, y + 28], [x + 25, y + 15], ink, 3.4);
    } else dot(c, x + 18, y + 22, 7, ink, 3);
    if (j * 20 === delay) {
      c.strokeStyle = paper;
      c.lineWidth = 4;
      c.strokeRect(x - 2, y - 6, 41, 56);
    }
  }
  text(c, String(struck) + "/31", 1828, y + 32, 29, {
    color: hitColor(struck),
    align: "right",
    mono: true,
  });
}
function hitColor(n: number) {
  return n > 0 ? warn : ice;
}

export class Board {
  scene = new T.Scene();
  private finish = new FinishSet();
  private rigs = new Map<string, Mechanism>();
  private shade: T.Mesh;
  constructor(
    readonly lens: Lens,
    readonly data: Archive,
  ) {
    range(this.scene);
    lens.studio(this.scene, [1.3, 0.23, 0.18], 3.1, true);
    this.shade = new T.Mesh(
      new T.PlaneGeometry(1.8, 1.6),
      new T.MeshBasicMaterial({
        color: 0x1b130b,
        map: shadowTexture(),
        transparent: true,
        opacity: 0.8,
        depthWrite: false,
      }),
    );
    this.scene.add(this.shade);
  }
  private rig(road: Road) {
    let m = this.rigs.get(road.name);
    if (!m) {
      m = new Mechanism(road.fixture, this.finish);
      this.rigs.set(road.name, m);
      this.scene.add(m.group);
    }
    this.rigs.forEach((item) => (item.group.visible = item === m));
    return m;
  }
  private drawSide(c: Ctx, v: View, side: number, movie: boolean) {
    const { index, ms, angle } = v;
    const road = this.data.cases[index],
      m = this.rig(road),
      run = road.runs[side ? v.run : 0];
    const lens = this.lens;
    const { i, f, center } = sample(run, ms);
    m.exact(!!v.exact);
    const pivot = road.runs[index ? 1 : 0].impacts[0];
    m.cutaway(
      angle === "link" ? pivot.part.replace("arm_", "tire_") : undefined,
    );
    m.display(run, i, f);
    this.shade.position.set(center[0], center[1], 0.002);
    this.shade.rotation.z = run.motion[i][5];
    const base = v.rotate ?? 0;
    const above = v.motion ?? 0;
    let focus: V3, eye: V3;
    if (angle === "link") {
      focus = [...pivot.point];
      eye = arc(focus, (index ? -1.06 : -2.065) + base, 0.36 + above, 1.19);
    } else if (angle === "plan") {
      // Both sides use a fixed map camera; never align each drive to the outcome.
      focus = [1.47, 0.23, 0];
      eye = arc(focus, -Math.PI / 2 + base, 1.565 - above, 7.35);
    } else {
      focus = [center[0] + (index ? 0.16 : -0.15), center[1], 0.245];
      eye = arc(focus, (index ? -1.01 : -2.04) + base, 0.45 + above, 3.28);
    }
    lens.look(focus, eye, 32, [0, -0.062]);
    c.save();
    c.beginPath();
    c.rect(side * middle, 0, middle, H);
    c.clip();
    c.translate((side - 0.5) * middle, 0);
    lens.draw(this.scene, c, 1.11);
    const visit = at(run, ms);
    if (angle === "plan") {
      const pt = lens.project([road.goal[0], road.goal[1], 0.02]);
      dot(c, ...pt, 18, ink);
      dot(c, ...pt, 13, paper, 3);
      c.lineWidth = 7;
      c.lineJoin = "round";
      c.lineCap = "round";
      c.strokeStyle = side ? gold : ice;
      c.beginPath();
      for (let j = 0; j <= i; j++) {
        const point = lens.project([run.poses[j][0], run.poses[j][1], 0.025]);
        if (!j) c.moveTo(...point);
        else c.lineTo(...point);
      }
      c.lineTo(...lens.project([center[0], center[1], 0.025]));
      c.stroke();
    }
    if (visit.hit) {
      const pos = lens.project(visit.hit.point);
      if (
        pos[0] >= W / 4 &&
        pos[0] <= (3 * W) / 4 &&
        pos[1] > 0 &&
        pos[1] < H
      ) {
        dot(c, ...pos, 38, warn, 4);
        dot(c, ...pos, 9, warn);
        dot(
          c,
          ...pos,
          44 + 32 * clamp((ms - visit.hit.ms) / 200),
          "#ff8555a0",
          3,
        );
      }
    }
    c.restore();
    c.save();
    c.translate(side * middle, 0);
    const x = 70;
    const color = visit.hit ? warn : active(run, ms),
      a = road.signal.ms;
    const y = movie ? 155 : 130;
    c.fillStyle = "#0a1014e0";
    c.fillRect(x - 4, y - 40, 620, 102);
    c.fillStyle = color;
    c.fillRect(x - 4, y - 40, 6, 102);
    tag(
      c,
      side ? "Zero request   /   +" + (run.cut! - a) + " ms" : "Original drive",
      x + 22,
      y - 6,
      side ? gold : ice,
      "left",
      23,
    );
    text(c, verdict(run, ms), x + 22, y + 41, 35, {
      color: visit.hit ? warn : paper,
      max: 575,
    });
    if (!movie) {
      const label = visit.hit
        ? visit.hit.part.includes("rear")
          ? "Rear link"
          : "Front link"
        : visit.after
          ? "After cut"
          : "Forward speed";
      const val = visit.hit
        ? visit.hit.n.toFixed(1) + " N"
        : visit.after
          ? mm(visit.travel)
          : visit.v.toFixed(2) + " m/s";
      wash(c, [0, H], [0, 810], "#090e12ed", "#090e1200");
      tag(c, label, x, 930, color);
      text(c, val, x, 990, 48, { mono: true, max: 370 });
      tag(c, "Turn rate", x + 415, 930, ice);
      text(c, visit.yaw.toFixed(3) + " rad/s", x + 415, 990, 45, {
        mono: true,
        max: 385,
      });
    }
    c.restore();
  }
  draw(c: Ctx, v: View, movie = false) {
    c.save();
    c.fillStyle = ink;
    c.fillRect(0, 0, W, H);
    this.drawSide(c, v, 0, movie);
    this.drawSide(c, v, 1, movie);
    line(c, [middle, 0], [middle, H], ink, 5);
    const road = this.data.cases[v.index];
    if (!movie) {
      badge(
        c,
        "Stop study  /  " + road.name,
        seconds(v.ms),
        v.ms < road.signal.ms ? "Before warning" : "Warning recorded",
      );
    }
    c.restore();
  }
  grid(c: Ctx, road: Road) {
    c.fillStyle = ink;
    c.fillRect(0, 0, W, H);
    const data = this.data,
      b = profile(data, road, "baseline");
    tag(c, "Extra time before zero request", 410, 260, paper, "left", 25);
    for (let i = 0; i <= 6; i++)
      tag(c, i * 100 + " ms", 428 + i * 205, 324, paper, "center", 21);
    const alt =
      road.name === "B/129"
        ? profile(data, road, "payload_plus")
        : profile(data, road, "y_plus");
    tag(c, "Nominal", 85, 433, paper, "left", 26);
    tag(
      c,
      road.name === "B/129" ? "+2 kg payload" : "Block y +15 mm",
      85,
      580,
      paper,
      "left",
      26,
    );
    strip(c, b, 399, null);
    strip(c, alt, 546, null);
    for (const [i, word] of ["Clear of strikes", "Strike"].entries()) {
      dot(c, 430 + i * 378, 706, 10, i ? warn : ice);
      tag(c, word, 455 + i * 378, 715, paper, "left", 24);
    }
    caption(
      c,
      road.name === "B/129"
        ? "A small load change moves the boundary."
        : "Timing has no universal cutoff.",
      road.name === "B/129"
        ? "The first strike moves from +120 ms to +280 ms. These results belong to this road and model."
        : "Move the step 15 mm sideways. Early and late cuts clear it. The middle delays strike.",
      "2 ms solver   /   One change per replay   /   Delays sampled every 20 ms",
    );
  }
}

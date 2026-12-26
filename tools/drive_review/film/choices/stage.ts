import * as T from "three";
import { Mechanism, FinishSet } from "../../src/mechanism";
import type { V3, Vec } from "../../src/model";
import { range, shadowTexture } from "../range";
import {
  Lens,
  arc,
  dot,
  line,
  tag,
  text,
  wash,
  ice,
  paper,
  warn,
  ink,
  gold,
  W,
  H,
} from "../frame";
import type { Ctx } from "../frame";
import { clamp, mix } from "../data";
import { chosen, place, slots, risk, ms, delta, mm } from "./book";
import type { Book, Selection, Card } from "./book";

function path(
  c: Ctx,
  points: Vec[],
  color: string,
  width: number,
  dash: number[] = [],
) {
  c.save();
  c.lineWidth = width;
  c.strokeStyle = color;
  c.setLineDash(dash);
  c.lineJoin = "round";
  c.lineCap = "round";
  c.beginPath();
  points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.stroke();
  c.restore();
}
function sign(c: Ctx, p: Vec, label: string, tint: string, r = 22) {
  dot(c, ...p, r, ink);
  dot(c, ...p, r, tint, 2.5);
  text(c, label, p[0], p[1] + r * 0.39, r * 1.14, {
    mono: true,
    align: "center",
    color: tint,
  });
}
function outline(
  c: Ctx,
  points: Vec[],
  color: string,
  width: number,
  dash: number[] = [],
) {
  path(c, points, "#101517a8", width + 4, dash);
  path(c, points, color, width, dash);
}
function endPath(path: V3[], time: number) {
  const u = clamp(time / 100, 0, 20),
    i = Math.floor(u);
  const a = path[i],
    b = path[Math.min(i + 1, 20)];
  const now: V3 = [
    mix(a[0], b[0], u - i),
    mix(a[1], b[1], u - i),
    mix(a[2], b[2], u - i),
  ];
  return [...path.slice(0, i + 1), now];
}
export type Look = {
  yaw?: number;
  pitch?: number;
  zoom?: number;
  wide?: boolean;
  print?: boolean;
  labels?: boolean;
  shown?: number;
  overlay?: boolean;
  depth?: boolean;
};

export class Stage {
  world = new T.Scene();
  private cache = new Map<Card, Mechanism>();
  private finish = new FinishSet();
  private shade: T.Mesh<T.PlaneGeometry, T.MeshBasicMaterial>;
  marks: Vec[] = [];
  constructor(
    readonly lens: Lens,
    readonly book: Book,
  ) {
    range(this.world);
    lens.studio(this.world, [0.56, 0, 0.2], 2.4, true);
    this.shade = new T.Mesh(
      new T.PlaneGeometry(1.8, 1.6),
      new T.MeshBasicMaterial({
        color: 0x1b130b,
        map: shadowTexture(),
        transparent: true,
        opacity: 0.84,
        depthWrite: false,
      }),
    );
    this.world.add(this.shade);
  }
  private rig(d: Card) {
    let m = this.cache.get(d);
    if (!m) {
      m = new Mechanism(d.fixture, this.finish);
      this.cache.set(d, m);
      this.world.add(m.group);
    }
    this.cache.forEach((item) => (item.group.visible = item === m));
    return m;
  }
  project(d: Card, x: number, y: number, height = 0.02): Vec {
    return this.lens.project(place(d.origin, x, y, height));
  }
  private drawing(c: Ctx, d: Card, s: Selection, t: number, opt: Look) {
    const p = d.predictions[s.model],
      pick = chosen(d, s),
      inspect = s.slot;
    const all = p.states.map((trajectory) => [
      this.project(d, 0, 0),
      ...trajectory.map((q) => this.project(d, q[0], q[1])),
    ]);
    const goal = this.book.goals[s.goal],
      target = this.project(d, goal[0], goal[1]);
    const branch = d.options[inspect],
      selected = all[inspect];
    const shifted = opt.shown ?? 7;
    this.marks = [];
    c.save();
    dot(c, ...target, 23, "#151a20b0");
    dot(c, ...target, 15, paper, 2.5);
    for (let i = 0; i < 4; i++) {
      const x = Math.cos((i * Math.PI) / 2),
        y = Math.sin((i * Math.PI) / 2);
      line(
        c,
        [target[0] + x * 11, target[1] + y * 11],
        [target[0] + x * 30, target[1] + y * 30],
        paper,
        3,
      );
    }
    // The supporting observations stop at time zero. The radius is shown only
    // for the selected calibrated model and only at its four forecast times.
    if (p.guard && s.guarded && pick >= 0 && inspect === pick) {
      for (let j = 0; j < 4; j++) {
        const [x, y] = p.states[inspect][j],
          r = p.guard.radius[inspect][j],
          ring: Vec[] = [];
        for (let i = 0; i <= 64; i++) {
          const u = (i * Math.PI) / 32;
          ring.push(this.project(d, x + r * Math.cos(u), y + r * Math.sin(u)));
        }
        c.save();
        path(c, ring, "#ffdc8ebf", 2, [5, 6]);
        c.fillStyle = "#ffdf8f22";
        c.fill();
        c.restore();
      }
    }
    for (let i = 0; i < Math.min(all.length, shifted); i++) {
      if (i === inspect || (opt.print && opt.labels === false)) continue;
      const ok = s.guarded ? p.guard!.options[i] : d.support[i];
      const color = pick === i ? gold : ok ? "#fffce8c2" : "#d9d9d9ad";
      outline(c, all[i], color, i === pick ? 5 : 3, ok ? [11, 10] : [3, 10]);
    }
    if (inspect < shifted) {
      outline(c, selected, gold, 7, [17, 10]);
      for (const pt of selected.slice(1)) {
        dot(c, ...pt, 7, ink);
        dot(c, ...pt, 4.5, gold);
      }
    }
    if (t > 0) {
      const q = endPath([[0, 0, 0], ...branch.path], t).map((x) =>
        this.project(d, x[0], x[1]),
      );
      outline(c, q, ice, 6);
      dot(c, ...q[q.length - 1], 10, ink);
      dot(c, ...q[q.length - 1], 7, ice);
    }
    if (opt.labels !== false) {
      // Keep the printed command keys distinct where endpoints nearly coincide.
      const ends = all.map((a) => a[4]);
      const right = opt.print
        ? 1452
        : clamp(Math.max(...ends.map((p) => p[0])) + 165, 1524, 1766);
      const middle = opt.print ? 483 : clamp(ends[3][1], 380, 655);
      if (opt.print) {
        c.fillStyle = "rgba(7,14,18,.90)";
        c.fillRect(1400, 158, 434, 607);
        tag(c, "DRIVE", 1430, 206, paper, "left", 20);
        tag(c, "STRIKE SCORE", 1806, 206, paper, "right", 20);
        line(c, [1428, 227], [1806, 227], "#5a666a", 1.5);
      }
      for (let i = 0; i < Math.min(all.length, shifted); i++) {
        const point = ends[i],
          y = middle + (3 - i) * (opt.print ? 71 : 79),
          mark: Vec = [right, y];
        const color = i === inspect ? gold : i === pick ? ice : paper;
        // Leaders identify a command. Explicit end discs delimit the forecast.
        path(c, [point, [right - 33, y]], "#151c22bb", 2.2, [3, 6]);
        dot(c, ...point, 9, ink);
        dot(c, ...point, 5.5, color);
        sign(c, mark, slots[i], color, i === inspect ? 29 : 24);
        this.marks.push(mark);
        if (opt.print) {
          const v = p.score[i];
          line(c, [1500, y], [1672, y], "#374448", 9);
          line(
            c,
            [1500, y],
            [1500 + 172 * v, y],
            v > 0.5 ? warn : v > 0.1 ? gold : ice,
            9,
          );
          text(c, risk(v), 1806, y + 10, 27, {
            mono: true,
            color,
            align: "right",
          });
        }
      }
    }
    c.restore();
  }
  draw(c: Ctx, d: Card, s: Selection, t: number, opt: Look = {}) {
    const rig = this.rig(d),
      b = d.options[s.slot],
      step = Math.floor(t / 20),
      event = b.contact;
    const along = t / 20 - step;
    rig.display(b, step, along);
    rig.exact(opt.depth === true);
    const pose = rig.bodies[0];
    this.shade.position.set(pose.position.x, pose.position.y, 0.002);
    this.shade.quaternion.copy(pose.quaternion);
    this.shade.rotation.x = this.shade.rotation.y = 0;
    let center: V3, eye: V3, fov: number;
    const rot = d.origin[2],
      near = s.view === "contact" && event,
      wide = opt.wide ?? false;
    const orient = opt.yaw ?? 0,
      scale = opt.zoom ?? 1;
    const side = event?.part.endsWith("left") ? 1 : -1;
    const bias = opt.pitch ?? 0;
    rig.cutaway(near ? event.part.replace("arm_", "tire_") : undefined);
    if (near) {
      center = event.point;
      const angle = rot + side * 1.14 + orient;
      eye = arc(center, angle, clamp(0.31 + bias, 0.09, 1.4), scale * 1.18);
      fov = 33;
    } else if (s.view === "plan") {
      center = place(d.origin, 0.55, 0, 0);
      eye = arc(
        center,
        rot - Math.PI / 2 + orient,
        clamp(1.325 + bias, 0.2, 1.568),
        scale * (wide ? 3.9 : 3.51),
      );
      fov = 32.5;
    } else {
      center = [pose.position.x + 0.26, pose.position.y, 0.29];
      eye = arc(
        center,
        rot + side * 1.96 + orient,
        clamp(0.385 + bias, 0.08, 1.55),
        scale * 2.8,
      );
      fov = 33;
    }
    this.lens.look(center, eye, fov, wide ? [-0.105, -0.045] : [0, -0.015]);
    this.lens.draw(this.world, c, 1.1);
    this.marks = [];
    if (s.view === "plan" && opt.overlay !== false)
      this.drawing(c, d, s, t, opt);
    if (event && t >= event.ms) {
      const pos = this.lens.project(event.point);
      const u = clamp((t - event.ms) / 175);
      if (pos[0] >= 0 && pos[0] <= W && pos[1] >= 0 && pos[1] <= H) {
        dot(c, ...pos, 37 + u * 27, "#ff733da0", 4);
        dot(c, ...pos, 22, warn, 5);
        dot(c, ...pos, 8, warn);
        if (!wide) {
          const x = pos[0] > W * 0.52 ? pos[0] - 395 : pos[0] + 77;
          const y = clamp(pos[1] - 190, 161, 735);
          line(c, pos, [x + 160, y + 62], warn, 3);
          c.fillStyle = ink;
          c.fillRect(x, y, 318, 93);
          tag(c, "First strike", x + 18, y + 33, warn, "left", 22);
          text(c, ms(event.ms), x + 18, y + 73, 34, { mono: true });
        }
      }
    }
    if (!wide) {
      wash(c, [0, H], [0, H - 206], "#0a1015b0", "#0a101500");
      tag(
        c,
        "Drive " + slots[s.slot] + "   /   " + ms(t),
        55,
        H - 51,
        paper,
        "left",
        27,
      );
      const n = Math.floor(t / 500) - 1;
      if (n >= 0)
        tag(
          c,
          mm(delta(d, s.model, s.slot, n)) +
            " error at " +
            ((n + 1) / 2).toFixed(1) +
            " s",
          W - 55,
          H - 51,
          ice,
          "right",
          25,
        );
      else if (s.view === "plan") {
        line(c, [W - 675, H - 61], [W - 609, H - 61], gold, 5);
        tag(c, "Forecast", W - 589, H - 51, paper, "left", 25);
        line(c, [W - 355, H - 61], [W - 289, H - 61], ice, 5);
        tag(c, "Simulation", W - 269, H - 51, paper, "left", 25);
      }
    }
  }
}

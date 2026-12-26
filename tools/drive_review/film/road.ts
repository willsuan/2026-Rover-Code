import * as T from "three";
import { Mechanism, FinishSet } from "../src/mechanism";
import type { V3, Vec } from "../src/model";
import { clamp, mm, mix, smooth } from "./data";
import type { Road, Vehicle, Reel, Media } from "./data";
import {
  Lens,
  H,
  W,
  arc,
  caption,
  focus,
  gold,
  ice,
  ink,
  line,
  observation,
  paper,
  progress,
  tag,
  text,
  warn,
  wash,
} from "./frame";
import type { Ctx } from "./frame";
import { range, shadowTexture } from "./range";

function track(
  points: (Vec | V3)[],
  mat: T.Material,
  z: number,
  radius: number,
) {
  const edge = new T.BufferGeometry();
  const xyz: number[] = [],
    indices: number[] = [];
  let u = 0,
    v = radius;
  for (let j = 0; j < points.length; j++) {
    const a = points[Math.max(0, j - 1)],
      b = points[Math.min(j + 1, points.length - 1)];
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (length > 1e-5) {
      u = (-(b[1] - a[1]) * radius) / length;
      v = ((b[0] - a[0]) * radius) / length;
    }
    const [x, y] = points[j];
    xyz.push(x + u, y + v, z, x - u, y - v, z);
    const k = j * 2;
    if (k) indices.push(k - 2, k - 1, k, k, k - 1, k + 1);
  }
  edge.setAttribute("position", new T.Float32BufferAttribute(xyz, 3));
  edge.setIndex(indices);
  mat.side = T.DoubleSide;
  return new T.Mesh(edge, mat);
}
function pointer(scene: T.Group, xy: V3) {
  const ring = new T.Mesh(
    new T.RingGeometry(0.075, 0.09, 56),
    new T.MeshBasicMaterial({ color: 0xf9f6e5, toneMapped: false }),
  );
  ring.position.set(xy[0], xy[1], 0.004);
  scene.add(ring);
  const dot = new T.Mesh(
    new T.CircleGeometry(0.013, 18),
    new T.MeshBasicMaterial({ color: 0xf9f6e5, toneMapped: false }),
  );
  dot.position.set(xy[0], xy[1], 0.004);
  scene.add(dot);
}

function location(r: Vehicle, ms: number): [number, number, V3] {
  const t = clamp(ms / 20, 0, r.poses.length - 1);
  const i = Math.floor(t),
    f = t - i,
    a = r.poses[i],
    b = r.poses[Math.min(i + 1, r.poses.length - 1)];
  return [i, f, [mix(a[0], b[0], f), mix(a[1], b[1], f), mix(a[2], b[2], f)]];
}

function labelPart(id: string) {
  return id.startsWith("arm_")
    ? "Suspension link"
    : id === "hull"
      ? "Chassis"
      : "Body contact";
}
function clippedSide(id: string) {
  return id.includes("rear_")
    ? "rear " + (id.endsWith("_left") ? "left" : "right")
    : id.includes("front_")
      ? "front " + (id.endsWith("_left") ? "left" : "right")
      : "";
}
class Rig {
  readonly model: Mechanism;
  readonly group = new T.Group();
  readonly alternatives = new T.Group();
  readonly shortlisted = new T.Group();
  private options: T.Mesh<T.BufferGeometry, T.Material>[] = [];
  private outline: T.Mesh<T.BufferGeometry>[] = [];
  readonly plan = new T.Group();
  readonly guide = new T.Group();
  readonly trail: T.Mesh<T.BufferGeometry>;
  private wheels = [0, 1, 2, 3, 4, 5].map(() => ({
    body: new T.Group(),
    shadow: new T.Mesh(
      new T.PlaneGeometry(0.51, 0.31),
      new T.MeshBasicMaterial(),
    ),
  }));
  private shade: T.Mesh;
  constructor(
    public d: Road,
    finish: FinishSet,
    shadow: T.Texture,
  ) {
    const m = (this.model = new Mechanism(d.fixture, finish));
    this.group.add(m.group, this.plan, this.guide, this.alternatives);
    const ground = new T.MeshBasicMaterial({
      transparent: true,
      map: shadow,
      depthWrite: false,
      opacity: 0.94,
    });
    const wheels = m.bodies.filter((o) => o.name.startsWith("wheel_"));
    if (wheels.length !== 6) throw Error("Six wheels expected");
    this.wheels.forEach((w, i) => {
      w.body = wheels[i];
      w.shadow.material = ground;
      this.group.add(w.shadow);
    });
    this.shade = new T.Mesh(
      new T.PlaneGeometry(1.9, 1.68),
      new T.MeshBasicMaterial({
        transparent: true,
        map: shadow,
        depthWrite: false,
        opacity: 0.75,
      }),
    );
    this.group.add(this.shade);
    pointer(this.plan, d.request.at(-1)!);
    const paths = new T.BufferGeometry().setFromPoints(
      d.request.map((z) => new T.Vector3(z[0], z[1], 0.005)),
    );
    const desired = new T.Line(
      paths,
      new T.LineDashedMaterial({
        color: 0xfffff4,
        dashSize: 0.07,
        gapSize: 0.06,
        toneMapped: false,
      }),
    );
    desired.computeLineDistances();
    this.plan.add(desired);
    const p = d.after;
    const path = p.poses.map((q) => [q[0], q[1]] as Vec);
    // A stationary hold does not produce a trail.
    this.trail = track(
      p.declined ? d.request : path,
      new T.MeshBasicMaterial({ color: 0x50ffe0, toneMapped: false }),
      0.009,
      0.0095,
    );
    if (!p.declined) {
      this.plan.add(
        track(
          p.route,
          new T.MeshBasicMaterial({ color: 0xffcf56, toneMapped: false }),
          0.006,
          0.0165,
        ),
        this.trail,
      );
    }
    const [ox, oy, heading] = d.survey.origin;
    this.alternatives.position.set(ox, oy, 0);
    this.alternatives.rotation.z = heading;
    this.alternatives.add(this.shortlisted);
    if (d.survey.pool?.searched) {
      const muted = new T.MeshBasicMaterial({
        color: 0xfffae1,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
        toneMapped: false,
      });
      const amber = new T.MeshBasicMaterial({ color: gold, toneMapped: false });
      for (const line of d.survey.pool.curves) {
        const strip = track(
          line.poses,
          line.chosen ? amber : muted,
          line.chosen ? 0.022 : 0.013,
          line.chosen ? 0.018 : 0.006,
        );
        if (line.chosen) {
          this.shortlisted.add(strip);
          this.outline.push(strip);
        } else {
          this.alternatives.add(strip);
          this.options.push(strip);
        }
      }
      if (d.survey.forecast) {
        const f = track(
          d.survey.forecast,
          new T.MeshBasicMaterial({ color: ice, toneMapped: false }),
          0.025,
          0.006,
        );
        this.shortlisted.add(f);
        this.outline.push(f);
      }
    }
    const [x, y, yaw] = d.survey.start;
    this.guide.position.set(x, y, 0);
    this.guide.rotation.z = yaw;
    for (const [i, b] of d.survey.boxes.entries()) {
      const error = Math.min(...d.survey.endGaps[i]);
      const color = error < 0 ? warn : gold;
      const size = new T.BoxGeometry(b[2] - b[0], b[3] - b[1], b[4] + 0.002);
      const border = new T.LineSegments(
        new T.EdgesGeometry(size),
        new T.LineBasicMaterial({
          color,
          toneMapped: false,
          transparent: true,
          depthTest: false,
          opacity: 0.9,
        }),
      );
      border.position.set(
        (b[2] + b[0]) * 0.5,
        (b[3] + b[1]) * 0.5,
        b[4] * 0.5 + 0.003,
      );
      const top = new T.Mesh(
        size,
        new T.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.24,
          depthWrite: false,
          toneMapped: false,
        }),
      );
      top.position.copy(border.position);
      this.guide.add(top, border);
    }
  }
  place(run: Vehicle, ms: number, plan = false, survey = false) {
    const [i, f, p] = location(run, ms);
    this.model.cutaway();
    this.model.display(run, i, f);
    this.wheels.forEach(({ body, shadow }) => {
      shadow.position.set(body.position.x, body.position.y, 0.002);
      shadow.rotation.z = run.motion[i][5];
    });
    this.shade.position.set(p[0], p[1], 0.001);
    this.shade.rotation.z = run.motion[i][5];
    this.plan.visible = plan;
    this.guide.visible = survey;
    this.alternatives.visible = false;
    if (run === this.d.after && !run.declined) {
      // Reveal only complete segments between recorded poses.
      this.trail.geometry.setDrawRange(0, i * 6);
    } else this.trail.geometry.setDrawRange(0, 0);
    return p;
  }
  reveal(t: number) {
    this.alternatives.visible = true;
    for (const [k, m] of this.options.entries()) {
      const v = smooth(progress(t - k * 18, 0, 1430));
      m.geometry.setDrawRange(0, Math.floor(v * 48) * 6);
      m.material.opacity = 0.47 - 0.32 * progress(t, 2650, 3600);
    }
    for (const [i, m] of this.outline.entries()) {
      const n = m.geometry.index!.count / 6;
      m.geometry.setDrawRange(
        0,
        Math.floor(n * smooth(progress(t - 930 * i, 2150, 3510))) * 6,
      );
    }
  }
}

export class RangeView {
  readonly scene = new T.Scene();
  private sand: ReturnType<typeof range>;
  readonly blocked: Rig;
  readonly cleared: Rig;
  constructor(
    private lens: Lens,
    private media: Media,
    d: Reel,
  ) {
    this.sand = range(this.scene);
    lens.studio(this.scene, [1.55, 0, 0.1], 3.45, true);
    const finish = new FinishSet(),
      shade = shadowTexture();
    finish.amber.color.setHex(0xf6ae23);
    finish.amber.metalness = 0.28;
    finish.crown.color.setHex(0xb66e3b);
    finish.terrain.color.setHex(0x6a3822);
    this.blocked = new Rig(d.strike, finish, shade);
    this.cleared = new Rig(d.arrival, finish, shade);
    this.scene.add(this.blocked.group, this.cleared.group);
  }
  select(blocked: boolean) {
    this.sand.color.setHex(0xffffff);
    this.blocked.group.visible = blocked;
    this.cleared.group.visible = !blocked;
    return blocked ? this.blocked : this.cleared;
  }
  opening(c: Ctx, t: number) {
    const r = this.select(false);
    const p = r.place(r.d.after, 0);
    p[2] = 0.3;
    this.lens.look(
      p,
      arc(p, -1.07 + 0.47 * t, 0.025 + 0.07 * t, 2.94 - 0.11 * t),
      32,
      [0.171, 0.018],
    );
    this.lens.draw(this.scene, c, 1.05);
    wash(c, [0, 0], [1270, 0], "#080e13df", "#080e1300");
    wash(c, [0, H], [0, 700], "#080e1369", "#080e1300");
    const h = 616 - 20 * t;
    tag(c, "Autonomy experiments", 87, h - 206, gold, "left", 25);
    text(c, "Before the", 80, h - 66, 119, { weight: 700, track: -6 });
    text(c, "wheels turn", 80, h + 50, 119, { weight: 700, track: -6 });
    line(c, [88, h + 115], [202 + 116 * t, h + 115], gold, 6);
    text(c, "Testing what the rover can see,", 87, h + 190, 38, {
      weight: 450,
    });
    text(c, "predict and verify.", 87, h + 238, 38, { weight: 450 });
  }
  contact(c: Ctx, elapsed: number) {
    const r = this.select(true),
      run = r.d.before,
      impact = run.impacts[0];
    const time = Math.max(0, impact.ms - 2700 + elapsed),
      stopped = time >= impact.ms;
    const now = Math.min(impact.ms, time);
    const base = r.place(run, now);
    const left = impact.part.endsWith("_left"),
      collider = impact.part.replace("arm_", "tire_");
    const t = smooth(progress(elapsed, 100, 2800)),
      orbit = progress(elapsed, 2700, 5700);
    const p = impact.point;
    const look: V3 = [
      mix(base[0] - 0.16, p[0], t),
      mix(base[1], p[1], t),
      mix(0.28, p[2] + 0.04, t),
    ];
    const yaw = (left ? 1 : -1) * (1.02 + 1.15 * t + 0.26 * orbit);
    this.lens.look(
      look,
      arc(
        look,
        yaw,
        0.37 - 0.21 * t + 0.19 * orbit,
        2.44 - 1.31 * t - 0.12 * orbit,
      ),
      31,
      [0.075, -0.035],
    );
    if (stopped) {
      r.model.cutaway(collider);
      const [i, f] = location(run, now);
      r.model.display(run, i, f);
    }
    this.lens.draw(this.scene, c, 1.05);
    if (stopped) {
      const point = this.lens.project(p);
      focus(
        c,
        point,
        [point[0] + 344, point[1] - 145],
        impact.n.toFixed(1) + " N",
        labelPart(impact.part),
      );
      caption(
        c,
        "The suspension catches the step.",
        run.gap && run.gap.tip > 0 && run.gap.shaft < 0
          ? "The link overlaps by " +
              mm(-run.gap.shaft, 3) +
              ". Its rounded tip alone still has " +
              mm(run.gap.tip, 3) +
              " of room."
          : "The near tire is faded to expose the contact point. The solver checks every 2 ms.",
        "Previous planner   /   " +
          clippedSide(impact.part) +
          "   /   " +
          (impact.ms / 1000).toFixed(3) +
          " s",
        warn,
      );
    } else {
      caption(
        c,
        "The first route looks clear.",
        "Watch the rear suspension as the rover crosses the step.",
        "Previous planner   /   " + (now / 1000).toFixed(3) + " s",
      );
    }
  }
  survey(c: Ctx, t: number) {
    const rig = this.select(true),
      d = rig.d;
    this.sand.color.setHex(0xb6c5cd);
    rig.place(d.after, 0, true, true);
    const at: V3 = [1.68, 0.1, 0.04];
    this.lens.look(
      at,
      arc(at, -1.63 + 0.11 * t, 1.26 + 0.2 * t, 4.12 - 0.45 * t),
      41,
      [0.03, -0.024],
    );
    this.lens.draw(this.scene, c, 1.06);
    const { endGaps, boxes, start } = d.survey;
    if (endGaps.length) {
      const closest = endGaps.map((v) => Math.min(...v)),
        gap = Math.min(...closest),
        b = boxes[closest.indexOf(gap)];
      const x = (b[0] + b[2]) * 0.5,
        y = (b[1] + b[3]) * 0.5,
        co = Math.cos(start[2]),
        si = Math.sin(start[2]);
      const pt = this.lens.project([
        start[0] + co * x - si * y,
        start[1] + si * x + co * y,
        b[4],
      ]);
      if (gap < 0)
        focus(
          c,
          pt,
          [Math.min(pt[0] + 170, 1410), pt[1] - 202],
          mm(-gap),
          "Goal overlap",
          warn,
        );
    }
    observation(
      c,
      this.media,
      d.survey.pair[0],
      92,
      151,
      346,
      216,
      "Parked left camera",
    );
    caption(
      c,
      "Check the whole suspension at the goal.",
      "The stereo estimate puts part of the rover inside the outlined step. It stays parked.",
      "Same road   /   no route accepted",
      gold,
    );
  }
  search(c: Ctx, t: number) {
    const rig = this.select(false),
      s = rig.d.survey,
      pool = s.pool!;
    rig.place(rig.d.after, 0, false, true);
    this.sand.color.setHex(0x283a50);
    rig.reveal(t);
    const u = progress(t, 0, 6100);
    const target: V3 = [1.58, 0.14, 0.03];
    this.lens.look(
      target,
      arc(target, -1.76 + 0.29 * u, 1.36 - 0.21 * u, 4.22 - 0.44 * u),
      39,
      [0.01, -0.067],
    );
    this.lens.draw(this.scene, c, 1.07);
    const phase = t < 2450;
    if (!phase) {
      c.fillStyle = ink + "da";
      c.fillRect(W - 472, 121, 387, s.forecast ? 112 : 69);
      line(c, [W - 442, 156], [W - 382, 156], gold, 5);
      tag(c, "Chosen curve", W - 358, 163, paper, "left", 18);
      if (s.forecast) {
        line(c, [W - 442, 198], [W - 382, 198], ice, 5);
        tag(c, "Predicted track", W - 358, 205, paper, "left", 18);
      }
    }
    const label = pool.curves.length + " of " + pool.total + " proposals shown";
    caption(
      c,
      phase
        ? "A different road leaves room to turn."
        : "Which turn will the rover actually follow?",
      phase
        ? "The planner bends the path while keeping the goal fixed."
        : s.forecast
          ? "The rover checks clearance along both the planned curve and the predicted drift."
          : "The highlighted curve passes the finer clearance check.",
      "Parked   /   " + label,
      phase ? paper : gold,
    );
  }
  arrival(c: Ctx, elapsed: number) {
    const rig = this.select(false),
      d = rig.d,
      r = d.after,
      now = clamp(elapsed, 0, r.duration),
      done = elapsed >= r.duration;
    const p = rig.place(r, now, true, elapsed < 1100);
    p[2] = 0.272;
    if (elapsed < 3200) {
      const t = progress(elapsed, 0, 3200),
        a: V3 = [1.52 + 0.28 * t, 0.11, 0.1];
      this.lens.look(
        a,
        arc(a, -1.76 + 0.24 * t, 1.18 - 0.18 * t, 4.35 - 0.48 * t),
        39,
        [0, -0.065],
      );
    } else if (elapsed < 5930) {
      const t = progress(elapsed, 3200, 5930);
      this.lens.look(
        p,
        arc(p, -1.08 - 0.46 * t, 0.27 + 0.21 * t, 2.11 + 0.4 * t),
        31,
        [0, -0.02],
      );
    } else {
      const t = progress(elapsed, 5930, 10400),
        a: V3 = [mix(p[0], 1.57, 0.86 * t), p[1] * 0.45, 0.18];
      this.lens.look(
        a,
        arc(a, -2.47 + 0.76 * t, 0.76 + 0.34 * t, 2.75 + 1.84 * t),
        37,
        [0.03, -0.09],
      );
    }
    this.lens.draw(this.scene, c, 1.06);
    if (done) {
      caption(
        c,
        "The rover reaches the goal.",
        "No recorded body strike. The distance is measured after settling.",
        "Another road   /   " + mm(r.miss, 1) + " from the requested position",
        ice,
      );
    } else {
      caption(
        c,
        d.survey.pool?.searched
          ? "Follow the chosen path."
          : r.rerouted
            ? "A detour opens on the next road."
            : "A route opens on the next road.",
        d.before.declined
          ? "The previous planner declined this start. The new route passes the clearance check."
          : "Both planners see the same road. The new route passes the clearance check.",
        "Driving   /   " + (now / 1000).toFixed(2) + " s",
      );
    }
    c.fillStyle = ink + "c5";
    c.fillRect(W - 382, 121, 297, 112);
    line(c, [W - 353, 156], [W - 290, 156], gold, 5);
    tag(c, "Planned", W - 265, 163, paper, "left", 18);
    line(c, [W - 353, 198], [W - 290, 198], ice, 5);
    tag(c, "Driven", W - 265, 205, paper, "left", 18);
  }
}

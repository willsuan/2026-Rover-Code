import * as T from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import type { V3 } from "../src/model";
import type { Grip, Media, Shape, Mat, Pose } from "./data";
import { bracket, clamp, mix, mm } from "./data";
import type { Ctx, Point } from "./frame";
import {
  Lens,
  arc,
  caption,
  dot,
  focus,
  gold,
  ice,
  image,
  ink,
  line,
  paper,
  progress,
  tag,
  text,
  warn,
  wash,
  W,
  H,
} from "./frame";
import { shadowTexture } from "./range";

const z = new T.Vector3(0, 0, 1);
const material = (color: number, metalness = 0.48, roughness = 0.4) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });
const box = (s: V3, r = 0.002) => new RoundedBoxGeometry(...s, 2, r);
const cyl = (r: number, h: number) =>
  new T.CylinderGeometry(r, r, h, 40).rotateX(Math.PI / 2);
const yAxle = (r: number, w: number) => new T.CylinderGeometry(r, r, w, 48);
const point = (a: V3, b: V3, u: number): V3 => [
  mix(a[0], b[0], u),
  mix(a[1], b[1], u),
  mix(a[2], b[2], u),
];
function part(
  parent: T.Object3D,
  shape: T.BufferGeometry,
  finish: T.Material,
  at: V3 = [0, 0, 0],
) {
  const m = new T.Mesh(shape, finish);
  m.position.set(...at);
  m.castShadow = m.receiveShadow = true;
  parent.add(m);
  return m;
}
function orient(a: Mat) {
  return new T.Quaternion()
    .setFromRotationMatrix(
      new T.Matrix4().set(...a[0], 0, ...a[1], 0, ...a[2], 0, 0, 0, 0, 1),
    )
    .normalize();
}
function place(o: T.Object3D, a: Shape, b: Shape, s: number) {
  o.position.set(...point(a.center_m, b.center_m, s));
  o.quaternion.copy(orient(a.rotation)).slerp(orient(b.rotation), s);
}
function bench() {
  const c = document.createElement("canvas");
  c.width = c.height = 1024;
  const g = c.getContext("2d")!;
  g.fillStyle = "#263745";
  g.fillRect(0, 0, 1024, 1024);
  for (let j = 0; j < 16; j++)
    for (let k = 0; k < 16; k++) {
      const x = 32 + j * 64,
        y = 32 + k * 64;
      dot(g, x, y, 3.9, "#11191e");
      dot(g, x, y, 2.8, "#0c1419");
      line(g, [x - 2, y + 3], [x + 2, y + 3], "#65747d", 1);
      if (j % 4 === 0 && k % 4 === 0) {
        line(g, [x - 11, y], [x + 11, y], "#568193", 1.4);
        line(g, [x, y - 11], [x, y + 11], "#568193", 1.4);
      }
    }
  const map = new T.CanvasTexture(c);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 8;
  return new T.MeshStandardMaterial({ map, roughness: 0.76, metalness: 0.17 });
}

type RigRecord = Pick<Grip, "table_z_m" | "destination_m" | "obstacles"> & {
  decisions: { fused: { trace: Pose[] } };
};
export class Bench<D extends RigRecord = Grip> {
  readonly scene = new T.Scene();
  readonly black = material(0x141e27, 0.35, 0.47);
  readonly joint = material(0x394352, 0.72, 0.36);
  readonly rubber = material(0x10171c, 0.06, 0.91);
  readonly gold = material(0xf0ac37, 0.39, 0.36);
  readonly silver = material(0xa7b3bb, 0.69, 0.34);
  readonly white = material(0xede9dc, 0.22, 0.36);
  readonly label = material(0x5daeb2, 0.13, 0.7);
  readonly amber = material(0xef7236, 0.32, 0.52);
  readonly shapes = new Map<string, T.Group>();
  readonly joints: T.Group[] = [];
  readonly arms: T.Group[] = [];
  readonly shadow: T.Mesh<T.PlaneGeometry, T.MeshBasicMaterial>;
  readonly target = new T.Group();
  readonly start: number;
  readonly end: number;
  constructor(
    public lens: Lens,
    public d: D,
  ) {
    const tr = d.decisions.fused.trace;
    const first = tr[0],
      table = d.table_z_m;
    this.start = first.ms;
    this.end = tr.at(-1)!.ms;
    this.scene.background = new T.Color(0x15212a);
    this.scene.fog = new T.FogExp2(0x182b38, 0.33);
    const key = lens.studio(this.scene, [0.37, 0, 0.39], 0.69, false);
    key.shadow.normalBias = 0.00036;
    part(
      this.scene,
      new T.PlaneGeometry(24, 24),
      material(0x141f2c, 0.05, 0.85),
      [0.35, 0, -0.02],
    );
    part(this.scene, box([0.94, 0.9, 0.032], 0.008), this.joint, [
      0.342,
      0,
      table - 0.0161,
    ]);
    part(this.scene, new T.PlaneGeometry(0.933, 0.89), bench(), [
      0.342,
      0,
      table,
    ]);
    for (const side of [-1, 1]) {
      part(this.scene, box([0.91, 0.005, 0.005], 0.001), this.gold, [
        0.342,
        side * 0.449,
        table - 0.011,
      ]);
      for (const x of [-0.052, 0.756])
        part(this.scene, box([0.056, 0.049, table - 0.032]), this.black, [
          x,
          side * 0.393,
          (table - 0.032) / 2,
        ]);
    }
    for (const [radius, h, m, height] of [
      [0.09, 0.039, this.black, 0.0195],
      [0.077, 0.013, this.silver, 0.045],
      [0.072, 0.06, this.gold, 0.08],
      [0.067, 0.046, this.black, 0.126],
    ] as const)
      part(this.scene, cyl(radius, h), m, [0, 0, table + height]);
    const lineMat = new T.MeshBasicMaterial({ color: ice, toneMapped: false });
    for (const turn of [0, Math.PI / 2, Math.PI, 1.5 * Math.PI]) {
      this.target.add(
        new T.Mesh(
          new T.RingGeometry(
            0.028,
            0.0305,
            20,
            1,
            turn + 0.1,
            Math.PI / 2 - 0.2,
          ),
          lineMat,
        ),
      );
      part(this.target, box([0.009, 0.00085, 0.0003], 0), lineMat, [
        0.037 * Math.cos(turn),
        0.037 * Math.sin(turn),
        0,
      ]).rotation.z = turn;
    }
    part(this.target, cyl(0.0021, 0.00018), lineMat);
    this.target.position.set(
      d.destination_m[0],
      d.destination_m[1],
      table + 0.0004,
    );
    this.scene.add(this.target);
    for (const patch of d.obstacles) {
      const h = part(this.scene, box(patch.size_m, 0.0004), this.amber);
      place(h, patch, patch, 0);
    }
    for (const [id, shape] of Object.entries(first.boxes)) {
      const body = this.piece(id, shape.size_m);
      this.shapes.set(id, body);
      this.scene.add(body);
    }
    first.joints_m.forEach((p, i) => {
      if (i === 3) return;
      const h = new T.Group(),
        rad = [0.048, 0.039, 0.029][i];
      this.joints.push(h);
      this.scene.add(h);
      part(h, yAxle(rad, rad * 2.4), this.black);
      for (const sign of [-1, 1]) {
        part(h, yAxle(rad * 0.94, 0.012), this.silver, [
          0,
          rad * 1.24 * sign,
          0,
        ]);
        part(h, yAxle(rad * 0.8, 0.012), i === 2 ? this.gold : this.joint, [
          0,
          (rad * 1.24 + 0.006) * sign,
          0,
        ]);
        for (let q = 0; q < 6; q++) {
          const a = (q * Math.PI) / 3;
          part(h, yAxle(0.00235, 0.003), this.black, [
            rad * 0.63 * Math.cos(a),
            (rad * 1.24 + 0.012) * sign,
            rad * 0.63 * Math.sin(a),
          ]);
        }
        part(h, yAxle(rad * 0.34, 0.014), i === 2 ? this.joint : this.gold, [
          0,
          (rad * 1.24 + 0.01) * sign,
          0,
        ]);
      }
      const a = new T.Group();
      this.arms.push(a);
      this.scene.add(a);
      const length = new T.Vector3(...p).distanceTo(
        new T.Vector3(...first.joints_m[i + 1]),
      );
      if (i < 2) {
        const w = 0.038 - i * 0.004,
          span = length - 0.045;
        part(a, box([w * 1.42, w * 1.52, length - 0.009], 0.011), this.white);
        part(a, box([w * 1.28, w * 1.56, span - 0.028], 0.007), this.joint);
        for (const side of [-1, 1]) {
          part(a, box([w * 0.29, w * 0.24, span * 0.86], 0.003), this.silver, [
            w * 0.56 * side,
            0,
            0,
          ]);
          part(a, box([w * 0.62, 0.002, span * 0.79], 0.0008), this.black, [
            0,
            w * 0.79 * side,
            0,
          ]);
          part(a, box([w * 0.23, 0.0022, span * 0.72], 0.0007), this.gold, [
            0,
            w * 0.81 * side,
            0,
          ]);
        }
        for (const v of [-1, 1])
          part(a, box([w * 1.5, w * 1.63, 0.016], 0.004), this.gold, [
            0,
            0,
            v * span * 0.39,
          ]);
      } else {
        part(a, cyl(0.016, length), this.silver);
        part(a, cyl(0.021, 0.018), this.black, [0, 0, length * 0.19]);
        part(a, cyl(0.018, 0.005), this.gold, [0, 0, length * 0.32]);
      }
    });
    const materialShade = new T.MeshBasicMaterial({
      transparent: true,
      map: shadowTexture(),
      depthWrite: false,
      opacity: 0.65,
    });
    this.shadow = new T.Mesh(new T.PlaneGeometry(0.15, 0.13), materialShade);
    this.scene.add(this.shadow);
  }
  piece(id: string, size: V3) {
    const a = new T.Group(),
      [x, y, h] = size;
    if (id === "handle") {
      part(
        a,
        box([x - 0.02, y - 0.001, h - 0.001], 0.005),
        this.label,
        [-0.002, 0, 0],
      );
      for (let i = -5; i <= 5; i++) {
        part(a, box([0.0015, y, h], 0.0007), this.black, [i * 0.014, 0, 0]);
      }
      part(a, box([0.008, y, h], 0.002), this.black, [-x / 2 + 0.004, 0, 0]);
      part(a, box([0.012, y, h], 0.002), this.gold, [x / 2 - 0.006, 0, 0]);
    } else if (id === "stem") part(a, box(size), this.silver);
    else if (id === "head") {
      part(a, box([x, y - 0.018, h], 0.003), this.joint, [0, -0.009, 0]);
      part(a, box([x, 0.018, h], 0.002), this.silver, [0, y / 2 - 0.009, 0]);
      part(a, box([x * 0.72, 0.005, 0.00035], 0.0001), this.gold, [
        0,
        y / 2 - 0.022,
        h / 2 + 0.00018,
      ]);
    } else if (id === "bridge") {
      part(a, box(size), this.silver);
      part(a, box([x * 0.68, y * 0.96, h * 0.98], 0.002), this.black, [
        x * 0.37,
        0,
        0,
      ]);
      part(a, box([0.012, 0.052, 0.038], 0.003), this.gold, [
        -x / 2 - 0.004,
        0,
        0,
      ]);
    } else {
      const sign = id === "left_pad" ? 1 : -1;
      part(a, box(size, 0.0007), this.rubber);
      part(a, box([x * 0.86, y * 0.76, h * 0.92], 0.001), this.gold, [
        0,
        sign * y * 0.32,
        0,
      ]);
      part(a, box([x * 0.53, y * 0.9, h * 0.82], 0.001), this.joint, [
        -x * 0.53,
        sign * y * 0.2,
        0,
      ]);
    }
    return a;
  }
  place(ms: number, track: Pose[] = this.d.decisions.fused.trace) {
    const [a, b, t] = bracket(track, ms);
    this.shapes.forEach((body, k) => place(body, a.boxes[k], b.boxes[k], t));
    const nodes = a.joints_m.map(
      (p, i) => new T.Vector3(...point(p, b.joints_m[i], t)),
    );
    for (let i = 0; i < 3; i++) {
      this.joints[i].position.copy(nodes[i]);
      this.joints[i].rotation.z = Math.atan2(nodes[1].y, nodes[1].x);
      const link = this.arms[i],
        axis = nodes[i + 1].clone().sub(nodes[i]).normalize();
      link.position.lerpVectors(nodes[i], nodes[i + 1], 0.5);
      link.quaternion.setFromUnitVectors(z, axis);
    }
    const pc = point(a.load_m, b.load_m, t);
    this.shadow.position.set(pc[0], pc[1], this.d.table_z_m + 0.00021);
    this.shadow.material.opacity = 0.6 - 0.42 * clamp(a.bottom_m / 0.1);
    return { a, pc };
  }
}

function history(c: Ctx, trace: Pose[], row: Pose) {
  const start = trace[0].ms,
    end = trace.at(-1)!.ms;
  const floor = Math.min(0, ...trace.map((r) => r.bottom_m)),
    ceil = Math.max(...trace.map((r) => r.bottom_m));
  const x = (t: number) => 1330 + ((t - start) / (end - start)) * 463;
  const y = (v: number) => 327 - ((v - floor) / (ceil - floor)) * 89;
  c.fillStyle = "#071118db";
  c.fillRect(1297, 133, 531, 240);
  tag(c, "Tool height", 1330, 181, paper);
  text(
    c,
    mm(Math.abs(row.bottom_m) < 0.00005 ? 0 : row.bottom_m, 1),
    1795,
    184,
    36,
    { color: ice, align: "right", mono: true },
  );
  line(c, [1330, 327], [1793, 327], "#a6bdd459");
  line(c, [1330, 238], [1793, 238], "#a6bdd459");
  c.beginPath();
  c.lineWidth = 4;
  c.strokeStyle = ice;
  for (const p of trace) {
    if (p.ms > row.ms) break;
    c.lineTo(x(p.ms), y(p.bottom_m));
  }
  c.stroke();
  dot(c, x(row.ms), y(row.bottom_m), 6, ice);
}
export class Manipulation {
  readonly rig: Bench;
  constructor(
    private lens: Lens,
    private media: Media,
    private record: import("./data").Reel,
  ) {
    this.rig = new Bench(lens, record.pickup);
  }
  identify(c: Ctx, t: number) {
    const rig = this.rig;
    const a = rig.place(0);
    const at: V3 = [a.pc[0], a.pc[1] + 0.072, 0.301];
    this.lens.look(
      at,
      arc(at, -0.74 + 0.31 * t, 1.14 - 0.18 * t, 0.64 - 0.05 * t),
      42,
      [0.214, -0.04],
    );
    this.lens.draw(rig.scene, c);
    wash(c, [0, 0], [1320, 0], "#091015fa", "#09101500");
    const view = rig.d.views[0],
      q = view.anchors.filter((v) => v !== null);
    const x = 88,
      y = 159,
      s = 613;
    image(c, this.media, view.rgb, x, y, s, s);
    tag(c, "Stationary camera 1", x, 130, paper, "left", 18);
    if (q.length === 2) {
      const a = q[0],
        b = q[1];
      const distance = Math.hypot(...a.point_m.map((x, i) => x - b.point_m[i]));
      for (let i = 0; i < q.length; i++) {
        const pos: Point = [
          x + (s * (q[i].pixel[0] + 0.5)) / 160,
          y + (s * (q[i].pixel[1] + 0.5)) / 160,
        ];
        const color = i === 0 ? gold : ice;
        const offset: Point = [
          pos[0] + (i ? 100 : -100),
          pos[1] + (i ? 116 : -116),
        ];
        dot(c, ...pos, 12, color, 3);
        line(c, pos, offset, color, 3);
        c.fillStyle = ink;
        c.fillRect(offset[0] - 78, offset[1] - 22, 156, 44);
        tag(
          c,
          i ? "9 frames" : "5 frames",
          offset[0],
          offset[1] + 7,
          color,
          "center",
          18,
        );
      }
      caption(
        c,
        "Two grip points on one stationary tool.",
        "Noise moves the preferred grip along the handle. The earlier test refused the pickup.",
        mm(distance, 1) + " between estimates",
      );
    } else {
      caption(
        c,
        "A grip point is hard to verify.",
        "Compare both depth histories before committing to a pickup.",
        "Two views   /   " + rig.d.frames_per_camera + " frames each",
      );
    }
  }
  stability(c: Ctx, elapsed: number) {
    const trial = this.record.stability;
    c.fillStyle = "#101a24";
    c.fillRect(0, 0, W, H);
    const x = 172,
      y = 213,
      w = 449,
      step = 562,
      shifted = elapsed < 3900;
    const value = shifted ? "fault" : "observed",
      ok = !trial.stopped[value];
    const i =
      trial.images[1].motion[value].score > trial.images[0].motion[value].score
        ? 1
        : 0;
    const v = trial.images[i];
    const cols = [
      v.early,
      shifted ? v.yaw_fault : v.late,
      shifted ? v.fault_change : v.observed_change,
    ];
    const labels = [
      "First 5 frames",
      "Last 4 frames",
      "Change   /   camera " + (i + 1),
    ];
    for (let i = 0; i < 3; i++) {
      const left = x + i * step;
      tag(
        c,
        labels[i],
        left,
        y - 27,
        i === 1 && shifted ? warn : paper,
        "left",
        22,
      );
      c.save();
      if (i === 2) c.filter = "brightness(220%)";
      image(c, this.media, cols[i], left, y, w, w);
      c.restore();
      if (i === 2)
        tag(c, "2.2× display gain", left + 22, y + w - 22, paper, "left", 16);
    }
    const max = Math.max(
      trial.limit * 1.35,
      1.16 * trial.scores.fault,
      1.16 * trial.scores.observed,
    );
    const meter = (v: number) => x + (943 * v) / max;
    const strength = trial.scores[value];
    const color = ok ? ice : warn;
    line(c, [x, 754], [x + 943, 754], "#3e4b55", 10);
    line(c, [x, 754], [meter(strength), 754], color, 10);
    line(c, [meter(trial.limit), 727], [meter(trial.limit), 783], paper, 3);
    tag(
      c,
      "Limit " + trial.limit.toFixed(5),
      meter(trial.limit),
      713,
      paper,
      "center",
      17,
    );
    tag(c, "Score " + strength.toFixed(5), x + 1020, 766, color, "left", 25);
    tag(c, ok ? "Pass" : "Hold", x + 1573, 766, color, "right", 30);
    caption(
      c,
      shifted
        ? "Test the shape with a camera fault."
        : "Check the same tool without the fault.",
      shifted
        ? "A trained filter compares two depth bursts. Shifting the second burst triggers a hold."
        : "Both cameras now pass the stability check. The larger of the two scores is shown.",
      shifted
        ? "Injected yaw change   /   " + trial.fault_yaw_deg.toFixed(2) + "°"
        : "No injected change",
      color,
    );
  }
  transfer(c: Ctx, t: number) {
    const rig = this.rig,
      end = rig.end - rig.start;
    const now = rig.start + clamp(t, 0, end),
      { a, pc } = rig.place(now);
    const done = t >= end;
    const u = progress(t, 0, end);
    if (t < 2250) {
      const aim: V3 = [pc[0], pc[1] + 0.021, 0.322];
      this.lens.look(
        aim,
        arc(
          aim,
          -0.82 + (0.47 * t) / 2250,
          0.31 + (0.1 * t) / 2250,
          0.476 - (0.06 * t) / 2250,
        ),
        29,
        [-0.042, -0.04],
      );
    } else if (t < 5920) {
      const at: V3 = [0.315, 0.038, 0.443];
      const q = progress(t, 2250, 5920);
      this.lens.look(
        at,
        arc(at, -0.92 - 0.69 * q, 0.29 + 0.16 * q, 1.26 - 0.06 * q),
        32,
        [-0.063, -0.032],
      );
    } else {
      const v = progress(t, 5920, end + 2200);
      const p: V3 = [pc[0], pc[1] + 0.062, 0.294];
      this.lens.look(
        p,
        arc(p, -0.66 + 0.46 * v, 0.69 - 0.31 * v, 0.58 + 0.11 * v),
        32,
        [-0.045, -0.04],
      );
    }
    this.lens.draw(rig.scene, c, 1.04);
    const d = rig.d.decisions.fused;
    if (!done) {
      history(c, d.trace, a);
      const label =
        t < 2250
          ? "Close on the measured handle."
          : t < 5920
            ? "Watch the tool clear the table."
            : "Set down and release.";
      const note =
        t < 2250
          ? "The original depth pixels still have to clear both finger pads."
          : t < 5920
            ? "The chart tracks the tool’s lowest surface relative to the table."
            : "The target marks the requested center of the handle.";
      caption(
        c,
        label,
        note,
        a.phase +
          "   /   " +
          (now / 1000).toFixed(2) +
          " s   /   " +
          a.load_n.toFixed(2) +
          " N upward support",
        gold,
      );
    } else {
      const p = this.lens.project(pc);
      focus(
        c,
        p,
        [p[0] + 350, p[1] - 199],
        mm(d.error_m!, 2),
        "Placement error",
        ice,
      );
      caption(
        c,
        "Verify after letting go.",
        "A separate check confirms the final tool position and release.",
        "Verified placement   /   " + mm(d.error_m!, 2),
        ice,
      );
    }
    return u;
  }
  hold(c: Ctx) {
    const d = this.record.hold;
    c.fillStyle = "#111e28";
    c.fillRect(0, 0, W, H);
    const pics = [d.views[0].rgb, d.views[0].depth, d.views[1].depth];
    for (let i = 0; i < pics.length; i++) {
      const x = 118 + 568 * i;
      image(c, this.media, pics[i], x, 206, 526, 526);
      tag(
        c,
        ["Color", "Raw depth   /   01", "Raw depth   /   02"][i],
        x,
        177,
        paper,
      );
    }
    caption(
      c,
      "The next pickup stays on hold.",
      "All " +
        d.counts.tested +
        " alternate grasps failed the clearance check against the original depth samples.",
      "Separate trial   /   no movement",
      gold,
    );
  }
}

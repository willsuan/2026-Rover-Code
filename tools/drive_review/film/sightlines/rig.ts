import * as T from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { Lens, ice, warn, gold } from "../frame";
import type { Ctx, Point } from "../frame";
import type { V3 } from "../../src/model";
import type { Book, Case, Evidence, Solid, Optics } from "./model";
import { center, meters, ray, shift, along } from "./geometry";

const vector = (p: V3) => new T.Vector3(...meters(p));
function axes(r: V3[]) {
  const mat = new T.Matrix4();
  mat.set(...r[0], 0, ...r[1], 0, ...r[2], 0, 0, 0, 0, 1);
  return mat;
}
function finish(color: number, metalness = 0.35, roughness = 0.47) {
  return new T.MeshStandardMaterial({ color, metalness, roughness });
}
function bright(color: string, opacity = 1) {
  return new T.MeshBasicMaterial({
    color,
    toneMapped: false,
    side: T.DoubleSide,
    transparent: opacity < 1,
    opacity,
    depthWrite: opacity >= 1,
  });
}
function brick(
  group: T.Object3D,
  size: V3,
  at: V3,
  mat: T.Material,
  r = 0,
  casts = true,
) {
  const geo = r
    ? new RoundedBoxGeometry(...meters(size), 2, r * 0.001)
    : new T.BoxGeometry(...meters(size));
  const body = new T.Mesh(geo, mat);
  body.position.copy(vector(at));
  body.castShadow = casts;
  body.receiveShadow = true;
  group.add(body);
  return body;
}
function table(book: Book) {
  const group = new T.Group();
  const steel = finish(0x65717c, 0.8, 0.35),
    shell = finish(0x17212a, 0.7, 0.42);
  brick(group, [860, 1000, 29], [15, -83, -19.5], shell, 8, false);
  brick(
    group,
    [854, 994, 6],
    [15, -83, -3.1],
    finish(0x3b4a58, 0.56, 0.57),
    3,
    false,
  );
  // A display bracket connects the robot pedestal to the cabinet below the worktop.
  brick(group, [240, 188, 26], [-463, -83, -54], shell, 5, false);
  brick(group, [168, 168, 11], [-500, -83, -41], steel, 3, false);
  for (const x of [-563, -437])
    for (const y of [-146, -20]) {
      const bolt = new T.Mesh(
        new T.CylinderGeometry(0.007, 0.007, 0.006, 6),
        shell,
      );
      bolt.rotateX(Math.PI / 2);
      bolt.position.copy(vector([x, y, -34]));
      group.add(bolt);
    }
  const grid: number[] = [];
  for (let i = -300; i <= 300; i += 25) {
    grid.push(i, -340, 0, i, 310, 0, -325, i, 0, 325, i, 0);
  }
  const line = new T.BufferGeometry();
  line.setAttribute(
    "position",
    new T.Float32BufferAttribute(
      grid.map((k) => k * 0.001),
      3,
    ),
  );
  group.add(
    new T.LineSegments(
      line,
      new T.LineBasicMaterial({
        color: 0x99b2be,
        transparent: true,
        opacity: 0.27,
      }),
    ),
  );
  const ticks = new T.InstancedMesh(
    new T.BoxGeometry(0.00065, 0.001, 0.00008),
    bright("#a9c2c6", 0.5),
    262,
  );
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 131; j++) {
      const m = new T.Matrix4().makeScale(1, j % 5 ? 4 : 9, 1);
      ticks.setMatrixAt(
        i * 131 + j,
        m.setPosition((5 * j - 325) / 1000, i ? 0.31 : -0.34, 0),
      );
    }
  }
  group.add(ticks);
  const edge = new T.Mesh(
    new T.RingGeometry(0.2496, 0.2504, 160),
    bright("#d1e4dc", 0.55),
  );
  edge.position.z = 0.00002;
  group.add(edge);
  for (const x of [-393, 423])
    for (const y of [-561, 395]) {
      const screw = new T.Mesh(
        new T.CylinderGeometry(0.007, 0.007, 0.002, 20),
        steel,
      );
      screw.rotateX(Math.PI / 2);
      screw.position.copy(vector([x, y, 0.2]));
      group.add(screw);
      brick(group, [7, 1.2, 0.25], [x, y, 1.2], shell, 0, false).rotateZ(0.47);
    }
  for (const x of [-1, 1]) {
    brick(group, [16, 950, 21], [x * 423 + 15, -83, -18], steel, 2, false);
    for (let i = 0; i < 3; i++)
      brick(
        group,
        [4, 19, 19],
        [x * 432 + 15, -241 + i * 28, -18],
        bright(gold),
        1,
        false,
      );
  }
  const codes = book.cells.map((bits, i) => {
    const cv = document.createElement("canvas");
    cv.width = cv.height = 300;
    const c = cv.getContext("2d")!;
    c.fillStyle = "#fcfcf2";
    c.fillRect(0, 0, 300, 300);
    c.fillStyle = "#0a0f15";
    for (let j = 0; j < 36; j++)
      if (bits[j] === "1")
        c.fillRect(30 + 40 * (j % 6), 30 + 40 * Math.floor(j / 6), 40, 40);
    const tex = new T.CanvasTexture(cv);
    tex.colorSpace = T.SRGBColorSpace;
    tex.anisotropy = 4;
    const panel = new T.Mesh(
      new T.PlaneGeometry(0.045, 0.045),
      new T.MeshStandardMaterial({ map: tex, roughness: 0.8 }),
    );
    panel.receiveShadow = true;
    group.add(panel);
    const outline = new T.Mesh(
      new T.RingGeometry(0.031, 0.0325, 72),
      bright(i < 8 ? "#bfe3ce" : ice),
    );
    group.add(outline);
    return { panel, outline };
  });
  return { group, codes };
}
function piece(s: Solid) {
  const g = new T.Group();
  const grip = s.name.includes("pad"),
    arm = s.name === "bridge" || grip;
  const color =
    s.name === "head"
      ? 0xf28d38
      : s.name === "handle"
        ? 0x344151
        : arm
          ? 0xc5d2ca
          : s.name === "stem"
            ? 0x969ca0
            : 0xa54537;
  const material = finish(
    color,
    grip ? 0.18 : 0.48,
    s.name === "head" ? 0.38 : 0.49,
  );
  brick(
    g,
    s.size,
    [0, 0, 0],
    material,
    Math.min(1.85, ...s.size.map((x) => x * 0.18)),
  );
  const [x, y, z] = s.size;
  const rubber = finish(0x13202b, 0.15, 0.6),
    metal = finish(0xd1d3cd, 0.77, 0.26);
  if (s.name === "handle") {
    for (let j = 0; j < 15; j++)
      brick(
        g,
        [2, y + 0.15, z + 0.15],
        [-79 + j * 10, 0, 0],
        j === 0 || j === 14 ? finish(0xf6aa34) : rubber,
        1,
        false,
      );
    brick(g, [36, 11, 0.18], [0, 0, z / 2], metal, 0, false);
    for (let i = -2; i <= 2; i++)
      brick(g, [1, i ? 4 : 8, 0.2], [i * 6, 0, z / 2 + 0.08], rubber, 0, false);
  }
  if (s.name === "head") {
    for (const sign of [-1, 1]) {
      brick(
        g,
        [x + 0.2, 6, z + 0.2],
        [0, sign * (y / 2 - 5), 0],
        rubber,
        1,
        false,
      );
      brick(g, [x - 2, 0.4, z - 2], [0, (sign * y) / 2, 0], metal, 0, false);
    }
    brick(g, [x - 12, 16, 0.3], [0, 0, z / 2], metal, 0.4, false);
    for (let j = 0; j < 3; j++)
      brick(
        g,
        [4, 8, 0.3],
        [j * 8 - 8, 0, z / 2 + 0.2],
        rubber,
        0,
        false,
      ).rotateZ(-0.28);
  }
  if (grip)
    brick(g, [x - 3, y + 0.2, 14], [0, 0, -z / 2 + 8], rubber, 1, false);
  g.setRotationFromMatrix(axes(s.axes));
  g.position.copy(vector(s.center));
  return g;
}
function linkage(task: Case) {
  const g = new T.Group(),
    joint = finish(0x586372, 0.73, 0.3),
    shell = finish(0xc4ccc8, 0.47, 0.42),
    sleeve = finish(0x1c2a39, 0.65, 0.36),
    band = finish(0xfdaa33, 0.35, 0.4);
  const p = task.links.map(vector);
  const y = new T.Vector3(0, 1, 0);
  function shaft(a: T.Vector3, b: T.Vector3, r: number, m: T.Material) {
    const v = b.clone().sub(a);
    const mesh = new T.Mesh(new T.CylinderGeometry(r, r, v.length(), 36), m);
    mesh.quaternion.setFromUnitVectors(y, v.normalize());
    mesh.position.lerpVectors(a, b, 0.5);
    mesh.castShadow = mesh.receiveShadow = true;
    g.add(mesh);
  }
  const radial = p[1].clone().sub(p[0]);
  const axis = new T.Vector3(-radial.y, radial.x, 0).normalize();
  for (let i = 0; i < 3; i++) {
    const a = p[i],
      b = p[i + 1],
      d = b.clone().sub(a).normalize();
    const point = (t: number) => a.clone().lerp(b, t);
    const along = (x: number) => a.clone().addScaledVector(axis, x);
    const r = i === 2 ? 0.028 : 0.041;
    shaft(along(-r * 0.86), along(r * 0.86), r, joint);
    for (const s of [-1, 1]) {
      shaft(along(s * r * 0.85), along(s * r * 0.94), r * 0.8, sleeve);
      shaft(along(s * r * 0.94), along(s * r * 0.99), r * 0.55, band);
      shaft(along(s * r * 0.99), along(s * r * 1.02), r * 0.41, joint);
    }
    if (i < 2) {
      const plate = new T.Group();
      g.add(plate);
      plate.position.copy(point(0.5));
      plate.quaternion.setFromUnitVectors(y, d);
      const length = 1000 * b.distanceTo(a) - 39;
      brick(plate, [48, length, 40], [0, 0, 0], shell, 8);
      brick(plate, [51, length * 0.51, 27], [0, -0.02 * length, 0], sleeve, 5);
      brick(plate, [53, 9, 36], [0, length * 0.27, 0], band, 3);
      const hose = (t: number) => point(t).addScaledVector(axis, 0.029);
      shaft(hose(0.09), hose(0.92), 0.004, sleeve);
    } else {
      shaft(a, b, 0.015, sleeve);
      shaft(point(0.53), point(0.83), 0.018, joint);
      shaft(point(0.78), point(0.89), 0.019, band);
    }
  }
  const foot = p[0].clone();
  foot.z = -0.038;
  shaft(foot, p[0], 0.048, joint);
  return g;
}
function lensHead() {
  const g = new T.Group();
  const frame = finish(0xb6c0c5, 0.65, 0.36),
    dark = finish(0x1b252f, 0.55, 0.37);
  // Camera decoration sits behind the optical center. Rays start at the origin.
  brick(g, [71, 54, 32], [0, 0, -44], frame, 5, false);
  brick(g, [75, 47, 8], [0, 0, -54], dark, 3, false);
  for (let i = 0; i < 8; i++)
    brick(g, [1.8, 32, 3], [-21 + i * 6, 0, -60], dark, 0.5, false);
  const ring = (r: number, len: number, z: number, m: T.Material) => {
    const layer = new T.Mesh(
      new T.CylinderGeometry(r * 0.001, r * 0.001, len * 0.001, 52),
      m,
    );
    layer.rotateX(Math.PI / 2);
    layer.position.z = 0.001 * z;
    g.add(layer);
  };
  ring(22, 14, -25, dark);
  ring(21, 8, -16, frame);
  ring(22, 13, -9, dark);
  ring(21, 3, -2, bright(ice));
  ring(18, 1, -0.75, finish(0x0a3447, 0.7, 0.15));
  return g;
}
function aim(body: T.Group, c: Optics, origin: V3) {
  body.position.copy(vector(origin));
  body.setRotationFromMatrix(axes(c.axes).transpose());
}
function drop(group: T.Group) {
  group.traverse((child) => {
    if (child instanceof T.Mesh || child instanceof T.Line) {
      child.geometry.dispose();
      for (const m of [child.material].flat()) m.dispose();
    }
  });
  group.clear();
}

export class Rig {
  readonly studio = new T.Scene();
  readonly bed: ReturnType<typeof table>;
  readonly actors = new T.Group();
  readonly optics = [lensHead(), lensHead()];
  readonly beam = new T.Group();
  private previous?: Case;
  private readonly terminal: T.Mesh;
  private readonly direct: T.Line;
  private readonly fan: T.Mesh;
  private readonly surface: T.Mesh;
  private readonly orbit: T.Mesh;
  constructor(
    readonly lens: Lens,
    book: Book,
  ) {
    const set = this.studio;
    set.background = new T.Color(0x111923);
    set.fog = new T.FogExp2(0x111923, 0.23);
    lens.studio(set, [0, -0.02, 0.09], 0.67, false);
    this.bed = table(book);
    set.add(this.bed.group, this.actors, ...this.optics, this.beam);
    const geometry = new T.BufferGeometry();
    geometry.setAttribute(
      "position",
      new T.BufferAttribute(new Float32Array(36), 3),
    );
    this.fan = new T.Mesh(geometry, bright(ice, 0.16));
    this.fan.frustumCulled = false;
    const path = new T.BufferGeometry();
    path.setAttribute(
      "position",
      new T.BufferAttribute(new Float32Array(6), 3),
    );
    this.direct = new T.Line(
      path,
      new T.LineBasicMaterial({ color: 0xffba43, toneMapped: false }),
    );
    this.direct.frustumCulled = false;
    this.terminal = new T.Mesh(
      new T.SphereGeometry(0.0045, 24, 12),
      bright(gold),
    );
    this.surface = new T.Mesh(
      new T.RingGeometry(0.024, 0.026, 64),
      bright(gold),
    );
    this.orbit = new T.Mesh(
      new T.RingGeometry(0.979, 1, 128),
      bright(gold, 0.8),
    );
    this.beam.add(
      this.direct,
      this.fan,
      this.terminal,
      this.surface,
      this.orbit,
    );
  }
  display(
    c: Ctx,
    a: Case,
    v: Evidence,
    eye: number,
    code: number,
    move: Point,
    options: {
      angle?: number;
      zoom?: number;
      focus?: number;
      cut?: boolean;
      pan?: number;
      showBoth?: boolean;
      overhead?: boolean;
      fade?: number;
    } = {},
  ) {
    const {
      angle = 0.6,
      zoom = 1,
      focus = 0,
      cut = false,
      pan = -0.15,
      showBoth = true,
      overhead = false,
      fade = 0,
    } = options;
    if (a !== this.previous) {
      drop(this.actors);
      this.actors.add(...a.solids.map(piece), linkage(a));
      this.previous = a;
    }
    const camera = v.cameras[eye],
      base = camera.origin,
      origin = shift(base, move);
    const location = v.corners[code - 40],
      mark = center(location);
    const result = ray(a.solids, origin, mark);
    const color = result.object ? warn : ice;
    const behind = !!(cut && result.object);
    this.actors.children.forEach(
      (g, i) => (g.visible = !behind || a.solids[i]?.name !== result.object),
    );
    this.bed.codes.forEach(({ panel, outline }, i) => {
      const corners = v.corners[i],
        p = center(corners);
      const direction = sub2(corners[1], corners[0]);
      panel.position.set(p[0] * 0.001, p[1] * 0.001, 0.0004);
      panel.rotation.z = Math.atan2(direction[1], direction[0]);
      outline.position.copy(panel.position);
      outline.position.z = 0.00055;
      outline.visible = i >= 8 && i !== code - 40;
    });
    for (const [k, lens] of this.optics.entries()) {
      lens.visible = !overhead && (showBoth || k === eye);
      aim(lens, v.cameras[k], k === eye ? origin : v.cameras[k].origin);
    }
    this.beam.visible = !overhead;
    const direct = this.direct.geometry.getAttribute("position"),
      fan = this.fan.geometry.getAttribute("position");
    const p = behind ? mark : result.point;
    direct.setXYZ(0, ...meters(origin));
    direct.setXYZ(1, ...meters(p));
    direct.needsUpdate = true;
    const beamColor = behind ? gold : color;
    (this.direct.material as T.LineBasicMaterial).color.set(beamColor);
    (this.fan.material as T.MeshBasicMaterial).color.set(beamColor);
    (this.terminal.material as T.MeshBasicMaterial).color.set(beamColor);
    for (let i = 0; i < 4; i++) {
      fan.setXYZ(3 * i, ...meters(origin));
      fan.setXYZ(3 * i + 1, ...meters(location[i]));
      fan.setXYZ(3 * i + 2, ...meters(location[(i + 1) % 4]));
    }
    fan.needsUpdate = true;
    this.terminal.position.copy(vector(p));
    this.surface.position.copy(vector(mark));
    this.surface.position.z = 0.0007;
    this.orbit.visible = Math.hypot(...move) > 1;
    this.orbit.position.copy(vector(base));
    this.orbit.scale.setScalar(0.001 * Math.hypot(...move));
    const dest = overhead
      ? ([0, -28, 0] as V3)
      : along([0, -24, 317], mark, focus);
    const d = overhead ? 710 : 1390 / zoom;
    const view: V3 = overhead
      ? [0, -29, d]
      : [
          dest[0] + d * Math.sin(angle),
          dest[1] - d * Math.cos(angle),
          dest[2] + (0.34 + 0.5 * focus) * d,
        ];
    this.lens.look(meters(dest), meters(view), overhead ? 50 : 37, [
      pan,
      0.018 + fade,
    ]);
    this.lens.draw(this.studio, c, 1.08);
    return {
      mark: this.lens.project(meters(mark)),
      end: this.lens.project(meters(p)),
      eye: this.lens.project(meters(origin)),
      color,
      blocker: result.object,
    };
  }
}
function sub2(a: V3, b: V3): Point {
  return [a[0] - b[0], a[1] - b[1]];
}

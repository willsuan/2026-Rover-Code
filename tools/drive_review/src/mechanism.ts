import * as T from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type { Shape, V3, Fixture, Post, Run } from "./model";

const zAxis = new T.Vector3(0, 0, 1);
type Finish = T.MeshStandardMaterial;
function metal(color: number, metalness = 0.42, roughness = 0.47) {
  return new T.MeshStandardMaterial({ color, metalness, roughness });
}
export class FinishSet {
  tire = metal(0x11161a, 0.04, 0.84);
  tread = metal(0x282d30, 0.13, 0.78);
  plate = metal(0xd5d8ce, 0.5, 0.39);
  milled = metal(0x9aa6a9, 0.62, 0.29);
  pivot = metal(0x414c52, 0.67, 0.36);
  panel = metal(0x283136, 0.46, 0.5);
  void = metal(0x131a20, 0.37, 0.66);
  amber = metal(0xf0ae36, 0.43, 0.37);
  brass = metal(0xffca64, 0.47, 0.34);
  terrain = metal(0x70594b, 0.06, 0.89);
  crown = metal(0xb3845d, 0.07, 0.86);
  rubber = metal(0x241e20, 0.06, 0.82);
  light = metal(0xdef8ef, 0.12, 0.28);
}

function mesh(
  parent: T.Object3D,
  geo: T.BufferGeometry,
  m: T.Material,
  p: V3 = [0, 0, 0],
) {
  const g = new T.Mesh(geo, m);
  g.castShadow = true;
  g.receiveShadow = true;
  g.position.set(...p);
  parent.add(g);
  return g;
}
function box(w: number, h: number, d: number, r = 0) {
  return r ? new RoundedBoxGeometry(w, h, d, 2, r) : new T.BoxGeometry(w, h, d);
}
function cyl(radius: number, height: number, n = 40) {
  return new T.CylinderGeometry(radius, radius, height, n).rotateX(Math.PI / 2);
}
function ring(R: number, r: number) {
  return new T.TorusGeometry(R, r, 7, 52);
}

function decal(text: string, bg: string, color: string) {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 128;
  const k = c.getContext("2d")!;
  k.fillStyle = bg;
  k.fillRect(0, 0, c.width, c.height);
  k.fillStyle = color;
  k.textAlign = "center";
  k.textBaseline = "middle";
  k.font = '800 84px "Helvetica Neue", Arial, sans-serif';
  k.fillText(text, 256, 69, 472);
  const t = new T.CanvasTexture(c);
  t.colorSpace = T.SRGBColorSpace;
  t.anisotropy = 4;
  return new T.MeshStandardMaterial({
    color: 0xffffff,
    map: t,
    metalness: 0.1,
    roughness: 0.62,
  });
}

// Static decorations for one rigid component are merged by finish. The solver
// body's local origin and rotation remain unchanged. No wheel-scale instancing
// can alias two independent joint rotations.
function batch(group: T.Group) {
  group.updateMatrixWorld();
  const bins = new Map<T.Material, T.BufferGeometry[]>();
  group.traverse((o) => {
    if (!(o instanceof T.Mesh)) return;
    let entries = bins.get(o.material);
    if (!entries) {
      entries = [];
      bins.set(o.material, entries);
    }
    const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone();
    g.applyMatrix4(o.matrixWorld);
    entries.push(g);
  });
  group.clear();
  for (const [mat, geometry] of bins)
    mesh(group, mergeGeometries(geometry), mat);
  return group;
}

function rim(g: T.Group, a: FinishSet, r: number, w: number, sign: number) {
  const side = w * 0.5 * sign;
  mesh(g, cyl(r * 0.74, 0.004), a.tire, [0, 0, side]);
  mesh(g, ring(r * 0.86, 0.0029), a.tread, [0, 0, side]);
  mesh(g, cyl(r * 0.565, 0.006), a.pivot, [0, 0, side + 0.002 * sign]);
  mesh(g, ring(r * 0.555, 0.0051), a.milled, [0, 0, side + 0.004 * sign]);
  mesh(g, cyl(r * 0.485, 0.007), a.void, [0, 0, side + 0.002 * sign]);
  for (let i = 0; i < 8; i++) {
    const v = (i * Math.PI) / 4;
    const x = Math.cos(v),
      y = Math.sin(v);
    mesh(g, box(r * 0.36, 0.014, 0.007), a.milled, [
      r * 0.35 * x,
      r * 0.35 * y,
      side + 0.004 * sign,
    ]).rotation.z = v + 0.13;
    mesh(g, cyl(0.0038, 0.007, 6), a.plate, [
      0.061 * x,
      0.061 * y,
      side + 0.008 * sign,
    ]);
  }
  mesh(g, cyl(0.032, 0.018, 12), a.pivot, [0, 0, side + 0.006 * sign]);
  mesh(g, cyl(0.023, 0.012, 12), a.amber, [0, 0, side + 0.013 * sign]);
  mesh(g, cyl(0.0105, 0.01, 6), a.void, [0, 0, side + 0.017 * sign]);
}
function wheel(g: T.Group, a: FinishSet, shape: Shape) {
  const [r, half] = shape.size;
  if (shape.kind === "sphere") {
    mesh(g, new T.SphereGeometry(r, 40, 30), a.tire);
    for (const v of [-0.7, -0.35, 0, 0.35, 0.7]) {
      mesh(g, ring((r - 0.001) * Math.sqrt(1 - v * v), 0.0021), a.tread, [
        0,
        0,
        v * r,
      ]);
    }
    for (let i = 0; i < 10; i++) {
      mesh(g, ring(r - 0.001, 0.0021), a.tread).rotation.set(
        Math.PI / 2,
        (i * Math.PI) / 10,
        0,
        "YXZ",
      );
    }
    for (const s of [-1, 1])
      mesh(g, cyl(0.026, 0.004), a.amber, [0, 0, s * (r - 0.001)]);
    return;
  }
  const w = half * 2;
  mesh(g, cyl(r - 0.006, w - 0.002, 60), a.tire);
  for (let i = 0; i < 32; i++) {
    const t = (i * Math.PI) / 16;
    for (const v of [-1, 1]) {
      const obj = mesh(g, box(0.01, 0.016, w * 0.48), a.tread, [
        (r - 0.0058) * Math.cos(t),
        (r - 0.0058) * Math.sin(t),
        v * w * 0.246,
      ]);
      obj.rotation.set(v * 0.31, 0, t, "ZYX");
    }
  }
  rim(g, a, r, w, 1);
  rim(g, a, r, w, -1);
  // The indexing mark rotates with the joint even at low ground speed.
  for (const s of [-1, 1])
    mesh(g, box(0.023, 0.005, 0.0015), a.brass, [0.096, 0, s * half]);
}

function link(g: T.Group, a: FinishSet, p: Shape) {
  const [r, h] = p.size;
  const long = p.id.includes("rear");
  mesh(
    g,
    new T.CapsuleGeometry(r, 2 * h, 6, 24).rotateX(Math.PI / 2),
    long ? a.amber : a.plate,
  );
  for (const s of [-1, 1]) {
    mesh(g, cyl(r * 1.018, 0.022), a.pivot, [0, 0, s * (h - 0.018)]);
    mesh(g, cyl(r * 1.025, 0.004), a.milled, [0, 0, s * (h - 0.035)]);
    mesh(g, new T.SphereGeometry(r + 0.0015, 18, 12), a.pivot, [0, 0, s * h]);
  }
  // Narrow stripe on the bogie gives a visual articulation reference.
  if (!long) mesh(g, cyl(r * 1.012, 0.026), a.amber, [0, 0, 0]);
}

function hull(g: T.Group, a: FinishSet, s: V3) {
  const [x, y, z] = s;
  mesh(g, box(x * 2, y * 2, 2 * z - 0.008, 0.019), a.panel);
  mesh(g, box(x * 2 - 0.008, y * 2 - 0.008, 0.017, 0.007), a.plate, [
    0,
    0,
    z - 0.008,
  ]);
  mesh(g, box(x * 2 - 0.025, y * 2 - 0.02, 0.032, 0.006), a.void, [
    0,
    0,
    -z + 0.016,
  ]);
  for (const sign of [-1, 1]) {
    mesh(g, box(0.624, 0.012, 0.065, 0.003), a.amber, [
      0,
      sign * (y - 0.003),
      0.012,
    ]);
    for (let i = -3; i <= 3; i++) {
      mesh(g, cyl(0.005, 0.004, 6), a.pivot, [
        i * 0.091,
        sign * (y - 0.027),
        z + 0.001,
      ]);
      mesh(g, box(0.042, 0.007, 0.002, 0.001), a.pivot, [
        sign * (x - 0.08),
        i * 0.017,
        0.075,
      ]);
    }
    for (const v of [-1, 1])
      mesh(g, box(0.05, 0.044, 0.125, 0.006), a.milled, [
        sign * (x - 0.022),
        v * (y - 0.019),
        0,
      ]);
    mesh(g, box(0.013, 0.4, 0.088, 0.006), a.void, [
      sign * (x - 0.005),
      0,
      0.001,
    ]);
    for (let i = -5; i <= 5; i++)
      mesh(g, box(0.012, 0.01, 0.062), a.pivot, [
        sign * (x - 0.003),
        i * 0.025,
        0,
      ]);
    for (const v of [-1, 1])
      mesh(g, box(0.014, 0.061, 0.016, 0.003), sign > 0 ? a.light : a.amber, [
        sign * x,
        v * 0.24,
        0.023,
      ]);
  }
  const face = decal("CU ROVER", "#fac55a", "#1c2529");
  for (const sign of [-1, 1]) {
    const tag = mesh(g, new T.PlaneGeometry(0.192, 0.048), face, [
      0.176,
      sign * (y + 0.004),
      0.012,
    ]);
    tag.rotation.set(Math.PI * 0.5, 0, sign > 0 ? Math.PI : 0, "ZYX");
  }
  for (const s of [-1, 1]) {
    // Mount extensions end at the left and right suspension supports.
    mesh(g, cyl(0.044, 0.087), a.pivot, [
      0,
      s * (y + 0.041),
      -0.01,
    ]).rotation.x = Math.PI / 2;
    mesh(g, cyl(0.054, 0.016), a.amber, [0, s * (y + 0.02), -0.01]).rotation.x =
      Math.PI / 2;
  }
}

function payload(g: T.Group, a: FinishSet, s: V3) {
  const [x, y, z] = s;
  mesh(g, box(2 * x, 2 * y, 2 * z, 0.011), a.amber);
  mesh(g, box(x * 2 + 0.001, 2 * y + 0.001, 0.011, 0.003), a.panel, [
    0,
    0,
    z - 0.026,
  ]);
  for (const v of [-1, 1]) {
    mesh(g, box(0.018, 2 * y + 0.004, 0.007, 0.002), a.pivot, [
      x * v * 0.7,
      0,
      z,
    ]);
    for (const b of [-1, 1])
      mesh(g, box(0.018, 0.011, z * 2), a.pivot, [x * v * 0.7, y * b, 0]);
  }
  mesh(
    g,
    new T.PlaneGeometry(0.111, 0.031),
    decal("CU / 27", "#f0ae36", "#1e262a"),
    [0, 0, z + 0.001],
  );
}

function terrain(g: T.Group, a: FinishSet, s: V3) {
  const [x, y, z] = s;
  mesh(g, box(x * 2, y * 2, z * 2, 0.002), a.terrain);
  mesh(g, box(x * 2 - 0.002, y * 2 - 0.002, 0.003), a.crown, [0, 0, z]);
  const top = new T.LineSegments(
    new T.EdgesGeometry(new T.BoxGeometry(x * 2, y * 2, z * 2)),
    new T.LineBasicMaterial({
      color: 0xf4ba7b,
      transparent: true,
      opacity: 0.68,
    }),
  );
  g.add(top);
  for (const sign of [-1, 1]) {
    mesh(g, box(0.004, 2 * y - 0.027, 0.019), a.rubber, [
      sign * x,
      0,
      z - 0.018,
    ]);
    for (
      let i = -Math.floor((y - 0.035) / 0.038);
      i <= Math.floor((y - 0.035) / 0.038);
      i++
    ) {
      mesh(g, box(0.004, 0.016, 0.021), a.crown, [
        sign * (x + 0.001),
        i * 0.038,
        z - 0.018,
      ]).rotation.x = 0.38;
    }
  }
}

function part(p: Shape, a: FinishSet) {
  const g = new T.Group();
  if (p.id.startsWith("tire_")) wheel(g, a, p);
  else if (p.id.startsWith("arm_")) link(g, a, p);
  else if (p.id === "hull") hull(g, a, p.size);
  else if (p.id === "payload") payload(g, a, p.size);
  else if (p.id.startsWith("patch_")) terrain(g, a, p.size);
  else throw Error("Unknown simulator part " + p.id);
  if (p.body >= 0) batch(g);
  g.name = p.id;
  g.position.set(...p.p);
  g.quaternion.set(...p.q).normalize();
  return g;
}

export class Mechanism {
  readonly group = new T.Group();
  readonly bodies: T.Group[];
  readonly parts = new Map<string, T.Group>();
  readonly shells = new Map<T.Group, T.Group>();
  private readonly q = new T.Quaternion();
  private ghosts = new Map<string, { wheel: T.Group; ghost: T.Group }>();
  constructor(
    readonly fixture: Fixture,
    finish: FinishSet,
  ) {
    this.bodies = fixture.names.map((name) => {
      const b = new T.Group();
      b.name = name;
      this.group.add(b);
      return b;
    });
    for (const p of fixture.parts) {
      const obj = part(p, finish);
      this.parts.set(p.id, obj);
      const owner = p.body < 0 ? this.group : this.bodies[p.body];
      owner.add(obj);
      const shell = new T.Group();
      const [x, y, z] = p.size;
      const shape =
        p.kind === "box"
          ? box(x * 2, y * 2, z * 2)
          : p.kind === "sphere"
            ? new T.SphereGeometry(x, 40, 28)
            : p.kind === "cylinder"
              ? cyl(x, 2 * y, 72)
              : new T.CapsuleGeometry(x, 2 * y, 10, 32).rotateX(Math.PI / 2);
      const surface = mesh(
        shell,
        shape,
        p.body < 0
          ? finish.crown
          : p.id.startsWith("tire")
            ? finish.pivot
            : p.id === "hull"
              ? finish.panel
              : p.id === "payload"
                ? finish.amber
                : finish.plate,
      );
      surface.position.set(...p.p);
      surface.quaternion.set(...p.q).normalize();
      if (p.kind === "sphere" || p.kind === "cylinder") {
        // The display axle joins the real hinge to the suspension. Its
        // orientation is local Y, shared by the wheel and its parent.
        const direction = p.id.endsWith("left") ? 1 : -1;
        const axle = new T.Group();
        mesh(axle, cyl(0.02, 0.105), finish.milled, [
          0,
          -direction * 0.0495,
          0,
        ]).rotation.x = Math.PI / 2;
        mesh(axle, cyl(0.034, 0.035), finish.pivot, [
          0,
          -direction * 0.091,
          0,
        ]).rotation.x = Math.PI / 2;
        owner.add(axle);
        this.shells.set(axle, shell);
        const ghost = new T.Group();
        const veil = mesh(
          ghost,
          shape,
          new T.MeshBasicMaterial({
            color: 0x9cb5c4,
            opacity: 0.1,
            transparent: true,
            depthWrite: false,
            side: T.DoubleSide,
          }),
        );
        veil.castShadow = false;
        veil.receiveShadow = false;
        const edges = new T.LineSegments(
          new T.EdgesGeometry(shape, 20),
          new T.LineBasicMaterial({
            color: 0xcadee2,
            opacity: 0.45,
            transparent: true,
            depthWrite: false,
          }),
        );
        ghost.add(edges);
        ghost.visible = false;
        this.group.add(ghost);
        this.ghosts.set(p.id, { wheel: owner, ghost });
      }
      owner.add(shell);
      this.shells.set(obj, shell);
      shell.visible = false;
    }
  }
  exact(on: boolean) {
    for (const [detail, shell] of this.shells) {
      detail.visible = !on;
      shell.visible = on;
    }
  }
  cutaway(id?: string) {
    for (const [name, { wheel, ghost }] of this.ghosts) {
      wheel.visible = id !== name;
      ghost.visible = !wheel.visible;
    }
  }
  display(run: Pick<Run, "poses">, i: number, f: number) {
    const p = run.poses[i],
      b = run.poses[Math.min(i + 1, run.poses.length - 1)];
    for (let j = 0; j < this.bodies.length; j++) {
      const obj = this.bodies[j],
        k = j * 7;
      obj.position.set(
        p[k] + f * (b[k] - p[k]),
        p[k + 1] + f * (b[k + 1] - p[k + 1]),
        p[k + 2] + f * (b[k + 2] - p[k + 2]),
      );
      obj.quaternion
        .fromArray(p, k + 3)
        .normalize()
        .slerp(this.q.fromArray(b, k + 3).normalize(), f);
    }
    for (const { wheel, ghost } of this.ghosts.values()) {
      if (!ghost.visible) continue;
      ghost.position.copy(wheel.position);
      ghost.quaternion.copy(wheel.quaternion);
      const geom = wheel.children[0];
      ghost.position.add(
        geom.position.clone().applyQuaternion(wheel.quaternion),
      );
      ghost.quaternion.multiply(geom.quaternion);
    }
  }
}

function panel(post: Post): Finish {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d")!;
  for (const [i, v] of post.cells.entries()) {
    ctx.fillStyle = v ? "#fff" : "#101113";
    ctx.fillRect((i % 8) * 32, Math.floor(i / 8) * 32, 32, 32);
  }
  const t = new T.CanvasTexture(c);
  t.colorSpace = T.SRGBColorSpace;
  t.anisotropy = 8;
  return new T.MeshStandardMaterial({ map: t, roughness: 0.92 });
}

export function target(post: Post, a: FinishSet) {
  const g = new T.Group();
  const h = post.height_m,
    r = post.face_m / (2 * Math.sqrt(3));
  mesh(g, cyl(0.018, h), a.milled, [0, 0, h / 2]);
  mesh(g, cyl(0.109, 0.022), a.pivot, [0, 0, 0.011]);
  for (const v of [0.05, 0.19, h - 0.13, h + 0.1])
    mesh(g, cyl(0.026, 0.033), a.amber, [0, 0, v]);
  const white = panel(post);
  for (let i = 0; i < 3; i++) {
    const yaw = post.yaw + (i * Math.PI * 2) / 3,
      n = new T.Vector3(Math.cos(yaw), Math.sin(yaw), 0);
    const tile = mesh(g, new T.PlaneGeometry(post.face_m, post.face_m), white, [
      r * n.x,
      r * n.y,
      h,
    ]);
    tile.quaternion.setFromRotationMatrix(
      new T.Matrix4().makeBasis(new T.Vector3(-n.y, n.x, 0), zAxis, n),
    );
    for (const sign of [-1, 1]) {
      const trim = mesh(g, box(0.007, post.face_m + 0.004, 0.009), a.amber, [
        r * n.x,
        r * n.y,
        h + sign * (post.face_m / 2 + 0.004),
      ]);
      trim.rotation.z = yaw;
    }
  }
  g.position.set(post.east, post.north, 0);
  return g;
}

export function dispose(group: T.Object3D) {
  const materials = new Set<T.Material>();
  group.traverse((obj) => {
    if (
      obj instanceof T.Mesh ||
      obj instanceof T.Line ||
      obj instanceof T.Sprite
    ) {
      obj.geometry?.dispose();
      for (const m of Array.isArray(obj.material)
        ? obj.material
        : [obj.material])
        materials.add(m);
    }
  });
  for (const m of materials) {
    if ("map" in m && m.map instanceof T.Texture) m.map.dispose();
    m.dispose();
  }
}

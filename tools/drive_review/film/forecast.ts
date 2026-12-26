// Render the planning geometry in the parked observation frame. The clock
// advances along path stations here, independently of the physical run.
import * as T from "three";
import type { V3 } from "../src/model";
import type { Road } from "./data";
import { mix, mm, smooth } from "./data";
import {
  Lens,
  arc,
  caption,
  gold,
  ice,
  ink,
  line,
  paper,
  progress,
  tag,
  text,
} from "./frame";
import type { Ctx } from "./frame";

function border(parent: T.Object3D, geometry: T.BufferGeometry, color: string) {
  const frame = new T.LineSegments(
    new T.EdgesGeometry(geometry),
    new T.LineBasicMaterial({ color, toneMapped: false }),
  );
  parent.add(frame);
}
function project(point: V3, x: number, y: number, z: number) {
  const a = point[2];
  return new T.Vector3(
    point[0] + Math.cos(a) * x - Math.sin(a) * y,
    point[1] + Math.sin(a) * x + Math.cos(a) * y,
    z,
  );
}
function ribbon(
  poses: V3[],
  x: number,
  y: number,
  halfWidth: number,
  color: string,
  opacity: number,
) {
  const positions: number[] = [],
    faces: number[] = [];
  for (const [i, p] of poses.entries()) {
    positions.push(
      ...project(p, x, y - halfWidth, 0.004).toArray(),
      ...project(p, x, y + halfWidth, 0.004).toArray(),
    );
    const a = 2 * i;
    if (i) faces.push(a - 2, a - 1, a, a - 1, a + 1, a);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
  geometry.setIndex(faces);
  return new T.Mesh(
    geometry,
    new T.MeshBasicMaterial({
      color,
      transparent: true,
      opacity,
      depthWrite: false,
      side: T.DoubleSide,
      toneMapped: false,
    }),
  );
}
export class Forecast {
  readonly scene = new T.Scene();
  readonly model = new T.Group();
  private tracks: T.Mesh[] = [];
  constructor(
    private lens: Lens,
    private d: Road,
  ) {
    const scene = this.scene;
    const data = d.survey.envelope!;
    const rig = data.rig,
      poses = d.survey.forecast!;
    lens.studio(scene, [1.5, 0, 0.07], 3.25, false);
    scene.background = new T.Color(0x0d1a21);
    scene.fog = new T.FogExp2(0x0d1a21, 0.101);
    const plane = new T.Mesh(
      new T.PlaneGeometry(80, 80),
      new T.MeshStandardMaterial({ color: 0x142a34, roughness: 0.85 }),
    );
    plane.receiveShadow = true;
    plane.position.z = -0.001;
    const grid = new T.GridHelper(16, 160, 0x617074, 0x334349);
    grid.rotation.x = Math.PI * 0.5;
    grid.material.opacity = 0.47;
    grid.material.transparent = true;
    scene.add(plane, grid, this.model);
    const metal = new T.MeshStandardMaterial({
      color: 0x77f9e4,
      metalness: 0.3,
      roughness: 0.37,
      emissive: 0x103a3a,
    });
    for (const points of rig.shafts) {
      const a = new T.Vector3().fromArray(points),
        b = new T.Vector3().fromArray(points, 3);
      const shaft = new T.Mesh(
        new T.CapsuleGeometry(rig.radius, a.distanceTo(b), 10, 26),
        metal,
      );
      shaft.position.addVectors(a, b).multiplyScalar(0.5);
      shaft.quaternion.setFromUnitVectors(
        new T.Vector3(0, 1, 0),
        b.sub(a).normalize(),
      );
      shaft.castShadow = true;
      this.model.add(shaft);
    }
    for (const [x, y] of rig.hubs) {
      const geom = new T.BoxGeometry(
        2 * rig.halfLength,
        2 * rig.halfWidth,
        0.003,
      );
      const footprint = new T.Mesh(
        geom,
        new T.MeshBasicMaterial({
          color: 0xbcd4ff,
          transparent: true,
          opacity: 0.94,
          toneMapped: false,
        }),
      );
      footprint.position.set(x, y, 0.008);
      border(footprint, geom, paper);
      this.model.add(footprint);
      const t = ribbon(poses, x, y, rig.halfWidth, "#85bfff", 0.19);
      this.tracks.push(t);
      scene.add(t);
    }
    scene.add(ribbon(poses, 0, 0, 0.007, ice, 0.64));
    for (const [x0, y0, x1, y1, h] of d.survey.boxes) {
      const shape = new T.BoxGeometry(x1 - x0, y1 - y0, h);
      const fixture = new T.Mesh(
        shape,
        new T.MeshStandardMaterial({
          color: 0xee983a,
          metalness: 0.18,
          roughness: 0.37,
        }),
      );
      fixture.position.set(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * h);
      fixture.castShadow = true;
      fixture.receiveShadow = true;
      border(fixture, shape, gold);
      scene.add(fixture);
    }
  }
  draw(c: Ctx, t: number) {
    const d = this.d.survey,
      data = d.envelope!,
      p = d.forecast!;
    const s = (p.length - 1) * mix(0.085, 0.97, smooth(progress(t, 0, 6100)));
    const index = Math.floor(s);
    const a = p[index],
      b = p[Math.min(p.length - 1, index + 1)];
    const [x, y, h] = a.map((q, k) => mix(q, b[k], s - index));
    this.model.position.set(x, y, 0);
    this.model.rotation.z = h;
    for (const trail of this.tracks) trail.geometry.setDrawRange(0, index * 6);
    const u = smooth(progress(t, 0, 6100));
    const at: V3 = [mix(1.51, x, 0.46), mix(0.01, y, 0.4), 0.095];
    const k = smooth(progress(t, 950, 2830)) - smooth(progress(t, 3540, 5780));
    this.lens.look(
      at,
      arc(at, -1.94 + u * 0.97, 1.24 - 0.85 * k, 4.18 - 1.8 * k),
      37,
      [0.025, -0.07],
    );
    this.lens.draw(this.scene, c, 1.01);
    c.fillStyle = ink + "d8";
    c.fillRect(86, 143, 458, 127);
    line(c, [114, 179], [180, 179], ice, 7);
    tag(c, "Suspension links", 202, 187, paper, "left", 19);
    line(c, [114, 228], [180, 228], "#bcd4ff", 10);
    tag(c, "Tire footprints", 202, 236, paper, "left", 19);
    if (t > 3850) {
      c.fillStyle = ink + "d8";
      c.fillRect(1402, 143, 431, 127);
      tag(c, "Minimum planned gap", 1432, 188, paper, "left", 19);
      text(c, mm(data.smallest, 1), 1430, 244, 44, { color: gold });
    }
    caption(
      c,
      t < 3270
        ? "Can the wheels straddle the step?"
        : "The plan leaves room for the links.",
      t < 3270
        ? "The center line crosses the step. The tires pass on either side."
        : "This clearance estimate assumes fixed suspension geometry. The drive will test it.",
      "Forecast   /   " +
        p.length +
        " positions   /   " +
        mm(data.required) +
        " required",
      ice,
    );
  }
}

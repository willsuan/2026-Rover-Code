import * as T from "three";
import { Ghost } from "./compare";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { dispose, FinishSet, Mechanism, target } from "./mechanism";
import { atContact, clamp, sampleMs, tick } from "./model";
import type { Course, Run, View, Vec } from "./model";

export interface Renderer {
  load(c: Course, r: Run): void;
  frame(ms: number): void;
  preset(name: View): void;
  resize(): void;
  exact(enabled: boolean): void;
  layers(enabled: boolean): void;
  compare(run: Run | null): void;
  destroy(): void;
}

function floor() {
  const paper = document.createElement("canvas");
  paper.width = paper.height = 1024;
  const c = paper.getContext("2d")!;
  c.fillStyle = "#424b52";
  c.fillRect(0, 0, 1024, 1024);
  let state = 911;
  function random() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  }
  // A subtle, seeded grain stops the surface looking glossy at a low angle.
  const pixels = c.getImageData(0, 0, 1024, 1024);
  const data = pixels.data;
  for (let i = 0; i < data.length; i += 4) {
    const d = (random() - 0.5) * 12;
    data[i] += d;
    data[i + 1] += d;
    data[i + 2] += d;
  }
  c.putImageData(pixels, 0, 0);
  for (let i = 0; i <= 16; i++) {
    const p = 64 * i;
    c.lineWidth = i % 4 === 0 ? 1.8 : 1;
    c.strokeStyle =
      i % 4 === 0 ? "rgba(185,206,211,.25)" : "rgba(182,202,212,.125)";
    c.beginPath();
    c.moveTo(p, 0);
    c.lineTo(p, 1024);
    c.moveTo(0, p);
    c.lineTo(1024, p);
    c.stroke();
  }
  c.fillStyle = "rgba(224,234,237,.48)";
  for (let x = 0; x <= 1024; x += 256)
    for (let y = 0; y <= 1024; y += 256) {
      c.fillRect(x - 6, y - 1, 12, 2);
      c.fillRect(x - 1, y - 6, 2, 12);
    }
  const texture = new T.CanvasTexture(paper);
  texture.colorSpace = T.SRGBColorSpace;
  texture.wrapS = texture.wrapT = T.RepeatWrapping;
  texture.repeat.set(25, 25);
  texture.anisotropy = 8;
  const plane = new T.Mesh(
    new T.PlaneGeometry(100, 100),
    new T.MeshStandardMaterial({
      map: texture,
      roughness: 0.94,
      metalness: 0.04,
    }),
  );
  plane.receiveShadow = true;
  return plane;
}

function track(points: Vec[], w: number, color: number, dash = false) {
  const vertices: number[] = [];
  const lengths: number[] = [0];
  let d = 0;
  for (let i = 0; i < points.length; i++) {
    const [x, y] = points[i];
    const a = points[Math.max(0, i - 1)],
      b = points[Math.min(points.length - 1, i + 1)];
    const dx = b[0] - a[0],
      dy = b[1] - a[1];
    const n = Math.max(Math.hypot(dx, dy), 1e-8);
    const u = (dy / n) * w * 0.5,
      v = (-dx / n) * w * 0.5;
    vertices.push(x - u, y - v, 0, x + u, y + v, 0);
    if (i > 0) {
      d += Math.hypot(x - a[0], y - a[1]);
      lengths.push(d);
    }
  }
  const indices: number[] = [];
  for (let i = 0; i < points.length - 1; i++) {
    const j = 2 * i;
    if (dash && ((lengths[i] + lengths[i + 1]) * 0.5) % 0.16 > 0.092) continue;
    indices.push(j, j + 1, j + 2, j + 1, j + 2, j + 3);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
  geometry.setIndex(indices);
  const line = new T.Mesh(
    geometry,
    new T.MeshBasicMaterial({
      color,
      side: T.DoubleSide,
      transparent: true,
      opacity: dash ? 0.78 : 0.95,
      depthWrite: false,
    }),
  );
  line.position.z = dash ? 0.0035 : 0.005;
  line.renderOrder = dash ? 1 : 2;
  return line;
}

function ring(radius: number, width: number, color: number) {
  const g = new T.RingGeometry(radius - width, radius, 64);
  const m = new T.MeshBasicMaterial({
    color,
    side: T.DoubleSide,
    transparent: true,
    opacity: 0.94,
  });
  return new T.Mesh(g, m);
}

function marks(run: Run) {
  const group = new T.Group();
  const goal = run.route.at(-1)!;
  const start = run.route[0];
  for (const [x, y] of [goal, start]) {
    const r = ring(0.072, 0.011, 0xd2dfde);
    r.position.set(x, y, 0.006);
    group.add(r);
  }
  const path: Vec[] = [];
  // Subdivide the display route at a fixed spacing to keep the dash length
  // independent of the controller's speed.
  const points = run.route.map(([x, y]) => new T.Vector3(x, y, 0));
  let d = 0;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1],
      b = points[i],
      n = a.distanceTo(b);
    while (d < n) {
      const p = a.clone().lerp(b, d / n);
      path.push([p.x, p.y]);
      d += 0.012;
    }
    d -= n;
  }
  path.push(goal);
  const trail = track(
    run.poses.map((v) => [v[0], v[1]]),
    0.023,
    0xfac053,
  );
  group.add(track(path, 0.014, 0xd8e2de, true), trail);
  return { group, trail };
}

function beacon() {
  const marker = new T.Group();
  const ball = new T.Mesh(
    new T.SphereGeometry(0.024, 14, 12),
    new T.MeshBasicMaterial({ color: 0xff6946, depthTest: false }),
  );
  const halo = ring(0.066, 0.006, 0xff835d);
  halo.material.depthTest = false;
  const stem = new T.Mesh(
    new T.CylinderGeometry(0.0025, 0.0025, 0.28, 10).rotateX(Math.PI / 2),
    new T.MeshBasicMaterial({ color: 0xff896c, depthTest: false }),
  );
  stem.position.z = 0.14;
  ball.renderOrder = 10;
  stem.renderOrder = 10;
  halo.renderOrder = 12;
  marker.add(ball, halo, stem);
  marker.visible = false;
  return { marker, halo };
}

export class Studio implements Renderer {
  private readonly renderer: T.WebGLRenderer;
  private readonly world = new T.Scene();
  private readonly camera = new T.PerspectiveCamera(37, 1, 0.028, 110);
  private readonly controls: OrbitControls;
  private readonly hit = beacon();
  private rig!: Mechanism;
  private ghost!: Ghost;
  private rival: Run | null = null;
  private terrain = new T.Group();
  private trails!: ReturnType<typeof marks>;
  private data!: Course;
  private run!: Run;
  private readonly anchor = new T.Vector3();
  private view: View = "orbit";
  private cursor = 0;
  private scheduled = 0;
  private solid = false;
  private showPath = true;
  private framing = 1;
  private valid = false;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    gl: WebGL2RenderingContext,
    private readonly free: () => void,
  ) {
    this.renderer = new T.WebGLRenderer({
      canvas,
      context: gl,
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    const r = this.renderer;
    r.shadowMap.enabled = true;
    r.shadowMap.type = T.PCFSoftShadowMap;
    r.outputColorSpace = T.SRGBColorSpace;
    r.toneMapping = T.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.02;
    this.world.background = new T.Color(0x212a30);
    this.world.fog = new T.FogExp2(0x27313a, 0.049);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 0.49;
    this.controls.maxDistance = 10.8;
    this.controls.screenSpacePanning = true;
    this.controls.addEventListener("change", () => this.invalidate());
    this.controls.addEventListener("start", () => {
      if (this.view !== "orbit") {
        this.view = "orbit";
        this.rig.cutaway();
        this.free();
      }
    });
    const key = new T.DirectionalLight(0xffebd0, 3.5);
    key.position.set(-1, -4, 7);
    key.target.position.set(1.9, 0, 0.2);
    key.castShadow = true;
    Object.assign(key.shadow.camera, {
      left: -3.4,
      right: 3.4,
      top: 3.4,
      bottom: -3.4,
      near: 1,
      far: 17,
    });
    key.shadow.mapSize.set(1536, 1536);
    key.shadow.bias = -0.00022;
    key.shadow.normalBias = 0.0023;
    key.shadow.radius = 2.2;
    const rim = new T.DirectionalLight(0xcee7ff, 2.2);
    rim.position.set(2.5, 5.2, 3.8);
    const fill = new T.HemisphereLight(0xe9f4ff, 0x96928e, 1.45);
    fill.position.set(0, 0, 1);
    this.world.add(
      key.target,
      key,
      rim,
      fill,
      floor(),
      this.hit.marker,
      this.terrain,
    );
  }
  private invalidate() {
    if (!this.scheduled)
      this.scheduled = requestAnimationFrame(() => {
        this.scheduled = 0;
        this.paint();
      });
  }
  private paint() {
    if (!this.valid) return;
    this.hit.halo.quaternion.copy(this.camera.quaternion);
    this.renderer.render(this.world, this.camera);
  }
  private aim(
    x: number,
    y: number,
    z: number,
    dx: number,
    dy: number,
    dz: number,
  ) {
    this.controls.target.set(x, y, z);
    this.camera.position.set(x + dx, y + dy, z + dz);
    this.controls.update();
  }
  private follow() {
    const b = this.rig.bodies[0],
      p = b.position;
    this.anchor.set(1, 0, 0).applyQuaternion(b.quaternion).setZ(0).normalize();
    const { x, y } = this.anchor;
    if (this.view === "link") {
      const id = this.run.contact.geometry ?? "arm_wheel_front_right";
      this.rig.parts.get(id)?.getWorldPosition(this.anchor);
      const sign = id.endsWith("left") ? 1 : -1;
      this.aim(
        this.anchor.x,
        this.anchor.y,
        Math.max(0.14, this.anchor.z),
        -0.42 * x - sign * 1.18 * y,
        -0.42 * y + sign * 1.18 * x,
        0.54,
      );
    } else if (this.view === "follow") {
      this.aim(
        p.x + 0.22 * x,
        p.y + 0.22 * y,
        p.z - 0.04,
        (-1.68 * x + 1.19 * y) * this.framing,
        (-1.68 * y - 1.19 * x) * this.framing,
        1.14 * this.framing,
      );
    }
  }
  load(c: Course, r: Run) {
    const changed = this.data !== c;
    if (changed) {
      this.world.remove(this.terrain);
      dispose(this.terrain);
      this.terrain = new T.Group();
      this.world.add(this.terrain);
      const finish = new FinishSet();
      this.rig = new Mechanism(c.fixture, finish);
      this.rig.exact(this.solid);
      this.ghost = new Ghost(c.fixture);
      this.terrain.add(this.ghost.group);
      this.terrain.add(this.rig.group);
      if (c.post) this.terrain.add(target(c.post, finish));
      this.data = c;
    }
    if (this.trails) {
      this.world.remove(this.trails.group);
      dispose(this.trails.group);
    }
    this.run = r;
    this.rival = null;
    this.ghost.group.visible = false;
    this.trails = marks(r);
    this.trails.group.visible = this.showPath;
    this.world.add(this.trails.group);
    this.valid = true;
    this.frame(this.cursor);
    if (changed) this.preset(this.view);
  }
  frame(ms: number) {
    this.cursor = clamp(ms, 0, this.run.duration);
    const i = tick(this.cursor),
      f = this.cursor / sampleMs - i;
    this.rig.cutaway(this.view === "link" ? this.wheel() : undefined);
    this.rig.display(this.run, i, f);
    if (this.rival) this.ghost.update(this.rival, this.cursor);
    this.trails.trail.geometry.setDrawRange(0, 6 * i);
    const hit = atContact(this.run, ms);
    const first = this.run.impacts[0];
    const focus = hit ?? (first && ms >= first.ms ? first : undefined);
    this.hit.marker.visible = !!focus;
    if (focus) {
      this.hit.marker.position.set(...focus.point);
      this.hit.marker.scale.setScalar(hit ? 1 : 0.68);
    }
    this.follow();
    this.invalidate();
  }
  private wheel() {
    return (this.run.contact.geometry ?? "arm_wheel_front_right").replace(
      "arm_",
      "tire_",
    );
  }
  preset(view: View) {
    this.view = view;
    this.rig.cutaway(view === "link" ? this.wheel() : undefined);
    if (view === "link")
      this.rig.display(
        this.run,
        tick(this.cursor),
        this.cursor / sampleMs - tick(this.cursor),
      );
    const offset = this.data.post?.north ?? 0;
    const s = this.framing;
    const center = this.data.post ? 1.86 : 1.34;
    if (view === "orbit") {
      const k = (this.data.post ? 1 : 0.81) * s;
      if (this.data.index === 88)
        this.aim(1.86, -0.63, 0.63, -2.0 * k, -3.82 * k, 1.75 * k);
      else
        this.aim(center, offset * 0.65, 0.31, -1.52 * k, -3.57 * k, 2.16 * k);
    } else if (view === "overhead") {
      this.aim(
        center + 0.12,
        offset * 0.5,
        0.17,
        0,
        -0.003,
        (this.data.post ? 4.92 : 3.95) * s,
      );
    } else this.follow();
    this.invalidate();
  }
  exact(enabled: boolean) {
    this.solid = enabled;
    this.rig.exact(enabled);
    this.invalidate();
  }
  compare(run: Run | null) {
    this.rival = run;
    if (run) this.ghost.update(run, this.cursor);
    else this.ghost.group.visible = false;
    this.invalidate();
  }
  layers(enabled: boolean) {
    this.showPath = enabled;
    this.trails.group.visible = enabled;
    this.invalidate();
  }
  resize() {
    const w = this.canvas.clientWidth,
      h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setPixelRatio(
      Math.min(window.devicePixelRatio || 1, 1.8, Math.sqrt(2450000 / (w * h))),
    );
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.framing = clamp(1.65 / this.camera.aspect, 1, 2.24);
    if (this.valid) this.preset(this.view);
    this.invalidate();
  }
  destroy() {
    cancelAnimationFrame(this.scheduled);
    this.controls.dispose();
    dispose(this.world);
    this.renderer.dispose();
  }
}

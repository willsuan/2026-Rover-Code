/** Orthographic replay for headless or non-WebGL displays. */
import * as T from "three";
import { atContact, tick } from "./model";
import type { Course, Run, Shape, Vec } from "./model";
import type { Renderer } from "./stage";

export class Plan implements Renderer {
  private readonly ctx: CanvasRenderingContext2D;
  private time = 0;
  private c!: Course;
  private r!: Run;
  private paths = true;
  private rival: Run | null = null;
  constructor(private canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw Error("Canvas is unavailable");
    this.ctx = ctx;
  }
  load(c: Course, r: Run) {
    this.c = c;
    this.r = r;
    this.frame(this.time);
  }
  preset() {}
  exact() {}
  compare(run: Run | null) {
    this.rival = run;
    this.draw();
  }
  layers(on: boolean) {
    this.paths = on;
    this.draw();
  }
  destroy() {}
  resize() {
    const q = Math.min(2, devicePixelRatio || 1);
    this.canvas.width = Math.round(this.canvas.clientWidth * q);
    this.canvas.height = Math.round(this.canvas.clientHeight * q);
    this.draw();
  }
  frame(ms: number) {
    this.time = ms;
    this.draw();
  }
  private place(g: Shape, row: number[]) {
    const rot = new T.Quaternion(...g.q);
    const pos = new T.Vector3(...g.p);
    if (g.body >= 0) {
      const i = g.body * 7;
      const q = new T.Quaternion().fromArray(row, i + 3).normalize();
      pos.applyQuaternion(q).add(new T.Vector3().fromArray(row, i));
      rot.premultiply(q);
    }
    const normal = new T.Vector3(0, 0, 1).applyQuaternion(rot);
    const axis = new T.Vector3(1, 0, 0).applyQuaternion(rot);
    const k = this.ctx,
      [x, y] = g.size;
    k.save();
    k.translate(pos.x, pos.y);
    k.lineWidth = 0.008;
    k.strokeStyle = "#111c22";
    k.fillStyle = "#dddace";
    if (g.kind === "capsule") {
      k.lineWidth = 2 * x;
      k.lineCap = "round";
      k.strokeStyle = g.id.includes("rear") ? "#ebac4b" : "#c9d3d8";
      k.beginPath();
      k.moveTo(-y * normal.x, -y * normal.y);
      k.lineTo(y * normal.x, y * normal.y);
      k.stroke();
    } else if (g.kind === "sphere" || g.kind === "cylinder") {
      k.rotate(Math.atan2(normal.y, normal.x) - Math.PI * 0.5);
      k.fillStyle = "#1a232b";
      k.strokeStyle = "#99a5a8";
      k.beginPath();
      if (g.kind === "sphere") k.arc(0, 0, x, 0, 2 * Math.PI);
      else k.rect(-x, -y, 2 * x, 2 * y);
      k.fill();
      k.stroke();
    } else {
      k.rotate(Math.atan2(axis.y, axis.x));
      k.fillStyle =
        g.body < 0 ? "#93694d" : g.id === "hull" ? "#b7c4c4" : "#ebb85a";
      if (g.body < 0) k.strokeStyle = "#ffc984";
      k.fillRect(-x, -y, x * 2, y * 2);
      k.strokeRect(-x, -y, x * 2, y * 2);
    }
    k.restore();
  }
  private line(xy: Vec[], color: string, dashed = false) {
    const k = this.ctx;
    k.strokeStyle = color;
    k.lineWidth = 0.016;
    k.setLineDash(dashed ? [0.07, 0.055] : []);
    k.beginPath();
    for (const [x, y] of xy) k.lineTo(x, y);
    k.stroke();
    k.setLineDash([]);
  }
  private draw() {
    if (!this.c) return;
    const w = this.canvas.width,
      h = this.canvas.height,
      k = this.ctx;
    const s = Math.min(w / 5.85, h / 3.85);
    const i = tick(this.time);
    k.save();
    k.fillStyle = "#29333b";
    k.fillRect(0, 0, w, h);
    k.translate(w * 0.5 - (this.c.post ? 1.81 : 1.24) * s, h * 0.5);
    k.scale(s, -s);
    k.lineWidth = 0.003;
    for (let n = -60; n <= 60; n++) {
      k.strokeStyle = n % 4 === 0 ? "#545f65" : "#39454e";
      k.beginPath();
      k.moveTo(n / 4, -15);
      k.lineTo(n / 4, 15);
      k.moveTo(-15, n / 4);
      k.lineTo(15, n / 4);
      k.stroke();
    }
    const row = this.r.poses[i];
    for (const p of this.c.fixture.parts) if (p.body < 0) this.place(p, row);
    if (this.paths) {
      this.line(this.r.route, "#cddad9", true);
      this.line(
        this.r.poses.slice(0, i + 1).map((x) => [x[0], x[1]]),
        "#ffbf49",
      );
    }
    const target = this.c.post;
    if (target) {
      k.fillStyle = "#fbdf93";
      k.beginPath();
      for (let j = 0; j < 3; j++) {
        const t = target.yaw + Math.PI / 3 + (j * 2 * Math.PI) / 3;
        const r = target.face_m / Math.sqrt(3);
        k.lineTo(target.east + r * Math.cos(t), target.north + r * Math.sin(t));
      }
      k.fill();
    }
    const parts = this.c.fixture.parts;
    for (const p of parts)
      if (p.body >= 0 && p.kind !== "box") this.place(p, row);
    for (const p of parts)
      if (p.body >= 0 && p.kind === "box") this.place(p, row);
    if (this.rival) {
      const q = this.rival.poses[i],
        yaw = this.rival.motion[i][5];
      k.save();
      k.translate(q[0], q[1]);
      k.rotate(yaw);
      k.lineWidth = 0.015;
      k.strokeStyle = "#7bf0eb";
      k.strokeRect(-0.35, -0.3, 0.7, 0.6);
      k.restore();
      for (const t of parts.filter((g) => g.id.startsWith("tire_"))) {
        const b = t.body * 7;
        k.save();
        k.translate(q[b], q[b + 1]);
        k.rotate(yaw);
        k.lineWidth = 0.013;
        k.strokeStyle = "#7bf0eb";
        if (t.kind === "sphere") {
          k.beginPath();
          k.arc(0, 0, t.size[0], 0, 2 * Math.PI);
          k.stroke();
        } else
          k.strokeRect(-t.size[0], -t.size[1], 2 * t.size[0], 2 * t.size[1]);
        k.restore();
      }
    }
    const p = atContact(this.r, this.time) ?? this.r.impacts[0];
    if (p && this.time >= p.ms) {
      k.fillStyle = "#fa7759";
      k.beginPath();
      k.arc(p.point[0], p.point[1], 0.052, 0, 2 * Math.PI);
      k.fill();
    }
    k.restore();
  }
}

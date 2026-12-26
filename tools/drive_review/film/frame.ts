import * as T from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import type { V3 } from "../src/model";
import { Media, clamp } from "./data";

export const W = 1920,
  H = 1080;
export const paper = "#fbfbf3",
  gold = "#ffcb53",
  warn = "#ff7750",
  ice = "#77ece0";
export const ink = "#0b1014";
export type Ctx = CanvasRenderingContext2D;
export type Point = [number, number];

export function rng(seed: number) {
  let state = seed | 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}
export function text(
  c: Ctx,
  label: string,
  x: number,
  y: number,
  size: number,
  options: {
    color?: string;
    weight?: number;
    align?: CanvasTextAlign;
    track?: number;
    mono?: boolean;
    max?: number;
  } = {},
) {
  c.save();
  c.fillStyle = options.color ?? paper;
  c.font = `${options.weight ?? 600} ${size}px ${options.mono ? '"SF Mono", Menlo, Consolas, monospace' : '"Helvetica Neue", Helvetica, Arial, sans-serif'}`;
  c.textAlign = options.align ?? "left";
  c.textBaseline = "alphabetic";
  c.letterSpacing = (options.track ?? (size > 42 ? -size * 0.035 : 0)) + "px";
  c.fillText(label, x, y, options.max ?? W);
  c.restore();
}
export function tag(
  c: Ctx,
  label: string,
  x: number,
  y: number,
  color = gold,
  align: CanvasTextAlign = "left",
  size = 22,
) {
  text(c, label.toUpperCase(), x, y, size, {
    color,
    align,
    track: 1.8,
    weight: 600,
    mono: true,
  });
}
export function line(c: Ctx, a: Point, b: Point, color: string, width = 2) {
  c.save();
  c.strokeStyle = color;
  c.lineWidth = width;
  c.beginPath();
  c.moveTo(...a);
  c.lineTo(...b);
  c.stroke();
  c.restore();
}
export function dot(
  c: Ctx,
  x: number,
  y: number,
  r: number,
  color = gold,
  outline = 0,
) {
  c.save();
  c.fillStyle = color;
  c.strokeStyle = color;
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  if (outline) {
    c.lineWidth = outline;
    c.stroke();
  } else c.fill();
  c.restore();
}
export function wash(c: Ctx, a: Point, b: Point, start: string, end: string) {
  const g = c.createLinearGradient(...a, ...b);
  g.addColorStop(0, start);
  g.addColorStop(1, end);
  c.fillStyle = g;
  c.fillRect(0, 0, W, H);
}
export function caption(
  c: Ctx,
  heading: string,
  detail: string,
  kicker = "",
  accent = gold,
) {
  wash(c, [0, H], [0, 635], "rgba(6,11,15,.92)", "rgba(6,11,15,0)");
  if (kicker) tag(c, kicker, 86, 844, accent);
  text(c, heading, 84, 921, 60, { weight: 650, max: 1500 });
  text(c, detail, 86, 980, 32, { color: "#e3e7e3", weight: 400, max: 1660 });
}
export function focus(
  c: Ctx,
  point: Point,
  where: Point,
  label: string,
  desc: string,
  accent = warn,
) {
  const [x, y] = point,
    [a, b] = where;
  const right = a > x;
  line(c, [x, y], [a + (right ? -24 : 24), b - 16], accent, 2);
  dot(c, x, y, 32, accent, 2.5);
  dot(c, x, y, 7, accent);
  const left = right ? a : a - 405;
  c.fillStyle = "rgba(10,15,19,.92)";
  c.fillRect(left, b - 75, 405, 114);
  c.fillStyle = accent;
  c.fillRect(left, b - 75, 5, 114);
  text(c, label, left + 22, b - 26, 37, { max: 368 });
  tag(c, desc, left + 23, b + 13, accent, "left", 19);
}
export function badge(c: Ctx, name: string, date: string, rate: string) {
  wash(c, [0, 0], [0, 192], "rgba(6,10,14,.78)", "rgba(6,10,14,0)");
  const x = 85,
    y = 63;
  for (let i = 0; i < 3; i++) dot(c, x + 3 + i * 23, y + 18, 6, gold);
  line(c, [x + 4, y + 7], [x + 25, y - 12], gold, 4);
  line(c, [x + 25, y - 12], [x + 47, y + 7], gold, 4);
  line(c, [x + 25, y - 12], [x + 25, y + 7], gold, 4);
  line(c, [x + 40, y - 21], [x + 27, y - 21], gold, 4);
  text(c, "CU ROVER", x + 74, y + 15, 31, { weight: 800, track: 3 });
  line(c, [x + 310, y - 14], [x + 310, y + 18], "#ffffff7f", 2);
  tag(c, name, x + 339, y + 12, paper);
  tag(c, "Simulation", W - 85, y + 12, gold, "right", 24);
  tag(c, date + "   /   " + rate, W - 325, y + 12, paper, "right", 20);
}
export function image(
  c: Ctx,
  media: Media,
  url: string,
  x: number,
  y: number,
  w: number,
  h: number,
) {
  c.save();
  c.imageSmoothingEnabled = false;
  c.drawImage(media.get(url), x, y, w, h);
  c.strokeStyle = "#fdfbf350";
  c.lineWidth = 1.5;
  c.strokeRect(x, y, w, h);
  c.restore();
}
export function observation(
  c: Ctx,
  media: Media,
  url: string,
  x: number,
  y: number,
  w: number,
  h: number,
  label: string,
) {
  c.fillStyle = "#070f14e6";
  c.fillRect(x - 10, y - 10, w + 20, h + 64);
  image(c, media, url, x, y, w, h);
  tag(c, label, x + 4, y + h + 34, paper, "left", 17);
}
export function vignette(c: Ctx) {
  const v = c.createRadialGradient(
    W * 0.53,
    H * 0.47,
    260,
    W * 0.51,
    H * 0.5,
    1240,
  );
  v.addColorStop(0, "rgba(8,10,10,0)");
  v.addColorStop(1, "rgba(3,8,13,.44)");
  c.fillStyle = v;
  c.fillRect(0, 0, W, H);
}

const v = new T.Vector3();
export class Lens {
  readonly renderer: T.WebGLRenderer;
  readonly camera = new T.PerspectiveCamera(32, W / H, 0.009, 190);
  readonly env: T.Texture;
  readonly pixels: HTMLCanvasElement;
  constructor(
    width: number,
    readonly high: boolean,
  ) {
    this.pixels = document.createElement("canvas");
    const gl = new T.WebGLRenderer({
      canvas: this.pixels,
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    this.renderer = gl;
    gl.setSize(width, Math.round((width * H) / W), false);
    gl.shadowMap.enabled = true;
    gl.shadowMap.type = T.PCFSoftShadowMap;
    gl.outputColorSpace = T.SRGBColorSpace;
    gl.toneMapping = T.ACESFilmicToneMapping;
    const gen = new T.PMREMGenerator(gl);
    const room = new RoomEnvironment();
    this.env = gen.fromScene(room, 0.05).texture;
    room.dispose();
    gen.dispose();
    this.camera.up.set(0, 0, 1);
  }
  look(at: V3, eye: V3, fov: number, offset: Point = [0, 0]) {
    const camera = this.camera;
    camera.position.set(...eye);
    camera.fov = fov;
    camera.setViewOffset(W, H, -W * offset[0], -H * offset[1], W, H);
    camera.lookAt(...at);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
  }
  project(xyz: V3): Point {
    v.set(...xyz).project(this.camera);
    return [((v.x + 1) * W) / 2, ((1 - v.y) * H) / 2];
  }
  draw(scene: T.Scene, c: Ctx, exposure = 1) {
    this.renderer.toneMappingExposure = exposure;
    this.renderer.render(scene, this.camera);
    c.drawImage(this.pixels, 0, 0, W, H);
    vignette(c);
  }
  studio(scene: T.Scene, at: V3, radius: number, exterior: boolean) {
    scene.environment = this.env;
    scene.environmentIntensity = exterior ? 0.36 : 0.72;
    const key = new T.DirectionalLight(
      exterior ? 0xffe0ba : 0xfff2dc,
      exterior ? 3.25 : 2.5,
    );
    key.target.position.set(...at);
    key.position.set(...at);
    key.position.addScaledVector(
      new T.Vector3(
        exterior ? -0.52 : 0.46,
        exterior ? 0.89 : -0.6,
        exterior ? 0.57 : 1.3,
      ),
      radius * 3.6,
    );
    key.castShadow = true;
    const size = this.high ? 2048 : 1024;
    key.shadow.mapSize.set(size, size);
    key.shadow.camera.left = key.shadow.camera.bottom = -radius;
    key.shadow.camera.top = key.shadow.camera.right = radius;
    key.shadow.camera.near = 0.01;
    key.shadow.camera.far = radius * 9;
    key.shadow.bias = -0.00015;
    key.shadow.normalBias = 0.0007 * radius;
    const soft = new T.HemisphereLight(
      0xcce3ff,
      exterior ? 0xee9a63 : 0x8a99ba,
      exterior ? 1.0 : 1.05,
    );
    soft.position.set(0, 0, 1);
    const rim = new T.DirectionalLight(
      exterior ? 0xffefd6 : 0x96d6ff,
      exterior ? 0.65 : 2.2,
    );
    rim.position.set(1.8, 1.2, 0.55);
    scene.add(key, key.target, soft, rim);
    return key;
  }
}
export function arc(
  center: V3,
  yaw: number,
  pitch: number,
  radius: number,
): V3 {
  return [
    center[0] + Math.cos(yaw) * Math.cos(pitch) * radius,
    center[1] + Math.sin(yaw) * Math.cos(pitch) * radius,
    center[2] + Math.sin(pitch) * radius,
  ];
}
export function progress(t: number, a: number, b: number) {
  return clamp((t - a) / (b - a));
}

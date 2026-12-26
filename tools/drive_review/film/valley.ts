import * as T from "three";
import type { V3 } from "../src/model";
import { clamp, decode64, mix, smooth } from "./data";
import type { Media, Valley } from "./data";
import {
  Lens,
  arc,
  caption,
  gold,
  ice,
  image,
  line,
  observation,
  paper,
  progress,
  tag,
  W,
  H,
} from "./frame";
import type { Ctx } from "./frame";

const pointVertex = `
attribute vec3 rgb;
attribute vec3 orientation;
attribute vec4 sampleInfo;
uniform float height;
uniform float now;
varying vec3 painted;
varying vec2 ellipse;
varying float thin;
void main(){
 vec4 p=modelViewMatrix*vec4(position,1.);
 float z=-p.z;
 vec3 n=normalize(normalMatrix*orientation);
 float facing=abs(dot(n,normalize(-p.xyz)));
 float visiblePoint=step(sampleInfo.z,now);
 float age=max(0.,now-sampleInfo.z);
 vec3 tint=vec3(.27,.95,.85);
 float marked=exp(-age*.75);
 float opacity=mix(.60,1.,smoothstep(.26,.92,sampleInfo.x));
 painted=mix(rgb*opacity,tint,marked*.77);
 painted=mix(painted,vec3(.044,.08,.1),smoothstep(18.,53.,z)*.78);
 ellipse=n.xy/max(.001,length(n.xy));
 thin=max(.38,facing);
 gl_PointSize=clamp(1.15*sampleInfo.y*height*projectionMatrix[1][1]/max(.05,z),1.5,24.);
 gl_Position=visiblePoint>.5?projectionMatrix*p:vec4(3.,3.,3.,1.);
}`;
const pointFragment = `
varying vec3 painted;
varying vec2 ellipse;
varying float thin;
void main(){
 vec2 delta=(gl_PointCoord-vec2(.5))*vec2(2.,-2.);
 float q=dot(delta,ellipse);
 float r2=dot(delta,delta)+q*q*(1./(thin*thin)-1.);
 if(r2>1.)discard;
 gl_FragColor=vec4(painted*(.97+.055*(1.-r2)),1.);
}`;

function cloud(d: Valley, height: number) {
  const raw = decode64(d.cloud);
  if (raw.length !== d.count * 16) throw Error("Incomplete map");
  const bytes = new DataView(raw.buffer);
  const positions = new Float32Array(d.count * 3),
    colors = new Uint8Array(d.count * 3);
  const normals = new Int8Array(d.count * 3),
    dist = new Float32Array(d.count * 4);
  const born = new Uint32Array(d.frames.length);
  for (let i = 0; i < d.count; i++) {
    const k = i * 16;
    const p = [0, 4, 2].map(
      (b, j) => bytes.getInt16(k + b, true) * (j === 2 ? -0.002 : 0.002),
    );
    positions.set(p, i * 3);
    colors.set(raw.subarray(k + 6, k + 9), i * 3);
    normals.set(
      [bytes.getInt8(k + 13), bytes.getInt8(k + 15), -bytes.getInt8(k + 14)],
      i * 3,
    );
    dist.set(
      [raw[k + 9] / 255, raw[k + 10] / 1000, raw[k + 11], raw[k + 12]],
      i * 4,
    );
    born[raw[k + 11]]++;
  }
  for (let i = 1; i < born.length; i++) born[i] += born[i - 1];
  const geo = new T.BufferGeometry();
  geo.setAttribute("position", new T.BufferAttribute(positions, 3));
  geo.setAttribute("rgb", new T.BufferAttribute(colors, 3, true));
  geo.setAttribute("orientation", new T.BufferAttribute(normals, 3, true));
  geo.setAttribute("sampleInfo", new T.BufferAttribute(dist, 4));
  const material = new T.ShaderMaterial({
    vertexShader: pointVertex,
    fragmentShader: pointFragment,
    uniforms: { height: { value: height }, now: { value: 0 } },
  });
  return { points: new T.Points(geo, material), born };
}

function camera(d: Valley) {
  const result = new T.Group(),
    anchor = new T.Vector3();
  const length = 1.75;
  const corners = [
    [0, 0],
    [512, 0],
    [512, 384],
    [0, 384],
  ].map(
    ([x, y]) =>
      new T.Vector3(
        (length * (x - d.cx - 0.5)) / d.fx,
        length,
        (-length * (y - d.cy - 0.5)) / d.fy,
      ),
  );
  const lines: T.Vector3[] = [];
  for (let i = 0; i < 4; i++)
    lines.push(anchor, corners[i], corners[i], corners[(i + 1) % 4]);
  result.add(
    new T.LineSegments(
      new T.BufferGeometry().setFromPoints(lines),
      new T.LineBasicMaterial({ color: gold, toneMapped: false }),
    ),
  );
  const body = new T.Mesh(
    new T.BoxGeometry(d.baseline + 0.11, 0.11, 0.12),
    new T.MeshBasicMaterial({ color: gold, toneMapped: false }),
  );
  body.position.set(d.baseline / 2, -0.06, 0);
  result.add(body);
  const rays = corners.flatMap((p, i) => [anchor, p, corners[(i + 1) % 4]]);
  const mesh = new T.Mesh(
    new T.BufferGeometry().setFromPoints(rays),
    new T.MeshBasicMaterial({
      color: gold,
      transparent: true,
      opacity: 0.106,
      toneMapped: false,
      side: T.DoubleSide,
      depthWrite: false,
    }),
  );
  result.add(mesh);
  return result;
}
function matrix(m: number[]) {
  // OpenCV x-right, y-down, z-forward to x-right, y-forward, z-up.
  return new T.Matrix4().set(
    m[0],
    m[2],
    -m[1],
    m[3],
    m[8],
    m[10],
    -m[9],
    m[11],
    -m[4],
    -m[6],
    m[5],
    -m[7],
    0,
    0,
    0,
    1,
  );
}

function difference(media: Media, pair: Valley["pair"]) {
  const panel = document.createElement("canvas");
  panel.width = 512;
  panel.height = 384;
  const ctx = panel.getContext("2d", { willReadFrequently: true })!;
  function frame(url: string) {
    ctx.drawImage(media.get(url), 0, 0);
    return ctx.getImageData(0, 0, 512, 384);
  }
  const map = frame(pair.expected),
    a = map.data,
    b = frame(pair.predicted).data;
  let sum = 0;
  for (let i = 0; i < a.length; i += 4) {
    const distance = Math.abs(a[i] - b[i]);
    sum += distance;
    const gain = clamp(distance / 32);
    a[i] = 8 + 247 * gain;
    a[i + 1] = 17 + 198 * gain;
    a[i + 2] = 22 + 57 * gain;
  }
  const mean = sum / (512 * 384);
  if (Math.abs(mean - pair.stats.pred_mae) > 1e-4)
    throw Error("Different withheld camera pixels");
  ctx.putImageData(map, 0, 0);
  return panel;
}

export class ValleyView {
  readonly duration: number;
  readonly scene = new T.Scene();
  readonly rig: T.Group;
  readonly poses: T.Matrix4[];
  readonly rays: ReturnType<typeof cloud>;
  readonly path: T.Mesh<T.TubeGeometry>;
  readonly error: HTMLCanvasElement;
  constructor(
    private lens: Lens,
    private media: Media,
    private d: Valley,
  ) {
    this.duration = d.frames.at(-1)!.time * 500;
    this.rays = cloud(d, lens.pixels.height);
    this.scene.background = new T.Color(0x091319);
    this.poses = d.frames.map((v) => matrix(v.pose));
    this.rig = camera(d);
    this.rig.matrixAutoUpdate = false;
    const path = new T.CatmullRomCurve3(
      this.poses.map((m) => new T.Vector3().setFromMatrixPosition(m)),
    );
    this.path = new T.Mesh(
      new T.TubeGeometry(path, 400, 0.028, 8, false),
      new T.MeshBasicMaterial({ color: gold, toneMapped: false }),
    );
    this.scene.add(this.rig, this.rays.points, this.path);
    this.error = difference(media, d.pair);
  }
  reconstruct(c: Ctx, t: number) {
    const d = this.d;
    const u = progress(t, 0, this.duration),
      v = progress(t, this.duration, this.duration + 3000);
    const i = Math.min(d.frames.length - 1, Math.floor(t / 100)),
      rec = d.frames[i];
    this.rays.points.material.uniforms.now.value = t / 100;
    this.rig.matrix.copy(this.poses[i]);
    this.rig.matrixWorldNeedsUpdate = true;
    const lengths = this.path.geometry.parameters.path.getLengths(
      d.frames.length - 1,
    );
    this.path.geometry.setDrawRange(
      0,
      Math.floor((400 * lengths[i]) / lengths.at(-1)!) * 48,
    );
    const center: V3 = [0.5, mix(6, 17, u), mix(0.25, 1, u)];
    const eye = arc(
      center,
      -2.59 + 1.3 * u + 0.51 * v,
      0.43 + 0.34 * u - 0.31 * v,
      15 + 6 * u + 1.7 * v,
    );
    this.lens.look(center, eye, 48, [-0.095, 0.023]);
    this.lens.draw(this.scene, c, 1);
    observation(
      c,
      this.media,
      rec.rgb,
      1400,
      146,
      414,
      311,
      "Virtual camera   /   " + rec.time.toFixed(1) + " s",
    );
    tag(c, "Estimated camera path", 1808, 573, gold, "right", 19);
    tag(c, "Newly revealed points", 1808, 611, ice, "right", 19);
    const count = this.rays.born[i].toLocaleString("en-US");
    if (t < this.duration) {
      caption(
        c,
        "The stereo map takes shape.",
        "This replay reveals the final 3D reconstruction in the order each point was first seen.",
        count + " points   /   confidence ≥ " + d.confidence.toFixed(2),
        ice,
      );
    } else {
      caption(
        c,
        "A second look at the valley.",
        "The camera moved along a programmed track. Stereo estimated its path from the images.",
        d.frames.length +
          " pairs   /   " +
          d.length.toFixed(2) +
          " m estimated travel",
        gold,
      );
    }
  }
  withhold(c: Ctx, t: number) {
    const d = this.d,
      pair = d.pair;
    c.fillStyle = "#0a151d";
    c.fillRect(0, 0, W, H);
    const y = 188,
      w = 815,
      h = w * 0.75;
    const left = 85,
      right = W - w - left;
    const change = smooth(progress(t, 2000, 4200));
    const reveal = smooth(progress(t, 4700, 5700));
    const cutoff = right + change * w;
    image(c, this.media, pair.current, left, y, w, h);
    image(c, this.media, pair.predicted, right, y, w, h);
    c.save();
    c.beginPath();
    c.rect(right, y, change * w, h);
    c.clip();
    image(c, this.media, pair.expected, right, y, w, h);
    c.restore();
    if (t >= 4700) {
      c.save();
      c.globalAlpha = reveal;
      c.drawImage(this.error, left, y, w, h);
      c.restore();
    }
    if (change > 0 && change < 1)
      line(c, [cutoff, y], [cutoff, y + h], gold, 4);
    tag(
      c,
      t > 5200
        ? "Absolute error   /   gold at 32 levels"
        : "Left camera   /   input",
      left,
      151,
      t > 5200 ? gold : paper,
    );
    tag(
      c,
      change === 0
        ? "Predicted right view"
        : change < 1
          ? "Measured   /   predicted"
          : "Withheld right camera",
      right,
      151,
      change === 0 ? ice : gold,
    );
    if (t < 4400)
      caption(
        c,
        "Hide one camera for a frame.",
        "The predictor uses the current left image and earlier stereo pairs. The right image stays hidden.",
        (d.model ? "Learned" : "Geometric") +
          " prediction   /   frame " +
          (pair.index + 1),
      );
    else {
      caption(
        c,
        "Check the prediction against the hidden image.",
        "Bright pixels mark larger errors. The reconstruction uses only the original pairs.",
        pair.stats.pred_mae.toFixed(2) +
          " mean absolute gray levels   /   0–255 scale",
        ice,
      );
    }
  }
}

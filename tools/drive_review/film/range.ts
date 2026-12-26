import * as T from "three";
import { clamp, mix, smooth } from "./data";
import { rng } from "./frame";

const seed = rng(43214);
const heights = Array.from({ length: 256 * 256 }, seed);
const value = (x: number, y: number) => heights[(x & 255) + ((y & 255) << 8)];
function noise(x: number, y: number) {
  const u = Math.floor(x),
    v = Math.floor(y),
    dx = smooth(x - u),
    dy = smooth(y - v);
  return mix(
    mix(value(u, v), value(u + 1, v), dx),
    mix(value(u, v + 1), value(u + 1, v + 1), dx),
    dy,
  );
}
const sun = new T.Vector3(-0.52, 0.89, 0.57).normalize();

function sky() {
  return new T.Mesh(
    new T.SphereGeometry(145, 40, 26),
    new T.ShaderMaterial({
      side: T.BackSide,
      depthWrite: false,
      uniforms: { sun: { value: sun } },
      vertexShader: `varying vec3 ray;
  void main(){ray=position-cameraPosition;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `uniform vec3 sun;varying vec3 ray;
  void main(){
    vec3 d=normalize(ray);
    float h=clamp(d.z*1.45,0.,1.);
    float sunDot=max(dot(sun,d),0.);
    vec3 warm=vec3(1.22,.82,.51);
    vec3 air=mix(vec3(.49,.69,.78),vec3(.048,.19,.32),pow(h,.66));
    vec3 col=mix(air,warm,exp(-10.*h));
    col+=vec3(1.,.72,.42)*(.6*pow(sunDot,11.)+1.3*pow(sunDot,64.)+5.*pow(sunDot,270.));
    gl_FragColor=vec4(col,1.);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`,
    }),
  );
}

// The contact plane is exactly at z=0. Keep the backdrop and loose stones
// outside the simulated test lane. Texture is illustrative, never a sensor input.
function sand() {
  const n = 1024,
    pixels = new Uint8Array(n * n * 4),
    random = rng(18343);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const u = x / n,
        v = y / n,
        k = (x + y * n) * 4;
      const low = noise(u * 8, v * 8) - 0.5;
      const p = noise(u * 64, v * 64),
        q = noise(u * 256, v * 256);
      const speck = random() - 0.5,
        t = random();
      const s =
        low * 31 +
        (p - 0.5) * 33 +
        (q - 0.5) * 36 +
        speck * 39 +
        (t < 0.02 ? -44 : t > 0.99 ? 42 : 0);
      pixels[k] = 169 + s;
      pixels[k + 1] = 136 + s;
      pixels[k + 2] = 108 + s;
      pixels[k + 3] = 255;
    }
  }
  const tex = new T.DataTexture(pixels, n, n, T.RGBAFormat);
  tex.wrapS = tex.wrapT = T.RepeatWrapping;
  tex.repeat.set(96, 96);
  tex.colorSpace = T.SRGBColorSpace;
  tex.generateMipmaps = true;
  tex.minFilter = T.LinearMipmapLinearFilter;
  tex.magFilter = T.LinearFilter;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  const a = new T.MeshStandardMaterial({
    map: tex,
    roughness: 0.97,
    bumpMap: tex,
    bumpScale: 0.0075,
  });
  const plane = new T.Mesh(new T.PlaneGeometry(230, 230), a);
  plane.receiveShadow = true;
  return plane;
}

function ranges() {
  const geo = new T.BufferGeometry(),
    vtx: number[] = [],
    colors: number[] = [],
    indices: number[] = [];
  const rings = 118,
    cols = 448,
    c = new T.Color();
  for (let i = 0; i < rings; i++) {
    const r = 3.8 + Math.pow(i / (rings - 1), 1.8) * 83;
    for (let j = 0; j < cols; j++) {
      const angle = (2 * Math.PI * j) / cols;
      const a = Math.cos(angle),
        b = Math.sin(angle);
      const x = r * a,
        y = r * b;
      const hills = noise(x * 0.122 - 8, y * 0.137 + 34);
      const p =
        noise(x * 0.065 + 3.1, y * 0.065 - 3.87) * 0.76 +
        0.22 * hills +
        0.06 * noise(x * 1.3, y * 1.2);
      const cap = smooth((p - 0.44) * 8.9);
      const far = smooth((r - 11) / 26);
      const h =
        ((Math.pow(hills, 2.4) * 1.6 + 0.27 * noise(x * 1.5, y * 1.3)) *
          (0.21 + far * 1.3) +
          cap * (1.25 + 4.35 * far) +
          0.62 * far +
          Math.pow(noise(x * 0.82, y * 0.76), 2.7) * (0.17 + far * 1.6) +
          0.15 * noise(x * 2.6, y * 2.2)) *
        smooth((r - 7.5) / 12);
      const z = h - 0.025;
      vtx.push(x + 1.5, y, z);
      const rock = clamp(
        0.27 * noise(x * 0.8, y * 0.8) +
          0.04 * Math.sin(z * 14) +
          0.06 * Math.sin(z * 3.2 + hills) +
          0.08 * hills +
          0.22 * cap,
      );
      c.setRGB(
        mix(0.38, 0.24, rock),
        mix(0.206, 0.088, rock),
        mix(0.097, 0.046, rock),
      );
      colors.push(c.r, c.g, c.b);
      if (i === 0) continue;
      const k = cols * i + j,
        l = cols * i + ((j + 1) % cols);
      indices.push(k - cols, k, l, l, l - cols, k - cols);
    }
  }
  geo.setAttribute("position", new T.Float32BufferAttribute(vtx, 3));
  geo.setAttribute("color", new T.Float32BufferAttribute(colors, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return new T.Mesh(
    geo,
    new T.MeshStandardMaterial({
      vertexColors: true,
      roughness: 1,
      flatShading: true,
      side: T.DoubleSide,
    }),
  );
}

function scatter() {
  const geom = new T.DodecahedronGeometry(1, 0);
  const random = rng(4430),
    n = 4800;
  const batch = new T.InstancedMesh(
    geom,
    new T.MeshStandardMaterial({ roughness: 1, flatShading: true }),
    n,
  );
  const shadows = new T.InstancedMesh(
    new T.PlaneGeometry(1, 1),
    new T.MeshBasicMaterial({
      map: shadowTexture(),
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
    }),
    n,
  );
  const group = new T.Group();
  group.add(batch, shadows);
  const q = new T.Object3D(),
    color = new T.Color();
  for (let i = 0; i < n; i++) {
    const yaw = random() * Math.PI * 2;
    const r = 2.3 + Math.pow(random(), 2) * 6.5;
    const x = Math.cos(yaw) * r * 1.45 + 1.5,
      y = Math.sin(yaw) * r;
    const size = (0.025 + 0.29 * Math.pow(random(), 4)) * smooth((r - 1.7) / 4);
    q.position.set(x, y, -0.04 * size);
    q.rotation.set(random() * 0.6, random() * 0.7, random() * Math.PI);
    q.scale.set(
      size * (1 + random() * 0.6),
      size,
      size * (0.25 + 0.6 * random()),
    );
    q.updateMatrix();
    batch.setMatrixAt(i, q.matrix);
    const t = 0.25 + 0.8 * random();
    color.setRGB(0.29 * t, 0.155 * t, 0.084 * t);
    batch.setColorAt(i, color);
    q.position.set(x + size * 0.45, y - size * 0.49, 0.001);
    q.scale.set(size * 4.5, size * 3.8, 1);
    q.rotation.set(0, 0, -0.7);
    q.updateMatrix();
    shadows.setMatrixAt(i, q.matrix);
  }
  return group;
}
export function range(scene: T.Scene) {
  const group = new T.Group();
  const ground = sand();
  group.add(ground, ranges(), scatter(), sky());
  scene.background = new T.Color(0xffcda3);
  scene.fog = new T.FogExp2(0xe0b79a, 0.029);
  scene.add(group);
  return ground.material;
}
export function shadowTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const c = canvas.getContext("2d")!;
  const dim = c.createRadialGradient(64, 64, 3, 64, 64, 64);
  dim.addColorStop(0, "rgba(15,10,6,.9)");
  dim.addColorStop(0.28, "rgba(13,8,8,.48)");
  dim.addColorStop(1, "rgba(20,9,4,0)");
  c.fillStyle = dim;
  c.fillRect(0, 0, 128, 128);
  return new T.CanvasTexture(canvas);
}

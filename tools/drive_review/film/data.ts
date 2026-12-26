import type { Fixture, V3, Vec, Impact } from "../src/model";

export type Mat = [V3, V3, V3];
export type Vehicle = {
  gap?: { tip: number; shaft: number };
  key: string;
  poses: number[][];
  route: Vec[];
  duration: number;
  loads: number[][];
  motion: number[][];
  impacts: Impact[];
  contact: { geometry: string | null; peak_n: number; first_ms: number | null };
  finished: boolean;
  declined: boolean;
  miss: number;
  candidates: number;
  eligible: number;
  rerouted: boolean;
};
export type Road = {
  part: string;
  index: number;
  seed: number;
  fixture: Fixture;
  request: V3[];
  before: Vehicle;
  after: Vehicle;
  survey: {
    pair: string[];
    boxes: number[][];
    start: V3;
    origin: V3;
    endGaps: Vec[];
    forecast?: V3[] | null;
    envelope?: {
      rig: {
        shafts: number[][];
        hubs: Vec[];
        radius: number;
        halfLength: number;
        halfWidth: number;
      };
      required: number;
      sampling: number;
      smallest: number;
    };
    pool?: {
      total: number;
      searched: boolean;
      curves: { id: number; chosen: boolean; poses: V3[]; coarseGap: number }[];
    };
  };
};
export type Shape = { center_m: V3; size_m: V3; rotation: Mat };
export type Pose = {
  ms: number;
  phase: string;
  load_n: number;
  bottom_m: number;
  jaw_m: Vec;
  tip_m: V3;
  load_m: V3;
  joints_m: V3[];
  boxes: Record<string, Shape>;
};
type Anchor = { pixel: Vec; point_m: V3; yaw_rad: number };
type Grasp = {
  proposed: boolean;
  reason: string;
  verified: boolean;
  error_m: number | null;
  trace: Pose[];
  pixel: Vec | null;
  view: number | null;
  lost: boolean;
  contact: boolean;
};
export type Grip = {
  counts: { tested: number; sweep: number };
  id: string;
  frames_per_camera: number;
  stage: string;
  table_z_m: number;
  source_m: V3;
  destination_m: V3;
  obstacles: Shape[];
  decisions: { baseline: Grasp; fused: Grasp };
  views: {
    anchors: (Anchor | null)[];
    rgb: string;
    depth: string;
    baseline: string;
    fused: string;
    missing_fraction: number;
  }[];
};
type Stability = {
  fault_yaw_deg: number;
  limit: number;
  scores: { observed: number; fault: number };
  stopped: { observed: boolean; fault: boolean };
  images: {
    early: string;
    late: string;
    yaw_fault: string;
    observed_change: string;
    fault_change: string;
    motion: { observed: { score: number }; fault: { score: number } };
  }[];
};
export type Valley = {
  cloud: string;
  count: number;
  total: number;
  confidence: number;
  length: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  baseline: number;
  frames: { time: number; pose: number[]; rgb: string }[];
  renderer: string;
  model: string | null;
  pair: {
    index: number;
    expected: string;
    predicted: string;
    current: string;
    support: string;
    stats: {
      pred_mae: number;
      baseline_mae: number;
      baseline_coverage: number;
      pred_coverage: number;
    };
  };
};
export type Reel = {
  format: "rover-reel-1";
  scope: "synthetic";
  month: string;
  kind: "development";
  map?: Valley;
  sources: Record<string, string>;
  stability: Stability;
  strike: Road;
  arrival: Road;
  pickup: Grip;
  hold: Grip;
};
export const clamp = (x: number, lo = 0, hi = 1) =>
  Math.max(lo, Math.min(x, hi));
export const mix = (a: number, b: number, u: number) => a + (b - a) * u;
export function smooth(x: number) {
  const t = clamp(x);
  return t * t * (3 - 2 * t);
}
export const mm = (m: number, digits = 0) => (1000 * m).toFixed(digits) + " mm";
export function bracket<T extends { ms: number }>(
  rows: T[],
  t: number,
): [T, T, number] {
  let a = 0,
    b = rows.length - 1;
  if (!rows.length || !Number.isFinite(t)) throw Error("Unknown time");
  if (t <= rows[a].ms) return [rows[a], rows[a], 0];
  if (t >= rows[b].ms) return [rows[b], rows[b], 0];
  while (a + 1 < b) {
    const k = (a + b) >>> 1;
    if (rows[k].ms <= t) a = k;
    else b = k;
  }
  return [
    rows[a],
    rows[b],
    clamp((t - rows[a].ms) / (rows[b].ms - rows[a].ms)),
  ];
}
export function decode64(text: string) {
  const binary = atob(text);
  const v = new Uint8Array(binary.length);
  for (let i = 0; i < v.length; i++) v[i] = binary.charCodeAt(i);
  return v;
}
export async function read(blob: string) {
  const zipped = new Blob([decode64(blob)]);
  const raw = (await new Response(
    zipped.stream().pipeThrough(new DecompressionStream("gzip")),
  ).json()) as Reel;
  if (raw.format !== "rover-reel-1" || raw.scope !== "synthetic")
    throw Error("Unknown data source");
  return raw;
}
export class Media {
  private cache = new Map<string, HTMLImageElement>();
  async prepare(d: Reel) {
    const pngs = [...d.strike.survey.pair, ...d.arrival.survey.pair];
    for (const arm of [d.pickup, d.hold]) {
      for (const v of arm.views) pngs.push(v.rgb, v.depth, v.baseline, v.fused);
    }
    for (const v of d.stability.images)
      pngs.push(
        v.early,
        v.late,
        v.yaw_fault,
        v.observed_change,
        v.fault_change,
      );
    if (d.map) {
      const q = d.map.pair;
      pngs.push(q.current, q.expected, q.predicted, q.support);
      for (const frame of d.map.frames) pngs.push(frame.rgb);
    }
    await Promise.all(
      Array.from(new Set(pngs), async (url) => {
        if (!url.startsWith("data:image/png;base64,"))
          throw Error("Unrecognized frame");
        const im = new Image();
        im.src = url;
        await im.decode();
        this.cache.set(url, im);
      }),
    );
  }
  get(k: string) {
    const v = this.cache.get(k);
    if (!v) throw Error("Missing frame");
    return v;
  }
}

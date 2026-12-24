export type V3 = [number, number, number];
export type Vec = [number, number];
export type Shape = {
  id: string;
  kind: "cylinder" | "sphere" | "capsule" | "box";
  size: V3;
  p: V3;
  q: [number, number, number, number];
  body: number;
};
export type Fixture = { names: string[]; parts: Shape[]; mass: number };
export type Post = {
  east: number;
  north: number;
  yaw: number;
  height_m: number;
  marker_id: number;
  face_m: number;
  cells: number[];
};
type Reading = { tick: number; lo_m: number; hi_m: number; part: string };
export type Verdict = {
  stable: boolean;
  success: boolean;
  indicated: boolean;
  incorrect: boolean;
  reason: string;
  physical: boolean;
  near_m: number | null;
  far_m: number | null;
  error_m: number | null;
};
export type Camera = {
  views: { ms: number; png: string }[];
  receipts: string[];
  gap: { final: Reading; minimum: Reading };
  verdict: Verdict;
};
export type Impact = { part: string; n: number; ms: number; point: V3 };
type Branch =
  | "region"
  | "map_region"
  | "fixed"
  | "linear"
  | "linear_late"
  | "reach"
  | "reach_late"
  | "original";
export type Run = {
  id: Branch;
  key: string;
  route: Vec[];
  poses: number[][];
  motion: [
    forward: number,
    lateral: number,
    yawRate: number,
    tilt: number,
    travel: number,
    yaw: number,
  ][];
  loads: number[][];
  torque: number[][];
  requests: [
    left: number,
    right: number,
    filteredLeft: number,
    filteredRight: number,
  ][];
  duration: number;
  contact: {
    first_ms: number | null;
    observed_ms: number | null;
    peak_n: number;
    geometry: string | null;
    peak_ms: number | null;
    fine_ticks: number;
    sampled_ticks: number;
  };
  impacts: Impact[];
  endpoint: {
    maxSpeed: number;
    maxYaw: number;
    startLastWindowMs: number;
    travel: number;
    error: number;
  };
  alarm: number | null;
  cut: number | null;
  hold: number | null;
  camera: Camera | null;
};
export type Course = {
  fixture: Fixture;
  index: number;
  part: string;
  seed: number;
  post: Post | null;
  runs: Run[];
};
export type Panel = {
  format: string;
  solver: string;
  sampleMs: number;
  stepMs: number;
  thresholdN: number;
  wheels: string[];
  courses: Course[];
  sources: string[];
};
export type View = "orbit" | "overhead" | "follow" | "link";
export const sampleMs = 20;
export const clamp = (x: number, l: number, h: number) =>
  Math.min(h, Math.max(l, x));
export const label: Record<Branch, string> = {
  region: "Camera-guided",
  map_region: "Map-guided",
  fixed: "Original route",
  linear: "Learned · immediate",
  linear_late: "Learned · 200 ms delay",
  reach: "Speed rule · immediate",
  reach_late: "Speed rule · 200 ms delay",
  original: "Original requests",
};
export const cards: Record<
  number,
  {
    title: string;
    at: number;
    detail: string;
    notes: Partial<Record<Branch, string>>;
  }
> = {
  88: {
    title: "A narrow pass",
    at: 4600,
    detail:
      "Two approaches to the same marker follow almost identical paths around the steps. Switch between them at 5.070 s to compare the left rear arm.",
    notes: {
      region:
        "The camera-guided approach clears both steps and verifies the stop at post 18.",
      map_region:
        "The left rear link clips the step. A hold stops the run short of the post.",
    },
  },
  43: {
    title: "Between samples",
    at: 5708,
    detail:
      "Compare the 2 ms contact history with the coarser 20 ms observations. The terminal camera cannot reconstruct earlier contact.",
    notes: {
      region:
        "A brief strike misses every 20 ms check. The camera accepts the stop, but the full trip fails.",
      map_region:
        "The right rear link hits the step. A later sample registers contact and triggers a hold.",
    },
  },
  4: {
    title: "Delayed stop",
    at: 6570,
    detail:
      "All five replays use the same commands until the selected change. A zero speed request leaves the actuator queue and torque limits in effect.",
    notes: {
      reach_late:
        "The rover coasts, rolls back and slides into the step 1.570 s after zero demand.",
      reach:
        "Zero demand at the first speed warning avoids contact here. The rover stops short.",
      linear:
        "The learned score warns one second earlier. The rover stops short without a strike.",
      linear_late:
        "Even with the extra 200 ms, the earlier warning avoids contact on this drive.",
      original:
        "This drive misses the goal by 1.16 m. The original suspension trace has no strike.",
    },
  },
  134: {
    title: "Still sliding",
    at: 8020,
    detail:
      "This fixture approximates wheel contact with spheres. The last ten velocity samples independently test whether the chassis has come to rest.",
    notes: {
      region:
        "The camera accepts the stop while the body still moves above the 25 mm/s rest limit.",
      fixed:
        "The original route passes the camera check and the independent rest test.",
    },
  },
};
export const sec = (ms: number) => (ms / 1000).toFixed(3);
export const tick = (ms: number) => Math.floor(ms / sampleMs);
export const linkName = (s: string) =>
  s.replace("arm_wheel_", "").replace("tire_wheel_", "").replaceAll("_", " ");
export const num = (x: number, places = 2) =>
  (Math.abs(x) < 0.5 * 10 ** -places ? 0 : x).toFixed(places).replace("-", "−");
export function verdict(run: Run) {
  if (run.contact.first_ms !== null)
    return { name: "Suspension contact", tone: "bad" };
  if (run.camera?.verdict.success)
    return { name: "Stop verified", tone: "good" };
  if (run.camera && !run.camera.verdict.stable)
    return { name: "Rest check failed", tone: "bad" };
  return { name: "Goal missed", tone: "warn" };
}
export type EventTag = {
  ms: number;
  title: string;
  kind: "normal" | "contact" | "goal";
};
export function events(r: Run): EventTag[] {
  const list: EventTag[] = [];
  const add = (
    ms: number | null,
    title: string,
    kind: EventTag["kind"] = "normal",
  ) => {
    if (ms !== null) list.push({ ms, title, kind });
  };
  add(r.alarm, "Warning");
  if (r.cut !== null) {
    if (r.cut === r.alarm) list[0].title = "Warning & zero";
    else add(r.cut, "Zero demand");
  } else add(7200, "Settle");
  add(r.contact.first_ms, "First contact", "contact");
  add(r.hold, "Hold");
  if (r.camera) add(r.duration, "Stop check", "goal");
  else add(r.duration, "Endpoint", "goal");
  return list.sort((a, b) => a.ms - b.ms);
}
export function atContact(run: Run, ms: number): Impact | undefined {
  // Read the last solved value, without holding it across a missing step.
  const t = Math.floor(ms / 2) * 2;
  let left = 0,
    right = run.impacts.length - 1;
  while (left <= right) {
    const k = (left + right) >>> 1;
    const item = run.impacts[k];
    if (item.ms < t) left = k + 1;
    else if (item.ms > t) right = k - 1;
    else return item;
  }
}
export function check(panel: Panel) {
  if (
    panel.format !== "rover-view-1" ||
    panel.sampleMs !== sampleMs ||
    panel.stepMs !== 2 ||
    panel.thresholdN !== 1 ||
    panel.wheels.length !== 6 ||
    panel.courses.length !== 4
  )
    throw Error("Unsupported data");
  for (const c of panel.courses) {
    if (
      !cards[c.index] ||
      c.runs.length < 2 ||
      c.fixture.names[0] !== "base_link" ||
      c.fixture.parts.some(
        (g) => g.body >= c.fixture.names.length || g.body < -1,
      )
    )
      throw Error("Invalid geometry");
    for (const r of c.runs) {
      const n = r.requests.length;
      if (
        !label[r.id] ||
        !cards[c.index].notes[r.id] ||
        r.duration !== n * sampleMs ||
        n !== 410 ||
        r.route.length !== 83 ||
        [r.poses, r.motion, r.loads, r.torque].some(
          (a) => a.length !== n + 1,
        ) ||
        r.poses.some((a) => a.length !== 7 * c.fixture.names.length) ||
        r.impacts.some(
          (v, i) =>
            v.ms % 2 !== 0 ||
            v.n <= 1 ||
            v.ms > r.duration ||
            v.ms < 0 ||
            (i > 0 && v.ms <= r.impacts[i - 1].ms),
        ) ||
        (r.impacts[0]?.ms ?? null) !== r.contact.first_ms
      )
        throw Error("Incomplete trace");
    }
  }
  return panel;
}
export function el<T extends HTMLElement = HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw Error("Missing control " + id);
  return node as T;
}

import type { V3, Vec } from "../../src/model";
import type { Shape, Pose, Mat } from "../data";
import { unpackBytes } from "../archive";
export const keys = ["fixed", "guarded", "coarse", "fine", "limited"] as const;
export type Policy = (typeof keys)[number];
export const names: Record<Policy, string> = {
  fixed: "Fixed",
  guarded: "Guarded",
  coarse: "9 angles",
  fine: "41 angles",
  limited: "Small turn",
};
export const policies: Record<Policy, string> = {
  fixed:
    "Keep the original heading. Find a feasible release offset at that angle.",
  guarded:
    "Search nearby angles first. Check the predicted radius and 15 endpoint perturbations. Keep the original plan when the checks fail.",
  coarse:
    "Search nine possible headings at intervals of 0.25 radians. Choose the smallest predicted miss.",
  fine: "Test 41 headings at intervals of 0.05 radians. Prefer less motion when the forecasts tie.",
  limited: "Search within a quarter radian of the original heading.",
};
export type Zone = {
  turn: number;
  axes: Vec[];
  disks: V3[];
  boxes: [number, number, number, number][];
  supported: boolean;
};
export type Proposal = {
  id: number;
  turn: number;
  goal: Vec;
  pick: Vec;
  forecast: number;
  spread: number;
  inset: number;
  guard: boolean;
  checks: number;
};
export type Motion = {
  zone: number;
  duration: number;
  transfer: string;
  error: number;
  poses: Pose[];
};
export type Heading = { turn: number; status: string; error: number | null };
type Raw = (string | number)[];
type Base = {
  index: number;
  kind: string;
  source: string;
  initial: string;
  previews: string[];
};
type Plan = Base & {
  held: false;
  sizes: V3[];
  prefix: string;
  marker: V3;
  table: number;
  obstacles: Shape[];
  zones: Record<number, Zone>;
  proposals: Record<Policy, Proposal>;
  veto: boolean;
  sweep: Heading[];
};
export type Task = Plan & {
  trace: Record<number, Motion>;
  start: number;
  depart: number;
  end: number;
};
export type Refusal = Base & { held: true };
type Tally = {
  n: number;
  rows: Record<
    Policy | "guarded_veto",
    {
      at1: number;
      at5: number;
      verified: number;
      held: number;
      veto: number;
      changed: number;
    }
  >;
};
export type Totals = { matched: Tally; appearance: Tally; negative: Tally };
export type Library = {
  catalog: Task[];
  held: Refusal;
  totals: Totals;
  report: string;
  index: string;
};
type Scene = Plan & {
  head: Raw[];
  trace: Record<number, Omit<Motion, "poses"> & { tail: Raw[] }>;
};
export type Angle = "bench" | "follow" | "overhead" | "compare" | "search";
export const turn = (rad: number) =>
  (rad < 0 ? "−" : rad > 0 ? "+" : "") + Math.abs(rad).toFixed(2);
export const time = (n: number) => (n / 1000).toFixed(3) + " s";
export const stamp = (a: Base) => "M" + a.index.toString().padStart(3, "0");
export const distance = (n: number) => n.toFixed(2) + " mm";
export function run(a: Task, k: Policy) {
  const p = a.proposals[k],
    r = a.trace[p.id],
    z = a.zones[r.zone];
  const result = r.poses.at(-1)!.load_m;
  const actual: Vec = [
    (result[0] - a.marker[0]) * 1000,
    (result[1] - a.marker[1]) * 1000,
  ];
  const error = p.pick.map((v, i) => v - p.goal[i]);
  const predicted: Vec = [0, 1].map(
    (i) => z.axes[0][i] * error[0] + z.axes[1][i] * error[1],
  ) as Vec;
  return { p, r, z, actual, predicted };
}
export function event(r: Motion, name: string) {
  const m = r.poses.find((v) => v.phase === name);
  if (!m) throw Error("Missing motion point");
  return m.ms;
}
export async function load() {
  const { raw, sum } = await unpackBytes();
  if (
    sum !== "f9d351cc97fe72fda6261c81f2847d2c49fdcc9d3f88cca3f48a030f6cb79a07"
  )
    throw Error("Wrist replay changed");
  const t = JSON.parse(new TextDecoder().decode(raw)) as {
    format: string;
    scope: string;
    parts: string[];
    cases: (Scene | Refusal)[];
    index: string;
    report: string;
    totals: Totals;
  };
  if (t.format !== "wrist-replay-1" || t.scope !== "selected-simulation")
    throw Error("Wrong study");
  function pose(x: Raw, sizes: V3[]): Pose {
    const v = x as number[];
    const at = (i: number) => v.slice(i, i + 3) as V3;
    const boxes: Pose["boxes"] = {};
    t.parts.forEach((name, i) => {
      const j = 24 + 12 * i;
      boxes[name] = {
        size_m: sizes[i],
        center_m: at(j),
        rotation: [at(j + 3), at(j + 6), at(j + 9)] as Mat,
      };
    });
    return {
      ms: v[0],
      phase: x[1] as string,
      load_n: v[2],
      bottom_m: v[3],
      jaw_m: [v[4], v[5]],
      tip_m: at(6),
      load_m: at(9),
      joints_m: [at(12), at(15), at(18), at(21)],
      boxes,
    };
  }
  const catalog: Task[] = [];
  let held: Refusal | null = null;
  const images = new Map<number, HTMLImageElement[]>();
  for (const a of t.cases) {
    images.set(
      a.index,
      await Promise.all(
        a.previews.map(async (encoded) => {
          const im = new Image();
          im.src = "data:image/png;base64," + encoded;
          await im.decode();
          return im;
        }),
      ),
    );
    if (a.held) {
      held = a;
      continue;
    }
    const head = a.head.map((p) => pose(p, a.sizes));
    const trace: Task["trace"] = {};
    for (const [i, r] of Object.entries(a.trace)) {
      const { tail, ...measurements } = r;
      trace[Number(i)] = {
        ...measurements,
        poses: [...head, ...tail.map((p) => pose(p, a.sizes))],
      };
    }
    catalog.push({
      ...a,
      trace,
      start: head[0].ms,
      depart: head.at(-1)!.ms,
      end: Math.max(...Object.values(trace).map((r) => r.duration)),
    });
  }
  if (!held) throw Error("Missing declined example");
  const library: Library = {
    catalog,
    held,
    totals: t.totals,
    index: t.index,
    report: t.report,
  };
  return { library, images, sum };
}

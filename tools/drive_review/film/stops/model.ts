import type { Fixture, Impact, V3, Vec } from "../../src/model";
import { unpackBytes } from "../archive";
import { clamp } from "../data";

export type Trace = {
  key: string;
  poses: number[][];
  requests: number[][];
  motion: number[][];
  impacts: Impact[];
  endpoint: { error: number; maxYaw: number; maxSpeed: number };
  contact: { first_ms: number | null; peak_n: number };
  cut: number | null;
  servo: (number | null)[];
  travel: number | null;
};
export type Road = {
  name: string;
  fixture: Fixture;
  goal: Vec;
  source: string;
  signal: {
    ms: number;
    horizon: number;
    estimate: V3;
    gap: number;
    observed: Vec[];
  };
  runs: Trace[];
};
export type Profile = {
  road: string;
  step: number;
  change: string;
  original: number | null;
  delays: (number | null)[];
};
export type Archive = {
  format: string;
  scope: string;
  delay: number[];
  cases: Road[];
  grid: { source: string; rows: Profile[] };
};
export type Angle = "track" | "plan" | "link";
export const changes: Record<string, string> = {
  baseline: "Nominal",
  payload_minus: "Payload −2 kg",
  payload_plus: "Payload +2 kg",
  delay_minus: "Queue −20 ms",
  delay_plus: "Queue +20 ms",
  response_minus: "Response time −10%",
  response_plus: "Response time +10%",
  height_minus: "Step −5 mm",
  height_plus: "Step +5 mm",
  y_minus: "Step y −15 mm",
  y_plus: "Step y +15 mm",
};
export async function unpack() {
  const { raw, sum } = await unpackBytes();
  const archive = JSON.parse(new TextDecoder().decode(raw)) as Archive;
  if (
    archive.scope !== "selected-simulation" ||
    archive.format !== "passive-braking-1"
  )
    throw Error("Wrong simulation");
  return { archive, sum };
}
export const seconds = (ms: number) => (ms * 0.001).toFixed(3) + " s";
export const mm = (m: number) => Math.round(1000 * m) + " mm";
export function at(run: Trace, t: number) {
  const j = clamp(Math.floor(t / 20), 0, 410);
  const demand = run.requests[j] ?? null;
  const p = run.motion[j],
    strike = run.impacts[0];
  const cut = run.cut;
  return {
    demand,
    yaw: p[2],
    v: p[0],
    path: p[4],
    hit: strike && strike.ms <= t ? strike : null,
    after: cut !== null && t >= cut,
    travel: cut !== null && t >= cut ? p[4] - run.motion[cut / 20][4] : 0,
  };
}
export function profile(
  archive: Archive,
  road: Road,
  change: string,
  step = 2,
) {
  const row = archive.grid.rows.find(
    (a) => a.road === road.name && a.change === change && a.step === step,
  );
  if (!row) throw Error("No such delay scan");
  return row;
}

import { binary, unpackBytes } from "../archive";
import type { Fixture, Impact, V3, Vec } from "../../src/model";
export type Model = "sadl" | "ensemble" | "student" | "paired";
export type Ranking = "endpoint" | "latent" | "direct";
export type View = "plan" | "trail" | "contact";
type RankingMap = { endpoint: number[]; latent?: number[]; direct?: number[] };
export type Estimate = {
  states: [number, number, number, number, number][][];
  score: number[];
  raw: RankingMap;
  guard?: {
    height: number;
    threshold: number;
    radius: number[][];
    options: boolean[];
    geometry: boolean[];
    individual: boolean[];
    selected: RankingMap;
    status: string;
  };
};
export type Option = {
  slot: number;
  path: V3[];
  poses: number[][];
  slip: number[];
  tilt: number[];
  commands: Vec[];
  contact: Impact | null;
  peak: number;
  measured: string;
};
export type Card = {
  index: number;
  fixture: Fixture;
  origin: V3;
  camera: string;
  options: Option[];
  disagreement: number[][];
  support: boolean[];
  strip: number[];
  predictions: Record<Model, Estimate>;
  generated: null | { flow: string; mean: string; draw: number };
};
export type Book = {
  format: "drive-choices-1";
  scope: "simulation-development";
  cards: Card[];
  goals: V3[];
  evidence: Record<string, null | string>;
};
export type Selection = {
  model: Model;
  rank: Ranking;
  goal: number;
  slot: number;
  view: View;
  guarded: boolean;
};
export const stories = [
  "The narrow pass",
  "An expensive detour",
  "A missed strike",
  "False confidence",
  "No stereo support",
];
export const models = {
  sadl: "Action model",
  ensemble: "Three-model mean",
  student: "Compact student",
  paired: "Earlier predictor",
};
export const names: Record<Ranking, string> = {
  endpoint: "Endpoint",
  latent: "Latent search",
  direct: "Direct vote",
};
export const slots = ["A", "B", "C", "D", "E", "F", "G"];

export function rank(
  p: Estimate,
  order: Ranking,
  goal: number,
  screen: boolean,
) {
  const choices = screen ? p.guard?.selected : p.raw;
  if (!choices) throw Error("Guarded comparison unavailable");
  return (choices[order] ?? choices.endpoint)[goal];
}
export const chosen = (d: Card, s: Selection) =>
  rank(d.predictions[s.model], s.rank, s.goal, s.guarded);
export const ms = (s: number) => (s / 1000).toFixed(3) + " s";
export const mm = (m: number) => Math.round(1000 * m) + " mm";
export function risk(x: number) {
  if (x < 0.0001) return "<0.01%";
  if (x > 0.999 && x < 1) return ">99.9%";
  return (100 * x).toFixed(x < 0.01 ? 2 : 1) + "%";
}
export function place(o: V3, x: number, y: number, z: number): V3 {
  const c = Math.cos(o[2]),
    s = Math.sin(o[2]);
  return [o[0] + x * c - y * s, o[1] + x * s + y * c, z];
}
export function delta(a: Card, k: Model, slot: number, t = 3) {
  const pred = a.predictions[k].states[slot][t],
    measured = a.options[slot].path[4 + 5 * t];
  return Math.hypot(pred[0] - measured[0], pred[1] - measured[1]);
}
export function frame(data: string, index: number, w = 24, h = 15) {
  const bytes = binary(data);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!,
    img = ctx.createImageData(w, h);
  const start = index * w * h * 3;
  if (start < 0 || start + w * h * 3 > bytes.length)
    throw Error("Missing clip frame");
  for (let i = 0; i < w * h; i++) {
    img.data[4 * i] = bytes[start + 3 * i];
    img.data[4 * i + 1] = bytes[start + 3 * i + 1];
    img.data[4 * i + 2] = bytes[start + 3 * i + 2];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}
export async function unpack() {
  const { raw, sum } = await unpackBytes();
  const book = JSON.parse(new TextDecoder().decode(raw)) as Book;
  if (
    book.format !== "drive-choices-1" ||
    book.scope !== "simulation-development"
  )
    throw Error("Unknown development book");
  return { book, sum };
}

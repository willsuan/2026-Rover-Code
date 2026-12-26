import { binary, unpackBytes } from "../archive";
import type { Point } from "../frame";
import type { V3 } from "../../src/model";

export type Matrix = [V3, V3, V3];
export type Optics = { origin: V3; axes: Matrix; focal: number };
export type Solid = { name: string; center: V3; size: V3; axes: Matrix };
export type Method = {
  state: "confirmed" | "outside" | "withheld";
  reason: string;
  radius_mm: number | null;
  frame: number | null;
};
export type Pose = {
  xy: Point;
  distance: number;
  radius: number;
  arm: "consistent" | "mismatch";
};
export type Evidence = {
  name: "native" | "relocated" | "nominal" | "moved" | "coupled" | "common";
  cameras: Optics[];
  corners: V3[][];
  images: string[];
  depth: string;
  detected: null | { code: number; pixels: Point[] }[][];
  tracking: null | {
    measured: number[];
    requested: number;
    time: number[];
    discrepancy: number[];
    votes: number;
  };
  poses: Pose[];
  methods: Record<string, Method>;
};
export type Case = {
  index: number;
  part: "matched" | "appearance";
  digest: string;
  at: number;
  goal: V3;
  links: V3[];
  link_time: number;
  marker: Point;
  truth: { xy: Point; distance: number; hit: boolean };
  solids: Solid[];
  views: Evidence[];
  bounds: {
    eye: number;
    tag: number;
    cells: number;
    bounds: [number, number, boolean][];
    disk: {
      radius: number;
      lower: number;
      upper: number;
      value: number;
      shift: Point;
    }[];
  }[];
  ink: { eye: number; tag: number; head: number; total: number }[];
  extra: null | {
    eye: number;
    tag: number;
    shift: Point;
    views: {
      image: string;
      camera: Optics;
      read: boolean;
      error: number | null;
    }[];
  };
};
type Totals = Record<
  Case["part"],
  {
    starts: number;
    table: Record<string, { accepted: number; true: number; false: number }[]>;
  }
>;
export type Book = {
  episodes: Case[];
  reports: string[];
  indices: string[];
  cells: string[];
  placement: Totals;
  servo: Totals;
  travel: Record<
    Case["part"],
    { radius: number; n: number; lower: number[] }[]
  >;
  decode: Record<
    Case["part"],
    { n: number; readable: Record<string, number[]> }
  >;
};
export type Album = Map<string, HTMLCanvasElement>;
export type Mode = "rig" | "sensors" | "goal" | "travel" | "extra";
export const describe = {
  native: "Original marks",
  relocated: "Moved marks",
  nominal: "Nominal",
  moved: "Lenses moved",
  coupled: "Shared bias",
  common: "Log biased too",
};
export const label = (a: Case) =>
  (a.part === "matched" ? "M" : "A") + String(a.index).padStart(3, "0");
export const mm = (d: number, digits = 2) => d.toFixed(digits) + " mm";
export const ratio = (a: number) =>
  a !== 0 && a < 0.0001
    ? "<0.01%"
    : a !== 1 && a > 0.9999
      ? ">99.99%"
      : (a * 100).toFixed(2) + "%";
export function verdict(m: Method, hit: boolean) {
  return m.state === "confirmed"
    ? hit
      ? "Confirmed"
      : "False confirmation"
    : m.state === "outside"
      ? hit
        ? "False miss"
        : "Outside"
      : "Withheld";
}
export const topic: Record<number, [string, string]> = {
  122: [
    "Hidden by the head",
    "Both calibrations are off by 8 mm. The original check cannot see mark 49. Switch to the moved marks to recover the placement.",
  ],
  118: [
    "A false confirmation",
    "The marks and the turret reading share a yaw error. Compare the camera verdict with the settled handle center.",
  ],
  70: [
    "The gripper disagrees",
    "All the marks have moved. A clear optical reading says the handle is inside. The independent arm check withholds the result.",
  ],
  127: [
    "A second look fails",
    "Follow mark 49 behind the tool. A fresh exposure and a 50 mm lens move both fail. Switching layouts recovers the reading.",
  ],
  83: [
    "A second look works",
    "Only a sliver of mark 48 is obscured. The extra view decodes it. That single read cannot establish a complete placement.",
  ],
  143: [
    "One source too many",
    "A held yaw request catches a false confirmation. Change only that log and the check fails with the very same camera images.",
  ],
};
export async function load() {
  const { raw, sum } = await unpackBytes();
  const src = JSON.parse(new TextDecoder().decode(raw));
  if (src.approval !== false || src.scope !== "synthetic" || src.version !== 1)
    throw Error("Unexpected source");
  const album: Album = new Map();
  const codes = Object.keys(src.album);
  const planes = new Map<string, Uint8Array>();
  await Promise.all(
    codes.map(async (id) => {
      const data = binary(src.album[id].bytes);
      const unzip = new Blob([data.buffer])
        .stream()
        .pipeThrough(new DecompressionStream("deflate"));
      const plane = new Uint8Array(await new Response(unzip).arrayBuffer());
      if (plane.length !== 640 * 640) throw Error("Invalid capture size");
      planes.set(id, plane);
    }),
  );
  await Promise.all(
    codes.map(async (id) => {
      const plane = planes.get(id)!;
      const base = src.album[id].parent;
      if (base) {
        const ref = planes.get(base)!;
        for (let i = 0; i < plane.length; i++) plane[i] ^= ref[i];
      }
      const check = Array.from(
        new Uint8Array(
          await crypto.subtle.digest("SHA-256", plane.slice().buffer),
        ),
        (b) => b.toString(16).padStart(2, "0"),
      ).join("");
      if (id !== check) throw Error("Camera evidence changed");
      const surface = document.createElement("canvas");
      surface.width = surface.height = 640;
      const ctx = surface.getContext("2d", { alpha: false })!;
      const image = ctx.createImageData(640, 640);
      for (let i = 0, j = 0; i < plane.length; i++, j += 4) {
        image.data[j] = image.data[j + 1] = image.data[j + 2] = plane[i];
        image.data[j + 3] = 255;
      }
      ctx.putImageData(image, 0, 0);
      album.set(id, surface);
    }),
  );
  delete src.album;
  return { book: src as Book, album, sum };
}

import path from "node:path";
import { embed, root } from "../embed.mjs";
import { check } from "./check.mjs";

const [
  input = path.join(root, "film/sightlines/eyes.json.gz"),
  output = path.join(root, "build/sightlines.html"),
  ...extra
] = process.argv.slice(2);
if (extra.length)
  throw Error("Expected the pinned evidence and optional HTML path");
await embed("sightlines", check, [
  input,
  "f70c14cfcdad1d0e91aaa45e583eec93ffb25df725186c0a2305ad2fdffd17ce",
  output,
]);

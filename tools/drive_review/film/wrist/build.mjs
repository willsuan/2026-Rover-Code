import path from "node:path";
import { embed, root } from "../embed.mjs";
import { check } from "./check.mjs";
const [
  input = path.join(root, "film/wrist/moves.json.gz"),
  out = path.join(root, "build/wrist.html"),
  ...extra
] = process.argv.slice(2);
if (extra.length)
  throw Error("Expected the pinned simulation and optional HTML path");
await embed("wrist", check, [
  input,
  "f9d351cc97fe72fda6261c81f2847d2c49fdcc9d3f88cca3f48a030f6cb79a07",
  out,
]);

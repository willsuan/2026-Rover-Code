import { embed } from "../embed.mjs";
import { check } from "./check.mjs";

const [tape, output, ...extra] = process.argv.slice(2);
if (!tape || !output || extra.length)
  throw Error("Provide regenerated JSON and HTML destination");
await embed("stops", check, [
  tape,
  "eb437a6041c5ffa6750f7400802140f28964aedcf9ca5df463caa770127b548b",
  output,
]);

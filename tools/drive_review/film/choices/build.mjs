import path from "node:path";
import { embed, root } from "../embed.mjs";
import { check } from "./validate.mjs";

const args = process.argv.slice(2);
await embed(
  "choices",
  check,
  args.length
    ? args
    : [
        path.join(root, "film/choices/starts.json.gz"),
        "23544fd20f48462ab1f0ddbbb1327968ace2d196cf97b099b4a1e3b1b13cecf0",
        path.join(root, "build/choices.html"),
      ],
);

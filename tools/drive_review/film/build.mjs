import path from "node:path";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { build } from "esbuild";
import { pack, sha } from "./pack.mjs";

const home = fileURLToPath(new URL("..", import.meta.url));
const config = process.argv[2],
  destination = process.argv[3];
if (!config || !destination)
  throw Error("Expected an evidence selection JSON and destination HTML");
const read = (file) => readFile(path.join(home, file), "utf8");
const record = await pack(path.resolve(config));
const data = gzipSync(JSON.stringify(record), { level: 9 }).toString("base64");
const result = await build({
  absWorkingDir: home,
  entryPoints: ["film/main.ts"],
  minify: true,
  bundle: true,
  format: "iife",
  platform: "browser",
  target: "es2022",
  legalComments: "inline",
  write: false,
  charset: "utf8",
});
const license = await read("node_modules/three/LICENSE");
const js = "/*! Three.js\n" + license + "*/\n" + result.outputFiles[0].text;
const html = (await read("film/index.html"))
  .replace("__BUNDLE__", () => data)
  .replace("/* PROGRAM */", () => js.replaceAll(/<\/script/gi, "<\\/script"));
await mkdir(path.dirname(path.resolve(destination)), { recursive: true });
await writeFile(destination, html);
console.log(
  JSON.stringify({
    html: sha(html),
    bytes: Buffer.byteLength(html),
    sources: record.sources,
  }),
);

import { build } from "esbuild";
import { gzipSync } from "node:zlib";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import path from "node:path";

const root = fileURLToPath(new URL(".", import.meta.url));
const read = (file) => readFile(path.join(root, file), "utf-8");
const file = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.join(root, "build/index.html");
const raw = await read("build/panel.json");
if (JSON.parse(raw).format !== "rover-view-1")
  throw Error("Use the drive review exporter");
const compressed = gzipSync(raw, { level: 9 }).toString("base64");
const compiled = await build({
  absWorkingDir: root,
  entryPoints: ["src/app.ts"],
  bundle: true,
  format: "iife",
  platform: "browser",
  target: "es2022",
  minify: true,
  legalComments: "inline",
  write: false,
  charset: "utf8",
});
const js = compiled.outputFiles[0].text;
const license = await read("node_modules/three/LICENSE");
const awaitedStyle = await read("style.css");
const page = (await read("index.html"))
  .replace("/* STYLE */", () => awaitedStyle)
  .replace("__DATA__", () => compressed)
  .replace(
    "/* CODE */",
    () =>
      "/*! Three.js\n" +
      license +
      "*/\n" +
      js.replaceAll(/<\/script/gi, "<\\/script"),
  );
await mkdir(path.dirname(file), { recursive: true });
await writeFile(file, page);
console.log(
  file,
  Buffer.byteLength(page),
  createHash("sha256").update(page).digest("hex"),
);

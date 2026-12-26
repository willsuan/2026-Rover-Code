import { readFile, writeFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { gzipSync, gunzipSync } from "node:zlib";
import { sha } from "./pack.mjs";

export const root = fileURLToPath(new URL("..", import.meta.url));
export async function embed(folder, check, args) {
  const [input, digest, output] = args;
  if (args.length > 3 || !input || !output || !/^[a-f0-9]{64}$/.test(digest))
    throw Error("Expected scene JSON, SHA-256 and output HTML");
  if (
    !output.toLowerCase().endsWith(".html") ||
    path.resolve(input) === path.resolve(output)
  )
    throw Error("Separate HTML destination required");
  const data = await readFile(input);
  const raw = input.endsWith(".gz")
    ? gunzipSync(data, { maxOutputLength: 12_000_000 })
    : data;
  if (sha(raw) !== digest || raw.length > 12_000_000)
    throw Error("Changed scene package");
  check(JSON.parse(raw));
  const bundle = gzipSync(raw, { level: 9 }).toString("base64");
  const js = await build({
    absWorkingDir: root,
    entryPoints: ["film/" + folder + "/main.ts"],
    format: "iife",
    bundle: true,
    minify: true,
    platform: "browser",
    target: "es2022",
    charset: "utf8",
    legalComments: "inline",
    write: false,
  });
  const license = await readFile(
    path.join(root, "node_modules/three/LICENSE"),
    "utf8",
  );
  const html = (
    await readFile(path.join(root, "film/" + folder + "/index.html"), "utf8")
  )
    .replace("__DATA__", () => bundle)
    .replace("__DIGEST__", () => digest)
    .replace("/* SCRIPT */", () =>
      ("/*! Three.js\n" + license + "*/\n" + js.outputFiles[0].text).replaceAll(
        /<\/script/gi,
        "<\\/script",
      ),
    );
  await mkdir(path.dirname(output), { recursive: true });
  await writeFile(output, html);
  console.log(folder, Buffer.byteLength(html), sha(Buffer.from(html)));
}

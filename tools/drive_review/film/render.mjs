// Capture exactly the timestamps in the offline player. No recorder clock or microphone.
import { once } from "node:events";
import { mkdir, readFile, writeFile, lstat } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { spawn } from "node:child_process";
import { parseArgs } from "node:util";
import { launch } from "../tests/browser.mjs";
import { requireThat, sha } from "./pack.mjs";

export async function open(browser, file, options = {}) {
  const url = pathToFileURL(path.resolve(file));
  if (options.export) url.searchParams.set("export", "1");
  if (options.width) url.searchParams.set("width", String(options.width));
  const page = await browser.newPage({
    viewport: {
      width: options.viewport ?? 1440,
      height: options.height ?? 900,
    },
    offline: true,
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (e) => {
    if (e.type() === "error") errors.push(e.text());
  });
  page.on("request", (r) => {
    if (r.url() !== url.href && !r.url().startsWith("data:"))
      errors.push("Unexpected external request");
  });
  await page.goto(url.href, { timeout: 120000 });
  await page.waitForFunction(
    () =>
      window.reel ||
      document.querySelector("#load").textContent.startsWith("Cannot"),
    null,
    { timeout: 120000 },
  );
  if (errors.length || !(await page.evaluate(() => Boolean(window.reel))))
    throw Error(
      [await page.locator("#load").textContent(), ...errors].join("\n"),
    );
  const info = await page.evaluate(() => {
    const { duration, timeline, fps, inputs } = window.reel;
    return { duration, timeline, fps, inputs };
  });
  return { page, errors, info };
}

export async function frame(page, time, png = false) {
  const encoded = await page.evaluate(
    ({ time, png }) => {
      const result = window.reel.show(time);
      const canvas = document.querySelector("canvas");
      return {
        result,
        data: canvas
          .toDataURL(png ? "image/png" : "image/jpeg", 0.975)
          .split(",")[1],
      };
    },
    { time, png },
  );
  return { result: encoded.result, bytes: Buffer.from(encoded.data, "base64") };
}
async function unused(file) {
  try {
    await lstat(file);
  } catch (error) {
    if (error.code === "ENOENT") return;
    throw error;
  }
  throw Error("Choose a new output name");
}

export async function encode(page, info, out, start, stop, width) {
  const { fps } = info;
  const first = Math.ceil((start * fps) / 1000),
    last = Math.ceil((stop * fps) / 1000);
  requireThat(
    start >= 0 && start < stop && stop <= info.duration && last > first,
    "Invalid cut times",
  );
  await mkdir(path.dirname(out), { recursive: true });
  await Promise.all([unused(out), unused(out + ".json")]);
  const processWriter = spawn(
    "ffmpeg",
    [
      "-n",
      "-nostdin",
      "-hide_banner",
      "-loglevel",
      "error",
      "-f",
      "image2pipe",
      "-framerate",
      String(fps),
      "-vcodec",
      "mjpeg",
      "-threads",
      "1",
      "-i",
      "pipe:0",
      "-an",
      "-vf",
      "scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p",
      "-c:v",
      "libx264",
      "-preset",
      "medium",
      "-crf",
      "15",
      "-threads",
      "2",
      "-colorspace",
      "bt709",
      "-color_primaries",
      "bt709",
      "-color_trc",
      "bt709",
      "-movflags",
      "+faststart",
      "-map_metadata",
      "-1",
      out,
    ],
    { stdio: ["pipe", "ignore", "inherit"] },
  );
  let failure = null;
  processWriter.stdin.on("error", (er) => {
    failure = er;
  });
  processWriter.on("error", (er) => {
    failure = er;
  });
  const closed = new Promise((resolve) =>
    processWriter.once("close", (code) => resolve(code)),
  );
  const log = [];
  try {
    for (let k = first; k < last; k++) {
      const { result, bytes } = await frame(page, (k * 1000) / fps);
      if (failure) throw failure;
      requireThat(bytes.length > 1000, "Blank capture");
      if (!processWriter.stdin.write(bytes)) {
        if (failure || processWriter.stdin.destroyed)
          throw failure ?? Error("Encoder stopped");
        await once(processWriter.stdin, "drain");
      }
      if (k === first || log.at(-1).name !== result.name)
        log.push({ ...result, frame: k - first });
      if ((k - first) % 60 === 0)
        console.log(k - first, "/", last - first, result.name);
    }
  } finally {
    processWriter.stdin.end();
    await closed;
  }
  if (failure) throw failure;
  requireThat((await closed) === 0, "Encoder failed");
  return {
    fps,
    width,
    height: (width * 9) / 16,
    frames: last - first,
    start_ms: (first * 1000) / fps,
    scenes: log,
  };
}
async function main() {
  const { positionals, values } = parseArgs({
    options: {
      width: { type: "string", default: "1920" },
      stills: { type: "string" },
      from: { type: "string", default: "0" },
      to: { type: "string" },
    },
    allowPositionals: true,
  });
  const [file, out] = positionals;
  requireThat(
    file && out && positionals.length === 2,
    "Expected a player file and destination",
  );
  const width = Number(values.width);
  requireThat(
    [640, 960, 1280, 1600, 1920, 2560, 3840].includes(width),
    "Unsupported width",
  );
  const player = sha(await readFile(file));
  const browser = await launch();
  try {
    const { page, errors, info } = await open(browser, file, {
      width,
      export: true,
    });
    if (values.stills) {
      await mkdir(out, { recursive: true });
      for (const item of values.stills.split(",")) {
        const time = Number(item);
        requireThat(
          Number.isFinite(time) && time >= 0 && time <= info.duration,
          "Invalid sample time",
        );
        const { result, bytes } = await frame(page, time, true);
        await writeFile(path.join(out, String(time) + ".png"), bytes);
        console.log(time, result.name, sha(bytes).slice(0, 10));
      }
    } else {
      const result = await encode(
        page,
        info,
        path.resolve(out),
        Number(values.from),
        Number(values.to ?? info.duration),
        width,
      );
      requireThat(
        sha(await readFile(file)) === player,
        "Player changed during rendering",
      );
      requireThat(!errors.length, errors.join("\n"));
      const record = {
        format: "rover-reel-render-1",
        scope: "synthetic",
        inputs: info.inputs,
        player_sha256: player,
        video_sha256: sha(await readFile(out)),
        ...result,
      };
      await writeFile(out + ".json", JSON.stringify(record, null, 2) + "\n", {
        flag: "wx",
      });
    }
    requireThat(!errors.length, errors.join("\n"));
  } finally {
    await browser.close();
  }
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await main();

import { chromium } from "playwright-core";
import { access, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { strict as assert } from "node:assert";
export const root = fileURLToPath(new URL("..", import.meta.url));
const location = new URL("../build/index.html", import.meta.url);
export async function launch(options = {}) {
  const candidates = [
    process.env.CHROME_PATH,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium-browser",
  ].filter(Boolean);
  for (const executablePath of candidates) {
    try {
      await access(executablePath);
    } catch {
      continue;
    }
    return chromium.launch({
      executablePath,
      headless: true,
      chromiumSandbox: true,
      args: [
        "--disable-background-networking",
        "--disable-component-update",
        "--no-first-run",
        ...(options.args ?? []),
      ],
    });
  }
  throw Error("Provide CHROME_PATH to an installed Chromium browser");
}
export async function load(
  browser,
  { width = 1440, height = 900, plan = false } = {},
) {
  const page = await browser.newPage({
    viewport: { width, height },
    offline: true,
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (e) => {
    if (e.type() === "error") errors.push(e.text());
  });
  page.on("request", (req) => {
    if (!req.url().startsWith("data:") && req.url() !== location.href)
      errors.push("external request " + req.url().slice(0, 90));
  });
  if (plan)
    await page.addInitScript(() => {
      const create = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (type, ...args) {
        return type === "webgl2" ? null : create.call(this, type, ...args);
      };
    });
  await page.goto(location.href);
  await page
    .locator("#desk")
    .waitFor({ state: "visible", timeout: 12000 })
    .catch(async (e) => {
      throw Error(
        [
          e.message,
          await page.locator("#startup").textContent(),
          ...errors,
        ].join("\n"),
      );
    });
  await page.evaluate(
    () =>
      new Promise((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(resolve)),
      ),
  );
  assert.deepEqual(errors, []);
  return { page, errors };
}
export async function snapshot(page, name) {
  await mkdir(path.join(root, "build/shots"), { recursive: true });
  await page.screenshot({
    path: path.join(root, "build/shots", name + ".png"),
    fullPage: true,
  });
}

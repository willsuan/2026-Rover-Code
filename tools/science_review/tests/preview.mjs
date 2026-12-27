import { launch } from "../../drive_review/tests/browser.mjs";
import { mkdir, readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const base = new URL("../build/index.html", import.meta.url);
const dest = fileURLToPath(new URL("../build/shots/", import.meta.url));
await mkdir(dest, { recursive: true });
const browser = await launch();
try {
  const page = await browser.newPage({ offline: true });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (r.url().split("#")[0] !== base.href && !r.url().startsWith("data:")) errors.push(r.url());
  });
  page.on("console", (e) => {
    if (e.type() === "error") errors.push(e.text());
  });
  for (const [name, width, height] of [
    ["laptop", 1366, 896],
    ["phone", 390, 844],
    ["compact", 768, 850],
  ]) {
    await page.setViewportSize({ width, height });
    for (const [section, selector] of [
      ["lab/mixtures", "#mainPlot svg"],
      ["lab/minerals", "#mineralPlot svg"],
      ["lab/library", "#catalogPlot svg"],
      ["lab/water", "#waterSvg"],
      ["lab/streams", "#streamPlot svg"],
      ["lab/coastal", "#coastPlot svg"],
      ["lab/fields", ".fieldtable"],
      ["desk", "#plotabsorbance svg"],
      ["debrief", ".debriefitem"],
      ["studies", ".paper"],
    ]) {
      await page.goto(base.href + "#" + section);
      await page
        .locator(selector)
        .first()
        .waitFor({ state: "visible", timeout: 3000 })
        .catch(async (err) => {
          console.log(
            "Preview failed",
            section,
            errors,
            (await page.locator("main").innerText()).slice(0, 150),
          );
          throw err;
        });
      await page.evaluate(
        () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
      );
      const issues = await page.evaluate(() => ({
        width: document.documentElement.scrollWidth,
        long: document.documentElement.scrollHeight > 4900,
        blankCharts: Array.from(document.querySelectorAll(".plotstage svg")).filter(
          (c) => c.getBoundingClientRect().width < 210 || c.querySelectorAll("path").length < 1,
        ).length,
        title: document.querySelector("h1").innerText,
      }));
      console.log(name, section, issues);
      assert.ok(issues.width <= width + 1);
      assert.equal(issues.blankCharts, 0);
      assert.equal(issues.long, false);
      await page.screenshot({
        path: dest + name + "-" + section.split("/").pop() + ".png",
        fullPage: true,
      });
    }
  }
  // Exercise the standard-library build with each optional export omitted.
  if (process.env.CHECK_SMALL_BUILDS) {
    for (const [name, labTitle] of [
      ["empty", "Optional research data"],
      ["base", "Does it travel?"],
    ]) {
      const small = await browser.newPage({ offline: true });
      const file = new URL("../build/" + name + ".html", import.meta.url);
      await readFile(file);
      small.on("pageerror", (e) => errors.push(e.message));
      small.on("request", (r) => {
        if (!r.url().startsWith(file.href) && !r.url().startsWith("data:")) errors.push(r.url());
      });
      await small.goto(file.href);
      await small.locator("#plotabsorbance svg").waitFor({ timeout: 4000 });
      await small.locator('nav a[href="#lab"]').click();
      await small.getByRole("heading", { name: labTitle, exact: true }).waitFor({ timeout: 2500 });
      await small.close();
      console.log(name, "workspace passed");
    }
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}

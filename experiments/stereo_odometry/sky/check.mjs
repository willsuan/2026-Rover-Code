// Browser regression for the measured public-data comparison, run after profile.py.
import { strict as assert } from "node:assert";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { launch } from "../../../tools/drive_review/tests/browser.mjs";

const url = pathToFileURL(resolve(process.argv[2])).href;
const browser = await launch();
try {
  const issues = [];
  const page = await browser.newPage({
    viewport: { width: 1280, height: 920 },
    offline: true,
  });
  page.on("pageerror", (e) => issues.push(e.message));
  page.on("console", (e) => {
    if (e.type() === "error") issues.push(e.text());
  });
  page.on("request", (r) => {
    if (r.url() !== url) issues.push("Unexpected request");
  });
  await page.goto(url);
  const text = (id) => page.locator("#" + id).innerText({ timeout: 3000 });
  assert.deepEqual(issues, []);
  assert.equal(await text("v-steady"), "0.847 m");
  assert.equal(await text("v-vision"), "9.647 m");
  if (process.argv[3])
    await page.screenshot({
      path: resolve(process.argv[3], "recorded.png"),
      fullPage: true,
    });
  await page.click("#next");
  assert.match(await text("conclusion"), /farther/);
  assert.equal(await text("v-steady"), "2.991 m");
  await page.click("#back");
  await page.press("#point", "Home");
  assert.equal(await text("v-steady"), "0.000 m");
  await page.click("#ahead");
  assert.match(await text("clock"), / 1 \/ 819/);
  await page.press("#point", "End");
  assert.equal(await text("v-steady"), "2.991 m");
  const trials = await page.evaluate(() => {
    const $ = (id) => document.getElementById(id);
    function option(id, value) {
      $(id).value = value;
      $(id).dispatchEvent(new Event("change"));
    }
    const options = (id) => Array.from($(id).options, (o) => o.value);
    let count = 0;
    for (const route of options("route")) {
      option("route", route);
      for (const reader of options("reader")) {
        option("reader", reader);
        for (const test of options("trial")) {
          option("trial", test);
          for (const metric of options("metric")) {
            option("metric", metric);
            if (/NaN|undefined|Infinity/.test(document.body.innerText))
              throw Error("Invalid number");
            const values = Array.from(
              $("values").querySelectorAll("b"),
              (b) => b.innerText,
            );
            if (test === "no_vectors" && new Set(values).size !== 1)
              throw Error("Blind disagreement");
            const rows = $("scores").rows;
            if (
              rows.length !== 4 ||
              values.some(
                (v, i) => parseFloat(v) !== Number(rows[i].cells[3].innerText),
              )
            )
              throw Error("Endpoint disagreement");
            count++;
          }
        }
      }
    }
    return count;
  });
  assert.equal(trials, 48);
  await page.click("#next");
  for (const width of [1280, 920, 650, 390, 320]) {
    await page.setViewportSize({ width, height: 840 });
    await page.evaluate(
      () =>
        new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
        ),
    );
    assert.equal(
      await page.evaluate(() => document.documentElement.scrollWidth),
      width,
    );
    if (process.argv[3] && [1280, 390].includes(width))
      await page.screenshot({
        path: resolve(process.argv[3], `bias-${width}.png`),
        fullPage: true,
      });
    await page.locator("#plot").click({ position: { x: 46, y: 128 } });
    assert.ok(Number(await page.inputValue("#point")) < 100);
    await page.press("#point", "End");
  }
  assert.match(await text("unaltered"), /0\.204 m/);
  await page.click("#clear");
  assert.equal(await text("v-steady"), "0.204 m");
  assert.equal(await page.inputValue("#point"), "819");
  assert.ok(await page.locator("#original").isHidden());
  assert.deepEqual(issues, []);
  console.log(
    "48 measured combinations, 5 widths, no external requests, pointer and keyboard checks passed",
  );
} finally {
  await browser.close();
}

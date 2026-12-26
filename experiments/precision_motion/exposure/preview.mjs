// Run only against the generated standalone file, without network access.
import assert from "node:assert/strict";
import path from "node:path";
import { mkdir } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import { launch } from "../../../tools/drive_review/tests/browser.mjs";

const [, , source, directory] = process.argv;
if (!source) throw Error("Provide the generated review HTML path");
const url = pathToFileURL(path.resolve(source)).href;
if (directory) await mkdir(directory, { recursive: true });
const browser = await launch({ args: ["--disable-gpu"] });

async function check(width, height) {
  const page = await browser.newPage({
    viewport: { width, height },
    offline: true,
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (e) => {
    if (e.type() === "error") errors.push(e.text());
  });
  page.on("request", (r) => {
    if (r.url() !== url && !r.url().startsWith("data:"))
      errors.push("Unexpected request");
  });
  await page.goto(url);
  const ready = async () =>
    page.locator('#desk[data-ready="true"]').waitFor({ state: "visible" });
  await ready();
  const text = async (id) => page.locator("#" + id).innerText();
  const snap = async (label) => {
    const overflow = await page.evaluate(() => ({
      body: document.body.scrollWidth - window.innerWidth,
      cards: [...document.querySelectorAll("section,aside,.compare")].map(
        (el) => el.scrollWidth - el.clientWidth,
      ),
    }));
    assert.ok(
      overflow.body <= 1 && overflow.cards.every((x) => x <= 1),
      JSON.stringify(overflow),
    );
    if (directory)
      await page.screenshot({
        path: path.join(directory, label + "-" + width + ".png"),
        fullPage: true,
      });
  };
  const choose = async (label) => {
    if (await page.locator("#select").isVisible()) {
      await page.selectOption("#select", { label });
    } else {
      await page.getByRole("button", { name: label, exact: true }).click();
    }
    await ready();
  };
  await snap("glare");
  const focus = await text("clock");
  await page.locator("#seek").focus();
  await page.keyboard.press("Home");
  assert.equal(await text("clock"), "0.0 s");
  await page.click("#forward");
  assert.equal(await text("clock"), "0.1 s");
  await page.click("#back");
  assert.equal(await text("clock"), "0.0 s");
  await page.click("#event");
  assert.equal(await text("clock"), focus);
  await page.click("#right");
  await ready();
  assert.equal(await page.getAttribute("#right", "aria-pressed"), "true");
  await page.click("#left");
  await ready();
  const adapted = await text("after");
  for (const name of ["keyframe", "sticky", "always", "uniform", "stacked"]) {
    await page.selectOption("#reference", name);
    assert.equal(await text("after"), adapted);
  }
  await page.check("#bound");
  await choose("Sweep");
  await snap("sweep");
  await choose("Blank");
  const endpoint = await text("after");
  assert.equal(await text("trace"), "Rejected");
  assert.equal(await text("processedText"), "Unusable pair");
  await choose("Missing");
  assert.equal(await text("after"), endpoint);
  assert.equal(await text("trace"), "Unavailable");
  assert.equal(await text("sourceText"), "No pair delivered");
  await snap("missing");
  await choose("Clean");
  await page.locator("#seek").focus();
  await page.keyboard.press("Home");
  await page.selectOption("#rate", "0.5");
  await page.click("#playButton");
  await page.waitForFunction(
    () => document.getElementById("clock").textContent !== "0.0 s",
  );
  await page.click("#playButton");
  await page.click("#about");
  assert.equal(await page.locator("dialog").isVisible(), true);
  await page.keyboard.press("Escape");
  assert.equal(await page.locator("dialog").isVisible(), false);
  const labels = await page.locator("#select option").allTextContents();
  assert.equal(labels.length, 9);
  for (const name of ["Typical", "Veil", "Obstruction", labels[8]])
    await choose(name);
  await snap("adverse");
  assert.deepEqual(errors, []);
  console.log(width, height, "passed");
  await page.close();
}

try {
  for (const [width, height] of [
    [1440, 900],
    [1180, 760],
    [820, 950],
    [390, 844],
    [320, 640],
  ]) {
    await check(width, height);
  }
} finally {
  await browser.close();
}

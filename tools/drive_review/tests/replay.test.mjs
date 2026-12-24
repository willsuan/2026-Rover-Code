import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { launch, load } from "./browser.mjs";

let browser;
before(async () => {
  browser = await launch();
});
after(async () => {
  if (browser) await browser.close();
});
const read = (p, key) => p.locator("#" + key).textContent();
async function scrub(page, value) {
  await page.locator("#scrub").evaluate((el, v) => {
    el.value = String(v);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }, value);
}
async function switchCase(p, i) {
  if (await p.locator("#tabs").isVisible())
    await p.locator("#tabs button").nth(i).click();
  else await p.locator("#case").selectOption(String(i));
}
async function selectPlot(p, name) {
  await p.locator("#plot").selectOption(name);
}

test("the offline 3D bundle replays both surveys, at the same instant", async (t) => {
  const { page: p, errors } = await load(browser);
  t.after(() => p.close());
  assert.equal(await p.locator("#views").isVisible(), true);
  assert.equal(await read(p, "title"), "A narrow pass");
  assert.equal(await read(p, "result"), "Stop verified");
  await p.locator("#compare").click();
  assert.equal(await read(p, "other"), "Map-guided");
  assert.equal(await read(p, "delta"), "27.4 mm apart · 0.3°");
  await scrub(p, 5070);
  assert.equal(await read(p, "delta"), "16.3 mm apart · 0.4°");
  assert.equal(await read(p, "clock"), "5.070");
  assert.equal(await read(p, "sample"), "5.060 s");
  await p.locator("#two button").last().click();
  assert.equal(await read(p, "result"), "Suspension contact");
  assert.equal(await read(p, "clock"), "5.070");
  assert.match(await read(p, "caption"), /rear left/);
  assert.equal(await read(p, "other"), "Camera-guided");
  await p.locator("#prev").click();
  assert.equal(await read(p, "clock"), "5.060");
  assert.equal(await p.locator("#caption").isVisible(), false);
  await p.locator("#next").click();
  assert.equal(await read(p, "clock"), "5.080");
  await p.locator("#inspect").click();
  assert.match(await read(p, "details"), /5\.080 s/);
  await p.locator("#details img").last().waitFor();
  const valid = await p.locator("#details img").evaluateAll(async (imgs) => {
    await Promise.all(imgs.map((i) => i.decode()));
    return imgs.map((i) => [i.naturalWidth, i.naturalHeight]);
  });
  assert.deepEqual(valid, Array(3).fill([640, 400]));
  await p.keyboard.press("Escape");
  await p.locator("#two button").first().click();
  assert.equal(await read(p, "clock"), "5.080");
  assert.equal(await read(p, "result"), "Stop verified");
  assert.deepEqual(errors, []);
});

test("sub-tick impact, 20 ms endpoint, branch reset and playback", async (t) => {
  const { page: p, errors } = await load(browser);
  t.after(() => p.close());
  await switchCase(p, 1);
  assert.equal(await read(p, "clock"), "5.708");
  assert.equal(await read(p, "sample"), "5.700 s");
  assert.equal(await read(p, "floor-note"), "Near tire faded");
  assert.equal(await p.locator("#chart-key b").first().textContent(), "96.9");
  await p.keyboard.press("Shift+ArrowLeft");
  assert.equal(await read(p, "clock"), "5.706");
  assert.equal(await p.locator("#caption").isVisible(), false);
  assert.equal(await p.locator("#chart-key b").first().textContent(), "0.0");
  await p.keyboard.press("Shift+ArrowRight");
  assert.equal(await p.locator("#chart-key b").first().textContent(), "96.9");
  await p.keyboard.press("ArrowRight");
  assert.equal(await read(p, "clock"), "5.720");
  assert.equal(await p.locator("#chart-key b").first().textContent(), "0.0");
  await p.keyboard.press("e");
  assert.match(await read(p, "details"), /Missed/);
  await p.locator("#details button").first().click();
  assert.equal(await read(p, "clock"), "5.708");
  await p.locator("#exact").click();
  await p.locator("#paths").click();
  assert.equal(await p.locator("#route-key").isVisible(), false);
  for (const v of ["follow", "overhead", "link", "orbit"]) {
    const btn = p.locator('[data-view="' + v + '"]');
    await btn.click();
    assert.equal(await btn.getAttribute("aria-pressed"), "true");
  }
  await p.locator("#focus").click();
  assert.equal(await p.locator("#side").isVisible(), false);
  await p.keyboard.press("Escape");
  assert.equal(await p.locator("#side").isVisible(), true);
  await switchCase(p, 2);
  assert.equal(await read(p, "clock"), "6.570");
  await p.locator("#compare").click();
  await scrub(p, 8200);
  assert.equal(await read(p, "other"), "Original requests");
  assert.equal(await read(p, "delta"), "310.3 mm apart · 21.0°");
  await p.locator("#jumps button").nth(1).click();
  assert.equal(await read(p, "clock"), "5.000");
  for (const v of [
    "linear",
    "linear_late",
    "reach",
    "original",
    "reach_late",
  ]) {
    await p.locator("#run").selectOption(v);
    assert.equal(await read(p, "clock"), "5.000");
    assert.equal(
      await read(p, "result"),
      v === "reach_late" ? "Suspension contact" : "Goal missed",
    );
  }
  await p.locator("#rate").selectOption("2");
  await p.locator("#play-toggle").click();
  await p.waitForFunction(
    () => Number(document.querySelector("#clock").textContent) > 5.1,
  );
  await p.locator("#play-toggle").click();
  assert.equal(
    await p.locator("#play-toggle").getAttribute("aria-label"),
    "Play",
  );
  await scrub(p, 8178);
  await p.locator("#play-toggle").click();
  await p.waitForFunction(
    () => document.querySelector("#clock").textContent === "8.200",
  );
  assert.equal(await p.locator("#next").isDisabled(), true);
  assert.equal(
    await p.locator("#play-toggle").getAttribute("aria-label"),
    "Play",
  );
  assert.deepEqual(errors, []);
});

test("rest window, unobserved target, controls and fallback without WebGL", async (t) => {
  const { page: p, errors } = await load(browser, { plan: true });
  t.after(() => p.close());
  assert.equal(await p.locator("#fallback").isVisible(), true);
  assert.equal(await p.locator("#views").isVisible(), false);
  await switchCase(p, 3);
  assert.equal(await read(p, "result"), "Rest check failed");
  assert.equal(await p.locator("#scrub").getAttribute("min"), "7200");
  assert.match(await read(p, "load-note"), /Sphere/);
  await p.locator("#inspect").click();
  assert.match(await read(p, "details"), /32.98 mm\/s/);
  await p.locator("#hide-dialog").click();
  await p.locator("#two button").last().click();
  assert.equal(await read(p, "result"), "Stop verified");
  await p.keyboard.press("Home");
  assert.equal(await read(p, "clock"), "0.000");
  assert.equal(await p.locator("#prev").isDisabled(), true);
  assert.equal(await p.locator("#plot").inputValue(), "motion");
  for (const plot of ["force", "effort", "motion", "demand", "rest"]) {
    await selectPlot(p, plot);
    assert.ok(!(await read(p, "chart-key")).includes("NaN"));
  }
  assert.equal(await read(p, "clock"), "7.200");
  await p.locator("#plot").blur();
  await p.keyboard.press("End");
  assert.equal(await read(p, "clock"), "8.200");
  await selectPlot(p, "motion");
  assert.match(await read(p, "chart-key"), /Requested—/);
  await p.locator("#plot").blur();
  await p.keyboard.press("1");
  assert.equal(await read(p, "result"), "Stop verified");
  const canvas = await p.locator("#world").evaluate((el) => {
    const k = el.getContext("2d");
    const data = k.getImageData(0, 0, el.width, el.height).data;
    const seen = new Set();
    for (let i = 0; i < data.length; i += 32) seen.add(data[i]);
    return seen.size;
  });
  assert.ok(canvas > 15);
  assert.deepEqual(errors, []);
});

test("all cases and branch controls remain on screen on phone and laptop", async (t) => {
  const { page: p, errors } = await load(browser);
  t.after(() => p.close());
  for (const [width, height] of [
    [320, 700],
    [390, 844],
    [768, 1024],
    [905, 740],
    [1024, 768],
    [1152, 720],
    [1280, 800],
    [1440, 900],
    [1920, 1080],
  ]) {
    await p.setViewportSize({ width, height });
    for (let i = 0; i < 4; i++) {
      await switchCase(p, i);
      const bad = await p.evaluate(() => {
        let offenders = [];
        if (document.documentElement.scrollWidth > innerWidth)
          offenders.push("body");
        for (const s of [
          ".transport",
          "#chart",
          "#two",
          "#many",
          "#tabs",
          ".top",
          ".stage-top",
          ".values",
          ".chart-options",
          "#stage",
        ]) {
          const el = document.querySelector(s);
          const b = el.getBoundingClientRect();
          if (b.width && (b.x < -0.5 || b.right > innerWidth + 0.5))
            offenders.push(s);
        }
        const a = document.querySelector("#views").getBoundingClientRect();
        const b = document.querySelector(".modifiers").getBoundingClientRect();
        if (a.width && a.right > b.left) offenders.push("overlapping cameras");
        if (
          document.querySelector(".stage-top").scrollWidth >
          document.querySelector(".stage-top").clientWidth + 1
        )
          offenders.push("camera overflow");
        return offenders;
      });
      assert.deepEqual(bad, [], width + "px, case " + i);
    }
  }
  assert.deepEqual(errors, []);
});

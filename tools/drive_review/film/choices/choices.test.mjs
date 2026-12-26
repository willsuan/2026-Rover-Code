// Run against a built book. The page must work with all networking disabled.
import { readFile } from "node:fs/promises";
import path from "node:path";
import { test } from "node:test";
import { strict as assert } from "node:assert";
import { gunzipSync } from "node:zlib";
import { open, frame } from "../render.mjs";
import { launch } from "../../tests/browser.mjs";
import { check } from "./validate.mjs";

const location = process.env.CHOICES_FILE || "build/choices.html";
const options = {
  timeout: 150000,
};

test("sealed drives, targeting and sensor identity", options, async () => {
  const body = await readFile(path.resolve(location), "utf8");
  const encoded = body.match(
    /data-hash="[a-f0-9]{64}"[^>]*>\s*([A-Za-z0-9+/=]{500,})/,
  );
  assert.ok(encoded);
  const book = JSON.parse(gunzipSync(Buffer.from(encoded[1], "base64")));
  check(book);
  function reject(obj, key, value) {
    const before = obj[key];
    obj[key] = value;
    try {
      assert.throws(() => check(book));
    } finally {
      obj[key] = before;
    }
  }
  const d = book.cards[0];
  reject(d, "part", "test");
  reject(d.options[1], "slot", 3);
  reject(d.options[3].contact, "ms", 123);
  reject(d.options[4], "measured", d.camera);
  reject(d.options[3].poses[0], 0, -20);
  reject(d.options[3].poses[12], 4, 2);
  reject(d.options[3].path[6], 0, -5);
  reject(d.options[3].path[9], 2, 1.2);
  reject(d.options[3], "peak", -1);
  reject(d.fixture.parts[0], "kind", "unknown");
  reject(d.disagreement[2], 0, -0.1);
  reject(book.goals[1], 1, -0.5);
  if (d.generated) {
    reject(d.generated, "draw", 1);
    reject(d.generated, "mean", d.camera);
    reject(book.evidence, "generator", "0".repeat(64));
  }
  if (d.predictions.sadl.guard) {
    const g = d.predictions.sadl.guard;
    reject(g.options, 0, !g.options[0]);
    reject(g, "status", "unknown");
    reject(g, "threshold", Number.NaN);
  }
  reject(d.predictions.sadl.score, 2, 2);
  reject(book.cards[4].predictions.sadl.raw.endpoint, 0, 0);
  reject(book.evidence, "restored", "0".repeat(64));
});

test(
  "compare controls, exact strike, replays, camera tiles and small screens",
  options,
  async () => {
    const browser = await launch();
    try {
      const { page, errors, info } = await open(browser, location, {
        width: 960,
      });
      const click = (q) => page.locator(q).click();
      const txt = (q) => page.locator(q).innerText();
      const seek = async (n) =>
        page.locator("#seek").evaluate((el, n) => {
          el.value = n;
          el.dispatchEvent(new Event("input"));
        }, n);
      assert.equal(await page.locator("#menu button").count(), 7);
      assert.deepEqual(
        await page.locator("#menu button strong").allTextContents(),
        Array.from("GFEDCBA"),
      );
      assert.equal(await page.locator("#case option").count(), 5);
      assert.equal(await page.locator("#goal option").count(), 5);
      const mask = page.locator("#guard");
      if (await mask.count()) await mask.uncheck();
      assert.equal(await txt("#state"), "Pick C");
      await click("#menu button:nth-child(4)");
      assert.equal(await txt("#risk"), "96.5%");
      await seek(1363);
      assert.equal(await txt("#result"), "Rolling");
      await seek(1364);
      assert.equal(await txt("#result"), "Strike");
      await click("#jump");
      assert.equal(await txt("#clock"), "1.364 s");
      assert.equal(
        await page.locator("[data-view=contact]").getAttribute("aria-pressed"),
        "true",
      );
      await click("#next");
      assert.equal(await txt("#state"), "Pick C");
      await click(".controls button:nth-child(3)");
      assert.equal(await txt("#state"), "Pick B");
      await page.locator("#model").selectOption("paired");
      assert.equal(await page.locator(".controls button:disabled").count(), 2);
      await page.locator("#goal").selectOption("4");
      await page.locator("#case").selectOption("4");
      assert.equal(await txt("#state"), "Hold");
      assert.ok(await page.locator("#chosen").isDisabled());
      await click("#menu button:nth-child(6)");
      assert.equal(await txt("#state"), "Hold");
      await click("#clips .filmstrip:last-child button:last-child");
      assert.equal(await txt("#result"), "No strike");
      assert.match(await txt("#error"), /mm/);
      assert.equal(
        await page.locator(".filmstrip").count(),
        info.inputs.generator ? 4 : 2,
      );
      await click("#about");
      assert.ok(await page.locator("dialog").isVisible());
      await page.keyboard.press("Escape");
      for (const [width, height] of [
        [1440, 920],
        [1024, 768],
        [768, 920],
        [390, 844],
        [320, 568],
      ]) {
        await page.setViewportSize({ width, height });
        const result = await page.evaluate(() => ({
          width: document.documentElement.scrollWidth,
          clipped: [
            ...document.querySelectorAll(
              "article,aside,.playbar,.group,#menu,.tools",
            ),
          ]
            .filter((el) => el.scrollWidth > el.clientWidth + 1)
            .map((el) => el.className || el.id || el.tagName),
        }));
        assert.equal(result.width, width);
        assert.deepEqual(result.clipped, [], JSON.stringify({ width, result }));
      }
      await click("#cinema");
      await page.waitForTimeout(100);
      await page.keyboard.press("Escape");
      assert.equal(await txt("#state"), "Hold");
      assert.equal(await txt("#result"), "No strike");
      const bytes = await frame(page, 4200, true);
      const frames = new Set();
      for (const shot of info.timeline) {
        const r = await frame(page, shot.at + 0.88 * shot.length, true);
        assert.equal(r.result.name, shot.name);
        assert.ok(r.bytes.length > 10000);
        frames.add(r.bytes.toString("base64").slice(-100));
      }
      assert.equal(frames.size, info.timeline.length);
      assert.deepEqual((await frame(page, 4200, true)).bytes, bytes.bytes);
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
    }
  },
);

import { readFile } from "node:fs/promises";
import { strict as assert } from "node:assert";
import { test } from "node:test";
import { gunzipSync } from "node:zlib";
import { sha } from "../pack.mjs";
import { check } from "./check.mjs";
import { open, frame } from "../render.mjs";
import { launch } from "../../tests/browser.mjs";

const file = process.env.WRIST_FILE || "build/wrist.html";
const archive = gunzipSync(
  await readFile(new URL("./moves.json.gz", import.meta.url)),
);
const t = JSON.parse(archive);
const timeout = 180000;

test("one grip per start, actual final poses and the withheld pickup", async () => {
  check(t);
  const body = await readFile(file, "utf8");
  const input = body.match(
    /data-hash="([a-f0-9]{64})"[^>]*>\s*([A-Za-z0-9+/=]{500,})/,
  );
  assert.equal(input[1], sha(archive));
  assert.deepEqual(gunzipSync(Buffer.from(input[2], "base64")), archive);
  const [a, b, , , miss, declined] = t.cases;
  assert.equal(a.head.at(-1)[0], 3710);
  assert.equal(a.trace[a.proposals.guarded.id].duration, 8812);
  assert.equal(a.trace[a.proposals.fixed.id].duration, 8650);
  assert.equal(b.proposals.guarded.id, b.proposals.fixed.id);
  assert.ok(b.veto && miss.veto && declined.held);
  assert.equal(Object.keys(miss.trace).length, 1);
  assert.equal(t.totals.negative.n, 72);
  const reject = (o, k, v) => {
    const original = o[k];
    o[k] = v;
    try {
      assert.throws(() => check(t));
    } finally {
      o[k] = original;
    }
  };
  const r = a.trace[a.proposals.guarded.id];
  reject(r, "error", 0);
  reject(r.tail.at(-1), 9, 0.29);
  reject(r.tail[2], 0, 150000);
  reject(r.tail[1], 27, 99);
  reject(a, "table", 0.42);
  reject(a.proposals.guarded, "forecast", 3);
  reject(a.sweep[21], "turn", -0.1);
  reject(a.zones[r.zone], "boxes", [[-40, -40, 40, 40]]);
  reject(t.totals.matched.rows.guarded, "at5", 192);
  reject(declined, "held", false);
  reject(t, "radius", 50);
});
test(
  "all measured strategies, common times, controls and small screens",
  { timeout },
  async () => {
    const browser = await launch();
    try {
      const { page, errors, info } = await open(browser, file, { width: 960 });
      assert.equal(info.duration, 50400);
      assert.equal(info.timeline.length, 10);
      assert.equal(info.inputs.arm, sha(archive));
      assert.equal(await page.locator("#sweep button").count(), 41);
      await page.locator("#sweep button").nth(15).focus();
      await page.keyboard.press("ArrowRight");
      assert.match(await page.locator("#probe").textContent(), /−0\.20 rad/);
      await page.keyboard.press("End");
      assert.match(await page.locator("#probe").textContent(), /\+1\.00 rad/);
      const choices = ["fixed", "guarded", "coarse", "fine", "limited"];
      for (const [i, entry] of t.cases.entries()) {
        await page.selectOption("#scene", String(i));
        if (entry.held) {
          assert.ok(await page.locator("#play").isDisabled());
          assert.ok(await page.locator("#declined").isVisible());
          assert.equal(await page.locator("#clock").textContent(), "—");
          continue;
        }
        for (const [j, k] of choices.entries()) {
          await page.locator("#policy button").nth(j).click();
          const x = entry.proposals[k];
          assert.equal(
            await page.locator("#result").textContent(),
            entry.trace[x.id].error.toFixed(2) + " mm",
          );
          assert.equal(
            await page.locator("#prior").textContent(),
            x.forecast.toFixed(2) + " mm",
          );
        }
        await page.getByRole("button", { name: "Branch", exact: true }).click();
        assert.equal(
          await page.locator("#seek").inputValue(),
          String(entry.head.at(-1)[0]),
        );
        for (const view of [
          "overhead",
          "follow",
          "search",
          "bench",
          "compare",
        ]) {
          await page.locator('[data-view="' + view + '"]').click();
          assert.equal(
            await page.locator("#seek").isDisabled(),
            view === "search",
          );
        }
        await page
          .getByRole("button", { name: "Settled", exact: true })
          .click();
      }
      await page.selectOption("#scene", "0");
      await page.click("#play");
      await page.waitForFunction(
        () => document.querySelector("#seek").valueAsNumber < 8600,
      );
      await page.click("#play");
      assert.equal(await page.locator("#play").textContent(), "Play");
      for (const width of [320, 390, 768, 912, 1280, 1680]) {
        await page.setViewportSize({ width, height: 880 });
        const w = await page.evaluate(
          () => document.documentElement.scrollWidth,
        );
        assert.ok(w <= width, "Page wider than " + width + " at " + w);
      }
      await page.click("#cinema");
      await page.locator("#chapters button").nth(4).click();
      assert.equal(await page.locator("#clock").textContent(), "18.400 s");
      await page.click("#cinema");
      assert.ok(await page.locator("#context").isVisible());
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
    }
  },
);
test(
  "repeatable film chapters and independent display time",
  { timeout },
  async () => {
    const browser = await launch();
    try {
      const { page, info, errors } = await open(browser, file, {
        width: 640,
        export: true,
      });
      const pictures = new Set();
      for (const shot of info.timeline) {
        const { result, bytes } = await frame(
          page,
          shot.at + shot.length / 2,
          true,
        );
        assert.equal(result.name, shot.name);
        assert.ok(bytes.length > 8000);
        pictures.add(sha(bytes));
      }
      assert.equal(pictures.size, info.timeline.length);
      const at = async (ms) => frame(page, ms, true);
      const compare = await at(19900);
      assert.equal(compare.result.measured_ms, 4960);
      assert.equal((await at(27100)).result.measured_ms, 8812);
      assert.equal((await at(46000)).result.measured_ms, null);
      assert.equal(sha((await at(19900)).bytes), sha(compare.bytes));
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
    }
  },
);

import { readFile } from "node:fs/promises";
import { gunzipSync } from "node:zlib";
import { strict as assert } from "node:assert";
import { test } from "node:test";
import { launch } from "../../tests/browser.mjs";
import { open, frame } from "../render.mjs";
import { check } from "./check.mjs";
import { sha } from "../pack.mjs";
const file = process.env.STOPS_FILE || "build/stops.html";
const timeout = 160000;
test(
  "sealed grid, command and sub-frame event clocks",
  { timeout },
  async () => {
    const body = await readFile(file, "utf8");
    const found = body.match(
      /data-hash="([a-f0-9]{64})"[^>]*>\s*([A-Za-z0-9+/=]{500,})/,
    );
    assert.ok(found);
    const raw = gunzipSync(Buffer.from(found[2], "base64"));
    assert.equal(sha(raw), found[1]);
    const a = JSON.parse(raw);
    check(a);
    function reject(v, k, bad) {
      const old = v[k];
      v[k] = bad;
      try {
        assert.throws(() => check(a));
      } finally {
        v[k] = old;
      }
    }
    const [b, d] = a.cases,
      cut = b.runs[1];
    reject(cut.requests[165], 1, 0.011);
    reject(cut.requests[200], 0, 0.001);
    reject(cut.poses[169], 3, -1);
    reject(cut, "travel", 0);
    reject(cut.servo, 0, 3500);
    reject(d.runs[1].impacts[0], "ms", 3560);
    reject(b.signal, "ms", 3380);
    reject(
      a.grid.rows.find(
        (r) => r.change === "baseline" && r.step === 2 && r.road === "B/129",
      ).delays,
      0,
      3802,
    );
    reject(a, "threshold", 99);
  },
);

test(
  "same clock supports both outcomes, grid and film with no network",
  { timeout },
  async () => {
    const browser = await launch();
    try {
      const { page, errors, info } = await open(browser, file, { width: 960 });
      const click = (s) => page.locator(s).click();
      const txt = (s) => page.locator(s).innerText();
      const disabled = (s) => page.locator(s).isDisabled();
      const pressed = async (s) =>
        assert.equal(
          await page.locator(s).getAttribute("aria-pressed"),
          "true",
        );
      const seek = (t) =>
        page.locator("#seek").evaluate((node, v) => {
          node.value = String(v);
          node.dispatchEvent(new Event("input"));
        }, t);
      assert.equal(info.duration, 40100);
      assert.equal(info.timeline.length, 8);
      assert.equal(await txt("#time"), "3.400 s");
      assert.ok(await disabled("#rightHit"));
      await click("#leftHit");
      await pressed('[data-angle="link"]');
      const left = "#stats tr:last-child td:nth-child(2)",
        right = "#stats tr:last-child td:nth-child(3)";
      assert.equal(await txt(left), "3.802 s");
      assert.equal(await txt(right), "—");
      await seek(3801);
      assert.equal(await txt(left), "—");
      await click("#delays button:nth-child(3)");
      assert.ok(!(await disabled("#rightHit")));
      await click("#rightHit");
      assert.equal(await txt("#time"), "3.816 s");
      assert.equal(await txt(left), "3.802 s");
      assert.equal(await txt(right), "3.816 s");
      await page.locator("#road").selectOption("1");
      assert.ok(await disabled("#leftHit"));
      await click("#rightHit");
      assert.equal(await txt("#time"), "3.558 s");
      assert.equal(await txt(left), "—");
      assert.equal(await txt(right), "3.558 s");
      await click("[data-angle=plan]");
      await page.locator("#shells").check();
      await seek(8200);
      assert.equal(await txt("#stats tr:first-child td:nth-child(3)"), "—");
      for (const step of ["1", "4", "2"]) {
        await page.locator("#step").selectOption(step);
        for (const name of await page
          .locator("#change option")
          .evaluateAll((x) => x.map((q) => q.value))) {
          await page.locator("#change").selectOption(name);
          assert.equal(await page.locator(".marks button").count(), 31);
        }
      }
      assert.match(await txt("#scan"), /19 of 31/);
      await click(".marks button:nth-child(4)");
      assert.match(await txt("#cell"), /60 ms.*No strike/);
      await page.locator(".marks button:nth-child(4)").press("ArrowRight");
      assert.match(await txt("#cell"), /80 ms.*Strike at/);
      assert.equal(await txt("#time"), "8.200 s");
      await click("#earlier");
      assert.match(await txt("#cell"), /60 ms.*No strike/);
      await click("#alarm");
      await click("#watch");
      assert.equal(await txt("#watch"), "Exit cut");
      await page.keyboard.press("Escape");
      assert.equal(await txt("#time"), "2.400 s");
      for (const width of [1440, 1051, 1024, 780, 640, 390, 360, 320]) {
        await page.setViewportSize({ width, height: 850 });
        const sizes = await page.evaluate(() => [
          document.documentElement.scrollWidth,
          document.body.scrollWidth,
        ]);
        assert.ok(
          sizes.every((q) => q <= width),
          String([width, ...sizes]),
        );
      }
      const times = info.timeline.map((s) => s.at + s.length * 0.82);
      const seen = [];
      for (const [i, t] of times.entries()) {
        const r = await frame(page, t, true);
        assert.equal(r.result.name, info.timeline[i].name);
        seen.push(sha(r.bytes));
      }
      assert.equal(new Set(seen).size, 8);
      assert.equal(sha((await frame(page, times[1], true)).bytes), seen[1]);
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
    }
  },
);

import assert from "node:assert/strict";
import test from "node:test";
import { launch } from "../../tests/browser.mjs";
import { open, frame } from "../render.mjs";
import { sha } from "../pack.mjs";
const file = process.env.SIGHT_FILE || "build/sightlines.html";

test(
  "the offline reviewer keeps poses, lenses, withheld cases and the film distinct",
  { timeout: 150000 },
  async () => {
    const b = await launch();
    try {
      const { page: p, info, errors } = await open(b, file, { width: 960 });
      const click = (id) => p.locator("#" + id).click();
      const view = (key) => p.locator('[data-view="' + key + '"]').click();
      const pick = (id, k) =>
        p
          .locator("#" + id + " button")
          .nth(k)
          .click();
      const entry = (key) => p.locator("#" + key).textContent();
      const alt = () => p.locator("#stage").getAttribute("aria-label");
      const pixels = () =>
        p.evaluate(() => document.querySelector("#stage").toDataURL());
      assert.equal(info.fps, 30);
      assert.equal(info.duration, 50200);
      assert.equal(info.timeline.length, 10);
      assert.equal(info.inputs.scope, "synthetic");
      assert.equal(await entry("result"), "Withheld");
      assert.match(await alt(), /blocked by Hammer head/);
      const rendered = await pixels();
      await click("cut");
      assert.notEqual(await pixels(), rendered);
      await view("sensors");
      assert.match(await alt(), /Lens 1 missed 49. Lens 2 missed 49/);
      await pick("conditions", 1);
      assert.match(await alt(), /Lens 1 read 49. Lens 2 read 49/);
      assert.equal(await entry("result"), "Confirmed");
      assert.match(await entry("measurement"), /1.633/);
      await view("goal");
      assert.match(await entry("actual"), /1.629/);
      await pick("trials", 1);
      await pick("conditions", 1);
      assert.equal(await entry("result"), "False confirmation");
      assert.match(await entry("actual"), /8.323/);
      await pick("trials", 2);
      assert.equal(await entry("result"), "Withheld");
      assert.match(await entry("measurement"), /2.878/);
      await pick("trials", 3);
      await view("extra");
      assert.match(await alt(), /after movement false/);
      await pick("trials", 4);
      assert.match(await alt(), /repeat false. Read after movement true/);
      await view("travel");
      await click("r50");
      assert.match(await entry("probe"), /^0\.03%/);
      await click("zero");
      assert.match(await entry("probe"), /^1\.55%/);
      await pick("lenses", 1);
      assert.ok(await p.locator("#r50").isDisabled());
      await pick("trials", 0);
      const reference = await entry("result");
      await p.locator("#radius").fill("200");
      await p.locator("#angle").fill("98");
      assert.match(await entry("probe"), /^100\.00%/);
      assert.equal(await entry("result"), reference);
      await pick("trials", 5);
      await view("sensors");
      assert.equal(await entry("result"), "Withheld");
      assert.match(await entry("tally"), /0 of 5/);
      assert.equal(await p.locator("#votes span").count(), 5);
      await pick("conditions", 3);
      assert.equal(await entry("result"), "False confirmation");
      assert.match(await entry("tally"), /5 of 5/);
      await click("appearance");
      assert.match(await entry("comparison"), /96 requested/);
      await view("rig");
      await p.locator("#stage").press("ArrowRight");
      assert.equal(await entry("deg"), "34°");
      for (const w of [1280, 980, 768, 414, 390, 360, 320]) {
        await p.setViewportSize({ width: w, height: 900 });
        assert.equal(
          await p.evaluate(() => document.documentElement.scrollWidth),
          w,
          "page width " + w,
        );
      }
      await click("watch");
      await p.locator("#stage").press(" ");
      assert.equal(await entry("play"), "Play");
      assert.ok(await p.locator("#inspection").isHidden());
      await p.locator("#seek").fill("31500");
      assert.match(await entry("hint"), /Two tradeoffs/);
      await pick("jumps", 9);
      assert.match(await entry("hint"), /Where to build/);
      await p.setViewportSize({ width: 1120, height: 840 });
      const hashes = new Set();
      for (const [index, t] of info.timeline.entries()) {
        const img = await frame(p, t.start + 2300, true);
        assert.equal(img.result.scene, index);
        assert.equal(img.result.name, t.name);
        assert.ok(img.bytes.length > 10000);
        hashes.add(sha(img.bytes));
      }
      assert.equal(hashes.size, 10);
      assert.ok(
        hashes.has(sha((await frame(p, 2300, true)).bytes)),
        "seek is history independent",
      );
      await click("watch");
      assert.equal(await entry("result"), "False confirmation");
      assert.deepEqual(errors, []);
    } finally {
      await b.close();
    }
  },
);

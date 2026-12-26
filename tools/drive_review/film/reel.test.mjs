// Run on a locally built player. The tests inspect every cut, including optional scenes.
import assert from "node:assert/strict";
import { test } from "node:test";
import { launch } from "../tests/browser.mjs";
import { open, frame } from "./render.mjs";
import { sha } from "./pack.mjs";

const file = process.env.REEL_FILE ?? "build/valley.html";
test(
  "the player renders without a network and each scene can be revisited exactly",
  { timeout: 240000 },
  async (t) => {
    const browser = await launch();
    t.after(() => browser.close());
    const {
      page: p,
      errors,
      info: d,
    } = await open(browser, file, { width: 960, export: true });
    const { timeline: marks, inputs } = d;
    assert.equal(d.fps, 30);
    const scenes = [
      "Introduction",
      "Contact",
      "Hold",
      "Detour",
      "Grip points",
      "Stability",
      "Lift",
      "Refusal",
    ];
    if (inputs.map) scenes.splice(1, 0, "Terrain", "Prediction");
    if (inputs.search) scenes.splice(scenes.indexOf("Detour"), 0, "Search");
    if (inputs.geometry) scenes.splice(scenes.indexOf("Detour"), 0, "Straddle");
    assert.deepEqual(
      marks.map((e) => e.name),
      scenes,
    );
    for (const key of ["arm", "road", "pickup", "hold", "stability"])
      assert.match(inputs[key], /^[a-f0-9]{64}$/);
    assert.equal(await p.locator("#bar").isVisible(), false);
    const cases = [];
    let time = 0;
    for (const mark of marks) {
      assert.equal(mark.at, time);
      assert.ok(mark.length > 0);
      const at = time + Math.trunc(mark.length * 0.74);
      const { result, bytes } = await frame(p, at, true);
      assert.equal(result.name, mark.name);
      assert.equal(result.time, at);
      assert.deepEqual(
        [bytes.readUInt32BE(16), bytes.readUInt32BE(20)],
        [960, 540],
      );
      assert.ok(bytes.length > 14000, "Unexpectedly blank scene " + mark.name);
      cases.push({ at, hash: sha(bytes), name: mark.name });
      time += mark.length;
    }
    assert.equal(d.duration, time);
    assert.equal(new Set(cases.map((k) => k.hash)).size, cases.length);
    for (const row of cases.reverse()) {
      assert.equal(
        sha((await frame(p, row.at, true)).bytes),
        row.hash,
        "Seek changed the frame in " + row.name,
      );
    }
    assert.equal((await frame(p, -3)).result.time, 0);
    assert.equal((await frame(p, d.duration + 1)).result.time, d.duration);
    await assert.rejects(() => frame(p, NaN), /timestamp/);
    assert.deepEqual(errors, []);
  },
);
test(
  "scene navigation, stepping, replay, provenance and small screens",
  { timeout: 200000 },
  async (t) => {
    const browser = await launch();
    t.after(() => browser.close());
    const {
      page: p,
      errors,
      info: d,
    } = await open(browser, file, { width: 640 });
    const read = async () => Number(await p.locator("#scrub").inputValue());
    const contact = d.timeline.find((x) => x.name === "Contact");
    assert.equal(await read(), 0);
    await p.locator("nav button").filter({ hasText: "Contact" }).click();
    assert.equal(await read(), contact.at);
    assert.equal(await p.locator("nav [aria-current]").count(), 1);
    await p.locator("#forward").click();
    assert.equal(await read(), contact.at + 33);
    await p.keyboard.press("ArrowLeft");
    assert.equal(await read(), contact.at);
    await p.keyboard.press("Shift+ArrowRight");
    assert.equal(await read(), contact.at + 1000);
    await p.keyboard.press("End");
    assert.equal(await read(), d.duration);
    await p.locator("#play").click();
    await p.waitForFunction(
      () => Number(document.querySelector("#scrub").value) > 50,
    );
    await p.keyboard.press("Space");
    assert.ok((await read()) < d.duration);
    assert.equal(await p.locator("#play").getAttribute("aria-label"), "Play");
    await p.keyboard.press("Home");
    assert.equal(await read(), 0);
    await p.locator("#about").click();
    assert.match(await p.locator("#scope").innerText(), /development/);
    assert.equal(
      await p.locator("#mapping").isVisible(),
      Boolean(d.inputs.map),
    );
    await p.keyboard.press("ArrowRight");
    assert.equal(await read(), 0);
    await p.keyboard.press("Escape");
    assert.equal(await p.locator("dialog").isVisible(), false);
    for (const [width, height] of [
      [320, 640],
      [390, 768],
      [720, 390],
      [1380, 760],
    ]) {
      await p.setViewportSize({ width, height });
      const overflow = await p.evaluate(() => {
        const body = document.documentElement;
        const buttons = document.querySelector("#controls");
        return [
          body.scrollWidth - body.clientWidth,
          buttons.scrollWidth - buttons.clientWidth,
          body.scrollHeight - body.clientHeight,
        ];
      });
      assert.ok(
        overflow.every((k) => k <= 1),
        "Overflow " + width + " / " + overflow,
      );
    }
    assert.deepEqual(errors, []);
  },
);

// Verify only the standalone simulation. There is no server or field dataset.
import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { launch } from "../../../../tools/drive_review/tests/browser.mjs";

const [, , source, directory] = process.argv;
if (!source) throw Error("Provide the standalone simulation HTML path");
const url = pathToFileURL(path.resolve(source)).href;
if (directory) await mkdir(directory, { recursive: true });
const browser = await launch({ args: ["--disable-gpu"] });

async function testLayout(width, height) {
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
    if (req.url() !== url && !req.url().startsWith("data:"))
      errors.push("Unexpected resource");
  });
  await page.goto(url);
  const el = (id) => page.locator("#" + id);
  const text = (id) => el(id).innerText();
  const ready = async () => {
    await page
      .locator('#bench[data-ready="true"]')
      .waitFor({ state: "visible", timeout: 8000 })
      .catch(async (err) => {
        throw Error([err.message, await text("notice"), ...errors].join("\n"));
      });
    assert.deepEqual(errors, []);
  };
  await ready();
  const info = await el("metadata").evaluate((node) => {
    const doc = JSON.parse(node.textContent);
    const groups = {};
    for (const [view, panel] of Object.entries(doc.groups)) {
      const {
        methods: { raw, adaptive },
      } = panel;
      const accepted = Object.fromEntries(
        Object.entries(panel.methods).map(([key, track]) => [
          key,
          track.accepted,
        ]),
      );
      const common = raw.samples.findIndex(
        (s, i) => s.accepted && adaptive.samples[i].accepted,
      );
      groups[view] = {
        focus: panel.focus,
        common,
        accepted,
        tail: [raw.p95_mm, adaptive.p95_mm],
      };
    }
    return {
      format: doc.format,
      display: doc.display,
      scope: doc.scope,
      camera: doc.camera,
      count: doc.count,
      groups,
    };
  });
  assert.equal(info.scope, "synthetic");
  assert.equal(info.format, "quarry-radiometry-1");
  assert.equal(info.count, 43);
  assert.ok(["JPEG", "WebP"].includes(info.display));
  assert.equal(await text("encoding"), info.display);
  assert.ok(
    (await el("still-0").textContent()).startsWith(
      "data:image/" + info.display.toLowerCase() + ";base64,",
    ),
  );
  assert.equal(await page.locator("#scene option").count(), 5);
  assert.equal(await page.locator("#mode option").count(), 5);
  const atFrame = async (i) => {
    await ready();
    assert.equal(await el("seek").inputValue(), String(i));
    assert.equal(await text("clock"), (i / 5).toFixed(1) + " s");
    assert.equal(await text("frameNumber"), "Frame " + i + " / 42");
  };
  const setRange = async (id, value) => {
    await el(id).evaluate((control, n) => {
      control.value = String(n);
      control.dispatchEvent(new Event("input", { bubbles: true }));
    }, value);
  };
  const seek = async (i) => {
    await setRange("seek", i);
    await atFrame(i);
  };
  const choose = async (name, i = info.groups[name].focus) => {
    if (await el("scene").isVisible()) await el("scene").selectOption(name);
    else
      await page.locator('#lights button[data-scene="' + name + '"]').click();
    await atFrame(i);
    assert.equal(await el("scene").inputValue(), name);
  };
  const mode = async (name, view, i) => {
    await el("mode").selectOption(name);
    await atFrame(i);
    const accepted = info.groups[view].accepted;
    assert.equal(
      (await text("retained")).replaceAll(" ", ""),
      accepted.raw + "→" + accepted[name] + "/42",
    );
    assert.equal(
      await text("legendName"),
      name === "clahe" ? "CLAHE" : name[0].toUpperCase() + name.slice(1),
    );
  };
  const canvasStamp = async (selector) =>
    page.locator(selector).evaluate((canvas) => {
      const pixels = canvas
        .getContext("2d")
        .getImageData(0, 0, canvas.width, canvas.height).data;
      let h = 0;
      for (let i = 0; i < pixels.length; i += 4) h = ((h * 31) | 0) + pixels[i];
      return h;
    });
  const snap = async (label) => {
    const overflow = await page.evaluate(() => {
      const collection = [
        ".wrap",
        "section",
        "aside",
        ".readingHead",
        ".transport",
        ".legend",
        ".sideHead",
        "dialog[open]",
      ];
      const wide = [...document.querySelectorAll(collection.join(","))]
        .filter((el) => el.scrollWidth - el.clientWidth > 1)
        .map((el) => [el.id || el.className, el.scrollWidth - el.clientWidth]);
      if (document.documentElement.scrollWidth - window.innerWidth > 1)
        wide.push("document");
      return wide;
    });
    assert.deepEqual(
      overflow,
      [],
      label + " width " + width + " " + JSON.stringify(overflow),
    );
    if (directory)
      await page.screenshot({
        path: path.join(directory, label + "-" + width + ".png"),
        fullPage: true,
      });
  };
  const initial = info.groups.asymmetric.focus;
  await atFrame(initial);
  assert.equal(
    (await text("tail")).replaceAll(" ", ""),
    info.groups.asymmetric.tail.map((n) => n.toFixed(2)).join("→") + "mm",
  );
  assert.equal(await el("mode").inputValue(), "adaptive");
  assert.equal(await text("probeName"), "Adaptive");
  assert.ok(
    Math.abs(
      parseFloat(await text("levelLeft")) -
        parseFloat(await text("levelRight")),
    ) > 31,
  );
  await snap("unequal");
  await el("seek").press("Home");
  await atFrame(0);
  assert.ok(await el("back").isDisabled());
  await el("forward").click();
  await atFrame(1);
  await el("back").click();
  await atFrame(0);
  await el("seek").press("End");
  await atFrame(42);
  assert.ok(await el("forward").isDisabled());
  await el("peak").click();
  await atFrame(initial);
  for (const key of ["uniform", "clahe", "local", "switch", "adaptive"]) {
    await mode(key, "asymmetric", initial);
  }

  const altered = await canvasStamp("#rawRight canvas");
  await el("hold").check();
  await choose("original", initial);
  assert.notEqual(await canvasStamp("#rawRight canvas"), altered);
  await choose("asymmetric", initial);
  assert.equal(await canvasStamp("#rawRight canvas"), altered);
  await el("hold").uncheck();
  await choose("original");
  const selected = info.groups.original.common;
  assert.ok(selected > 0, "No common transition to inspect");
  await seek(selected);
  const chart = await canvasStamp("#plot");
  await el("axis").selectOption("error");
  assert.notEqual(await canvasStamp("#plot"), chart);
  const marked = await canvasStamp("#chosenLeft canvas");
  await el("points").uncheck();
  assert.notEqual(await canvasStamp("#chosenLeft canvas"), marked);
  await el("points").check();
  assert.equal(await canvasStamp("#chosenLeft canvas"), marked);
  await el("rawRight").click();
  assert.equal(await text("probeName"), "Raw");
  assert.equal(await el("rawLeft").getAttribute("aria-pressed"), "true");
  await el("chosenLeft").press("Enter");
  assert.equal(await text("probeName"), "Adaptive");
  const detail = await canvasStamp("#leftDetail");
  await el("another").click();
  assert.notEqual(await canvasStamp("#leftDetail"), detail);
  const x = async (id) => parseFloat((await text(id)).split(" · ")[1]);
  const delta = (await x("leftLabel")) - (await x("rightLabel"));
  assert.ok(Math.abs(delta - parseFloat(await text("disparity"))) < 0.016);
  const base = await text("measured");
  assert.equal(await text("trialDepth"), base);
  const captured = await text("retained");
  assert.ok(parseFloat(base) > 0);
  const calibration = info.camera.f_px * info.camera.baseline_m;
  assert.ok(Math.abs(calibration / parseFloat(base) - delta) < 0.1);
  await el("baseline").press("End");
  assert.equal(await text("percent"), "+10.0%");
  assert.ok(
    Math.abs(parseFloat(await text("trialDepth")) - 1.1 * parseFloat(base)) <
      0.0011,
  );
  assert.equal(await text("measured"), base);
  assert.equal(await text("retained"), captured);
  await snap("calibration");
  await el("reset").click();
  assert.equal(await text("percent"), "0.0%");
  assert.equal(await text("trialDepth"), base);

  await choose("glare");
  await snap("glare");
  await choose("veil");
  await snap("veil");
  await choose("outages");
  await atFrame(12);
  assert.equal(
    await page.locator(".reader.raw .score").innerText(),
    "White lens",
  );
  assert.equal(
    await page.locator(".reader.chosen .status").innerText(),
    "Unusable pair",
  );
  assert.ok(await el("baseline").isDisabled());
  assert.ok(await el("another").isDisabled());
  assert.equal(await text("trialDepth"), "—");
  assert.equal(await text("levelRight"), "255.0");
  assert.ok(await page.locator("#rawRight strong").isHidden());
  assert.equal(
    await page.locator("#chosenRight strong").innerText(),
    "Unusable pair",
  );
  await snap("white");
  await el("loss").click();
  await atFrame(13);
  await el("loss").click();
  await atFrame(14);
  assert.equal(await page.locator(".reader.raw .score").innerText(), "Restart");
  await seek(26);
  assert.equal(await text("levelRight"), "—");
  assert.equal(await text("measured"), "—");
  assert.equal(
    await page.locator(".reader.raw .score").innerText(),
    "Pair absent",
  );
  assert.equal(
    await page.locator("#rawRight strong").innerText(),
    "No image received",
  );
  await snap("missing");
  await seek(29);
  assert.equal(
    await page.locator(".reader.chosen .score").innerText(),
    "Restart",
  );
  await el("peak").click();
  await atFrame(12);
  await el("about").click();
  assert.ok(await el("methods").isVisible());
  assert.match(await text("signature"), /SHA-256 · [0-9a-f]{64}$/);
  await page.keyboard.press("Escape");
  assert.ok(await el("methods").isHidden());

  // Decode asynchronously. Progress is required, wall-clock speed is unconstrained.
  await choose("original");
  await seek(0);
  await el("rate").selectOption("0.5");
  await el("toggle").click();
  await page.waitForFunction(
    () => document.getElementById("seek").value !== "0",
  );
  await el("toggle").click();
  await ready();
  assert.equal(await el("toggle").getAttribute("aria-label"), "Play");
  await seek(0);
  await el("details").click();
  assert.ok(await el("methods").isVisible());
  await el("dismiss").click();
  assert.ok(await el("methods").isHidden());

  // Fast scrubbing must never paint an earlier frame over a later selection.
  await choose("asymmetric");
  await el("seek").evaluate((control) => {
    for (let n = 42; n >= 0; n--) {
      control.value = String(n);
      control.dispatchEvent(new Event("input", { bubbles: true }));
    }
  });
  await atFrame(0);
  assert.ok(await el("baseline").isDisabled());
  assert.equal(await page.locator(".reader.raw .score").innerText(), "Launch");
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
    await testLayout(width, height);
  }
} finally {
  await browser.close();
}

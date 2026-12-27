/** No human participants or performance claims. Exercise all steps with invented responses. */
import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
import { resolve, join } from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import { launch } from "../../drive_review/tests/browser.mjs";
const home = fileURLToPath(new URL("../build/", import.meta.url));
const study = resolve(process.argv[2] || join(home, "reader"));
const out = join(home, "shots");
await mkdir(out, { recursive: true });
const browser = await launch();
const faults = [];
const json = (buffer, name = "copy.json") => ({ name, buffer, mimeType: "application/json" });
async function open(name) {
  const p = await browser.newPage({
    offline: true,
    viewport: { width: 1366, height: 900 },
    acceptDownloads: true,
  });
  p.setDefaultTimeout(4000);
  p.on("pageerror", (err) => faults.push(err.message));
  const url = pathToFileURL(join(study, name + ".html")).href;
  p.on("request", (r) => {
    if (url !== r.url() && !/^(data:|blob:)/.test(r.url())) faults.push(r.url());
  });
  await p.goto(url);
  return p;
}
async function download(p, button) {
  const [d] = await Promise.all([p.waitForEvent("download"), p.locator(button).click()]);
  assert.equal(await d.failure(), null);
  return readFile(await d.path());
}
async function checkView(page, name) {
  for (const width of [390, 320, 768, 1366]) {
    await page.setViewportSize({ width, height: 900 });
    await page.evaluate(
      () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))),
    );
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1),
      name + " at " + width,
    );
    if (width === 390 || width === 1366)
      await page.screenshot({ path: join(out, `reader-${name}-${width}.png`), fullPage: true });
  }
}
async function response(p, index, hold) {
  await p.locator("#estimate").fill(String(1 + index * 0.5));
  await p.locator('input[value="' + (hold ? "hold" : "report") + '"]').check();
  await p.locator("#commit").click();
}
try {
  let p = await open("Reader-B");
  await checkView(p, "welcome");
  await p.locator("#practice").click();
  await p.locator("#example").selectOption("9");
  assert.equal(await p.locator("#curve .swatch").count(), 2);
  await checkView(p, "reading");
  await p.locator("summary").click();
  await p.locator("#values tbody tr").first().waitFor({ state: "attached" });
  assert.equal(await p.locator("#values tbody tr").count(), 451);
  await p.locator("#estimate").fill("-4");
  await p.locator("[value=hold]").check();
  await p.locator("#commit").click();
  await p
    .locator("#status")
    .filter({ hasText: /nonnegative/ })
    .waitFor();
  for (const [bad, message] of [
    ["1,000", "no commas"],
    ["0.0000000000000012", "16 characters"],
  ]) {
    await p.locator("#estimate").fill(bad);
    await p.locator("#commit").click();
    await p.locator("#status").filter({ hasText: message }).waitFor();
    assert.equal(await p.locator("#estimate").inputValue(), bad);
  }
  await response(p, 1, true);
  const progress = await download(p, "#export");
  await p.close();
  const wrong = await open("Reader-A");
  await wrong.locator("#resume").setInputFiles(json(progress));
  await wrong
    .locator("#status")
    .filter({ hasText: /reader set/ })
    .waitFor();
  await wrong.locator("#new").click();
  assert.equal(await wrong.locator("#example option").count(), 25);
  for (let i = 1; i <= 16; i++) await response(wrong, i, i % 4 === 0);
  const otherSet = await download(wrong, "#export");
  await wrong.close();
  p = await open("Reader-B");
  await p.locator("#resume").setInputFiles(json(progress));
  await p.locator(".counter").filter({ hasText: "2 of 8" }).waitFor();
  for (let i = 2; i <= 8; i++) await response(p, i, i % 2 === 0);
  assert.ok(await p.locator("#advice").isDisabled());
  const first = await download(p, "#export");
  await p.locator("#confirm").check();
  const score = await open("Score");
  await score.locator("#responses").setInputFiles(json(progress));
  await score
    .locator("#status")
    .filter({ hasText: /complete first pass/ })
    .waitFor();
  await score.locator("#responses").setInputFiles(json(first));
  await score.locator("#issue").waitFor();
  assert.equal(await score.locator("#results table").count(), 0);
  const help = await download(score, "#issue");
  const hints = JSON.parse(help.toString()).advice;
  assert.equal(Object.keys(hints).length, 4);
  assert.deepEqual(Object.keys(hints).sort(), JSON.parse(first.toString()).payload.advised.sort());
  await p.locator("#advice").setInputFiles(json(first));
  await p
    .locator("#status")
    .filter({ hasText: /suggestions file/ })
    .waitFor();
  await p.locator("#advice").setInputFiles(json(help));
  await p.locator(".counter").filter({ hasText: "1 of 8" }).waitFor();
  let count = 0;
  for (let i = 1; i <= 8; i++) {
    if ((await p.locator(".advice").innerText()).includes("Model estimate")) count++;
    if (i === 1) {
      await checkView(p, "second");
      await response(p, i, true);
      const partial = await download(p, "#export");
      await p.close();
      p = await open("Reader-B");
      await p.locator("#resume").setInputFiles(json(partial));
      await p.locator("#advice").setInputFiles(json(help));
      await p.locator(".counter").filter({ hasText: "2 of 8" }).waitFor();
    } else await response(p, i, i % 3 === 0);
  }
  assert.equal(count, 4);
  const final = await download(p, "#export");
  assert.deepEqual(
    JSON.parse(first.toString()).payload.first,
    JSON.parse(final.toString()).payload.first,
  );
  await score.locator("#responses").setInputFiles(json(final));
  await score.locator("#results").filter({ hasText: "Both passes are complete" }).waitFor();
  await score.locator("#reveal").click();
  const text = await score.locator("#results").innerText();
  assert.match(text, /0\.70/);
  assert.match(text, /Practice/);
  assert.match(text, /Second look only/);
  assert.equal(await score.locator("#results table").last().locator("tbody tr").count(), 8);
  await checkView(score, "results");
  await score.pdf({
    format: "Letter",
    printBackground: true,
    path: join(out, "reader-run.pdf"),
    margin: { top: ".4in", right: ".4in", bottom: ".4in", left: ".4in" },
  });
  await score
    .locator("#responses")
    .setInputFiles([
      json(final, "latest.json"),
      json(first, "first.json"),
      json(otherSet, "other.json"),
    ]);
  await score.locator("#results").filter({ hasText: "3 files · 2 distinct sessions" }).waitFor();
  assert.equal(await score.locator("#results table").count(), 0);
  await score.locator("#reveal").click();
  assert.equal(await score.locator("#results table").count(), 2);
  await checkView(score, "group");
  const summary = JSON.parse(await download(score, "#summarySave"));
  assert.equal(summary.unique, 2);
  assert.deepEqual(
    summary.groups.map((g) => [g.form, g.profile, g.cases, g.second]),
    [
      ["A", "new", 16, 0],
      ["B", "practice", 8, 1],
    ],
  );
  assert.equal(summary.groups[1].sessions[0].reports, 3);
  await score
    .locator("#responses")
    .setInputFiles([json(progress, "unfinished.json"), json(final, "latest.json")]);
  await score.locator("#status").filter({ hasText: "complete first pass" }).waitFor();
  assert.equal(await score.locator("#results table").count(), 0);
  const changed = JSON.parse(final.toString());
  changed.payload.first[0].value += 1;
  await score.locator("#responses").setInputFiles(json(Buffer.from(JSON.stringify(changed))));
  await score
    .locator("#status")
    .filter({ hasText: /checksum/ })
    .waitFor();
  assert.equal(await score.locator("#results table").count(), 0);
  assert.deepEqual(faults, []);
  console.log(
    "Reader forms, contact-free transfers, locked answers, first and second pass, group comparisons, 4 viewport widths, print and scorer passed with synthetic inputs.",
  );
} finally {
  if (faults.length) console.error(faults);
  await browser.close();
}

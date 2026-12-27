/** Offline edits, interrupted downloads and delayed reads. All test inputs are synthetic. */
import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { launch } from "../../drive_review/tests/browser.mjs";

const browser = await launch();
try {
  const page = await browser.newPage({
    offline: true,
    acceptDownloads: true,
    viewport: { width: 1366, height: 900 },
  });
  const app = new URL("../build/" + (process.env.SCI_SAMPLE_APP || "index.html"), import.meta.url);
  const shots = fileURLToPath(new URL("../build/shots/", import.meta.url));
  const errors = [];
  page.setDefaultTimeout(4000);
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (e) => {
    if (e.type() === "error") errors.push(e.text());
  });
  page.on("request", (r) => {
    if (r.url().split("#")[0] !== app.href && !/^(blob|data):/.test(r.url())) errors.push(r.url());
  });
  const loc = (s) => page.locator(s),
    tap = (s) => loc(s).click();
  const field = (name) => loc(`#edit [name="${name}"]`);
  const edit = (name, value) => field(name).fill(value);
  const waitText = (s, re) => loc(s).filter({ hasText: re }).first().waitFor();
  const packet = (buffer, name = "review.json") => ({ buffer, name, mimeType: "application/json" });
  const beforeUnload = () =>
    page.evaluate(() => !window.dispatchEvent(new Event("beforeunload", { cancelable: true })));
  async function submit() {
    await tap("#edit [type=submit]");
    await loc("#dialog").waitFor({ state: "hidden" });
  }
  async function rejected(name, value, error) {
    await edit(name, value);
    await tap("#edit [type=submit]");
    await waitText("#formError", error);
    assert.equal(await field(name).inputValue(), value);
  }
  async function download() {
    const [file] = await Promise.all([page.waitForEvent("download"), tap("#save")]);
    assert.equal(await file.failure(), null);
    return readFile(await file.path());
  }
  async function delayNextRead() {
    await page.evaluate(() => {
      const prior = File.prototype.arrayBuffer;
      File.prototype.arrayBuffer = async function () {
        File.prototype.arrayBuffer = prior;
        await new Promise((resolve) => {
          window.releaseRead = resolve;
        });
        return prior.call(this);
      };
    });
  }
  async function release() {
    await page.evaluate(() => {
      window.releaseRead();
      delete window.releaseRead;
    });
  }
  async function importForm(i) {
    await tap("#import");
    await field("trace").setInputFiles({
      name: `spectrum-${i}.csv`,
      buffer: Buffer.from(`wavelength_nm,absorbance_od\n404,-0.0${i}\n789,0.0${i}\n`),
      mimeType: "text/csv",
    });
    await edit("instrument", "dev-" + i);
    await edit("settings", "fixture <b>literal</b>\nother setting");
    await edit("dark", "dark-" + i);
    await edit("reference", "ref-" + i);
  }
  await mkdir(shots, { recursive: true });
  await page.goto(app.href + "#desk");
  await loc("#plotabsorbance svg").waitFor();
  const demo = await download();
  await tap("#fresh");
  await edit("run", "offline");
  assert.ok(await beforeUnload());
  await submit();
  await tap("#first");
  await edit("site", "ridge");
  await edit("id", "a1");
  await rejected("slot", "a".repeat(160) + "-tail", /handoff slot.*160/);
  await edit("slot", "");
  await rejected("notes", "n".repeat(3000) + " end", /science notes.*3000/);
  await edit("notes", "");
  await rejected("depthCm", "1e-400", /nonzero.*too small/);
  await edit("depthCm", "");
  await submit();
  assert.ok(await beforeUnload());
  await waitText(".samplehead", /Handoff slot unknown/);
  await importForm(1);
  const setup = await field("settings").inputValue();
  await rejected("settings", "α".repeat(600) + " end", /settings note.*600/);
  assert.equal(await loc("#details").textContent(), "Files (0)");
  await edit("settings", setup);
  console.log("ok overlong entries and nonzero underflow keep the full draft and selected file");
  await delayNextRead();
  await tap("#edit [type=submit]");
  await page.waitForFunction(() => typeof window.releaseRead === "function");
  await page.keyboard.press("Escape");
  await page.evaluate(() => {
    location.hash = "#debrief";
  });
  await page.waitForURL("**#debrief");
  assert.ok(await loc("#dialog").isVisible());
  assert.ok(await loc("#edit").evaluate((el) => el.inert));
  await release();
  await loc(".debriefitem").waitFor();
  await waitText(".debriefitem", /Handoff slot unknown/);
  await waitText(".scanlist", /spectrum-1\.csv/);
  await waitText(".scanContext", /dev-1 .*dark-1 .*ref-1/);
  assert.equal(await loc(".scanContext b").count(), 0);
  await waitText(".scanContext", /<b>literal<\/b>/);
  console.log(
    "ok delayed reading stays with its original sample across Escape and hash navigation",
  );
  await tap(".debriefitem [data-sample]");
  await importForm(2);
  await submit();
  await importForm(3);
  await submit();
  await tap("#details");
  await tap('[data-unlink="1"]');
  await submit();
  await importForm(4);
  assert.equal(await field("id").inputValue(), "R-04");
  await edit("id", "R-01");
  await tap("#edit [type=submit]");
  await waitText("#formError", /Duplicate reading/);
  assert.equal(await loc("#traceabsorbance").inputValue(), "R-01");
  await edit("id", "R-04");
  await submit();
  assert.equal(await loc("#traceabsorbance").inputValue(), "R-04");
  const saved = await download();
  assert.deepEqual(
    JSON.parse(saved).project.samples[0].scans.map((t) => t.info.id),
    ["R-01", "R-03", "R-04"],
  );
  assert.ok(await beforeUnload());
  await waitText("#saveState", /Download requested/);
  await tap("#fresh");
  assert.equal(await field("replace").isChecked(), false);
  await edit("run", "another");
  await tap("#edit [type=submit]");
  assert.ok(await loc("#dialog").isVisible());
  await tap("#cancel");
  await tap("#example");
  await waitText("#dialogTitle", /Replace/);
  await tap("#cancel");
  await loc("#projectFile").setInputFiles(packet(Buffer.from('{"broken":1}')));
  await waitText("#status", /Review not opened/);
  assert.ok(await beforeUnload());
  await loc("#projectFile").setInputFiles(packet(saved));
  await waitText("#status", /byte for byte/);
  assert.equal(await beforeUnload(), false);
  assert.equal(await loc("#traceabsorbance").inputValue(), "R-04");
  console.log("ok replacement and unload safeguards stay active until the copy matches");
  await delayNextRead();
  await loc("#projectFile").setInputFiles(packet(demo, "earlier.json"));
  await page.waitForFunction(() => typeof window.releaseRead === "function");
  await page.evaluate(() => {
    window.prior = globalThis.Science.project;
  });
  await tap("#editSample");
  await edit("notes", "This note belongs to sample a1.");
  await submit();
  await release();
  await waitText("#status", /Finish your current work/);
  await waitText(".runbar", /offline/);
  await waitText(".pre", /sample a1/);
  assert.equal(await loc("#traceabsorbance").inputValue(), "R-04");
  assert.ok(
    await page.evaluate(() => {
      const project = globalThis.Science.project;
      const previous = window.prior.samples[0];
      return (
        project !== window.prior && !previous.notes && project.samples[0].scans === previous.scans
      );
    }),
  );
  await page.evaluate(() => {
    window.prior = globalThis.Science.project;
  });
  await tap("#details");
  await tap('[data-correct="0"]');
  await edit("instrument", "corrected");
  await submit();
  assert.ok(
    await page.evaluate(() => {
      const current = globalThis.Science.project.samples[0].scans;
      const old = window.prior.samples[0].scans;
      delete window.prior;
      return (
        current !== old &&
        old[0].info.instrument === "dev-1" &&
        current[0].info.instrument === "corrected" &&
        current[0].sha256 === old[0].sha256 &&
        current[1] === old[1]
      );
    }),
  );
  console.log("ok metadata changes preserve the prior snapshot and reuse unaffected scans");
  await download();
  await tap("#editSample");
  await edit("notes", "Newer note");
  await submit();
  assert.ok(!(await loc("#confirmSave").isVisible()));
  assert.ok(await beforeUnload());
  await download();
  await tap("#confirmSave");
  assert.equal(await beforeUnload(), false);
  console.log("ok delayed opens and stale download confirmations cannot replace newer work");
  await tap('nav [href="#debrief"]');
  await loc(".scanContext").first().waitFor();
  assert.equal(await loc(".scanContext").count(), 3);
  await waitText(".scanContext", /R-03[\s\S]*dev-3/);
  await waitText(".scanlist", /spectrum-4\.csv/);
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  assert.ok(await loc(".debriefitem .scroll").evaluate((el) => el.scrollWidth === el.clientWidth));
  await page.screenshot({ path: shots + "samples-proof-mobile.png", fullPage: true });
  await page.setViewportSize({ width: 1366, height: 900 });
  // Other software can write conforming packets with CRLFs in free text.
  const entered = "\r\n    line one \r\n    line two  \r\n";
  const unusual = await page.evaluate(async (notes) => {
    const p = structuredClone(globalThis.Science.project);
    p.samples[0].notes = notes;
    p.samples[0].slot = " \t ";
    p.samples[0].scans[0].info.settings = notes;
    p.samples[0].scans[1].info.reference = " \t ";
    return globalThis.RoverProject.serialize(p);
  }, entered);
  await loc("#projectFile").setInputFiles(packet(Buffer.from(unusual), "with-spaces.json"));
  await waitText("#status", /match the saved checksums/);
  await waitText(".debriefitem .facts div", /Handoff slotUnknown/);
  await waitText(".scanContext", /R-03[\s\S]*Reference Unknown/);
  await tap(".debriefitem [data-sample]");
  await tap("#editSample");
  await edit("container", "V-01");
  await submit();
  await tap("#details");
  await waitText("#dialog .facts div", /ReferenceUnknown/);
  assert.equal(
    await loc("#dialog .facts dd")
      .filter({ hasText: "line one" })
      .evaluate((el) => getComputedStyle(el).whiteSpace),
    "pre-wrap",
  );
  await tap('[data-correct="0"]');
  await edit("instrument", "V-03");
  await submit();
  const kept = JSON.parse(await download()).project.samples[0];
  assert.equal(kept.notes, entered);
  assert.equal(kept.slot, " \t ");
  assert.equal(kept.scans[0].info.settings, entered);
  assert.equal(kept.scans[1].info.reference, " \t ");
  await tap("#confirmSave");
  console.log("ok blank labels show as unknown and unrelated edits preserve the exact source text");

  // Two samples at one site can share a receipt's run and site. A delayed
  // file read must attach only to the sample the operator chose.
  await tap("#addSample");
  await edit("id", "a2");
  await edit("site", "ridge");
  await edit("depthCm", "0e-400");
  await submit();
  const receipt = {
    schema: "rover-site-receipt-v1",
    run: "offline",
    site: "ridge",
    subject: "stone",
    epoch: 1,
    revision: 2,
    fingerprint: "fe".repeat(32),
    flags: [],
  };
  await tap("#visit");
  await field("receipt").setInputFiles(packet(Buffer.from(JSON.stringify(receipt))));
  await delayNextRead();
  await tap("#edit [type=submit]");
  await page.waitForFunction(() => typeof window.releaseRead === "function");
  await page.keyboard.press("Escape");
  await page.evaluate(() => {
    location.hash = "#debrief";
  });
  await page.waitForURL("**#debrief");
  await release();
  await waitText(".debriefitem", /stone · r2/);
  await tap('.debriefitem [data-sample="1"]');
  await tap("#visit");
  await field("receipt").setInputFiles(packet(Buffer.alloc(0), "empty.json"));
  await field("remove").check();
  await tap("#edit [type=submit]");
  await waitText("#formError", /new receipt or unlink/);
  await tap("#cancel");
  const [first, second] = JSON.parse(await download()).project.samples;
  assert.equal(first.receipt, null);
  assert.deepEqual(second.receipt, receipt);
  assert.equal(second.depthCm, 0);
  await tap("#confirmSave");
  await tap('nav [href="#debrief"]');
  await loc(".debriefitem").first().waitFor();
  console.log("ok same-site receipt stays attached through delayed import and ambiguous unlink");
  await loc("#projectFile").setInputFiles(packet(demo));
  await waitText(".runbar", /rehearsal-07/);
  assert.equal(await loc(".scanContext").count(), 2);
  await page.emulateMedia({ media: "print" });
  await page.evaluate(
    () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
  );
  const pdf = await page.pdf({
    path: shots + "samples-proof.pdf",
    format: "Letter",
    printBackground: true,
    margin: { left: "0.4in", right: "0.4in", top: "0.4in", bottom: "0.4in" },
  });
  assert.ok(pdf.length > 14000);
  assert.equal(await loc(".print-context").count(), 3);
  assert.deepEqual(errors, []);
  console.log("ok setup provenance, narrow view and printable context without external requests");
} finally {
  await browser.close();
}

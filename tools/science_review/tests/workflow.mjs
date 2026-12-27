import { launch } from "../../drive_review/tests/browser.mjs";
import assert from "node:assert/strict";
import { readFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const base = new URL("../build/index.html", import.meta.url);
const log = (...items) => console.log("ok", ...items);
const dest = fileURLToPath(new URL("../build/shots/", import.meta.url));
const browser = await launch();
const page = await browser.newPage({
  offline: true,
  acceptDownloads: true,
  viewport: { width: 1366, height: 900 },
});
page.setDefaultTimeout(3600);
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("request", (r) => {
  if (r.url().split("#")[0] !== base.href && !/^(data|blob):/.test(r.url())) errors.push(r.url());
});
page.on("console", (e) => {
  if (e.type() === "error") errors.push(e.text());
});
const loc = (s) => page.locator(s);
const text = (s) => loc(s).innerText();
const tap = (s) => loc(s).click();
const field = (name) => loc(`#edit [name="${name}"]`);
const fill = (k, v) => field(k).fill(v);
const choose = (s, value) => loc(s).selectOption(value);
const matches = async (s, re) => assert.match(await text(s), re);
const go = async (hash, sel) => {
  await page.goto(base.href + "#" + hash);
  await loc(sel).first().waitFor({ state: "visible" });
};
async function submit(error = null) {
  await tap('#edit [type="submit"]');
  if (error) {
    await loc("#formError").filter({ hasText: error }).waitFor({ state: "visible" });
  } else {
    await loc("#dialog")
      .waitFor({ state: "hidden" })
      .catch(async (e) => {
        console.error("Dialog error", await text("#formError"));
        throw e;
      });
  }
}
const file = (name, s, mimeType = "text/csv") => ({ name, mimeType, buffer: Buffer.from(s) });
const jsonFile = (obj, name = "test.json") => file(name, JSON.stringify(obj), "application/json");
async function download(s) {
  const [d] = await Promise.all([page.waitForEvent("download"), tap(s)]);
  assert.equal(await d.failure(), null);
  return { name: d.suggestedFilename(), bytes: await readFile(await d.path()) };
}
try {
  await mkdir(dest, { recursive: true });
  await go("lab/mixtures", "#mainPlot svg");
  await matches(".outcome", /Component set matches/);
  await tap('[data-cutoff="0.1"]');
  await matches(".trio", /15 \/ 30/);
  await tap('[data-cutoff="0.025"]');
  await matches(".trio", /29 \/ 30/);
  await tap('[data-cutoff="0.05"]');
  await matches(".trio", /30 \/ 30/);
  await tap("#answer");
  await matches(".outcome", /Reference hidden/);
  assert.equal(await loc(".component .track b").count(), 0);
  await tap("#answer");
  await tap("#miss");
  await matches(".outcome", /missed a component/);
  assert.equal(await loc("#omit").inputValue(), "0");
  assert.ok(await loc("#model").isDisabled());
  await tap("#reject");
  await matches(".outcome", /Unknown/);
  assert.equal(await loc("#omit").inputValue(), "1");
  await tap("#worst");
  await matches(".outcome", /20.6%/);
  assert.equal(await loc("#chooseCase").inputValue(), "row-31");
  await choose("#model", "Ridge");
  await choose("#window", "visible");
  await choose("#effect", "shift");
  await matches("#mainPlot", /Perturbed input/);
  await matches(".dark .micro", /450/);
  await tap("#next");
  assert.equal(await loc("#chooseCase").inputValue(), "row-32");
  await choose("#omit", "3");
  assert.equal(await loc("#chooseCase").inputValue(), "row-49");
  assert.ok(await loc("#effect").isDisabled());
  await choose("#omit", "-1");
  const graph = loc("#mainPlot svg");
  const before = await text("#mainPlot .chartread");
  await graph.press("ArrowRight");
  assert.notEqual(await text("#mainPlot .chartread"), before);
  const p = await graph.boundingBox();
  await page.mouse.move(p.x + p.width * 0.21, p.y + p.height * 0.45);
  await page.mouse.down();
  await page.mouse.move(p.x + p.width * 0.74, p.y + p.height * 0.5, { steps: 4 });
  await page.mouse.up();
  await tap("#mainPlot .unzoom");
  log("mixtures, refusal, missing reference, drift, zoom and keyboard");
  await go("lab/minerals", "#mineralPlot svg");
  await choose("#bucket", "unknown");
  await choose("#casefilter", "errors");
  await matches("main", /Unseen class accepted/);
  await choose("#classifier", "ridge");
  await tap("#reveal");
  await matches("main", /Reference hidden/);
  await tap("#reveal");
  await choose("#bucket", "mixture");
  await matches("main", /Artificial blend/);
  await tap("#next");
  await matches("#mineralPlot", /Synthetic blend/);
  log("mineral holds and blends");
  await go("lab/fields", ".fieldtable");
  await matches("main", /39.5%/);
  assert.equal(await loc(".fieldtable td.negative").count(), 3);
  await tap('[data-window="full"]');
  await matches("main", /47.8%/);
  await matches("#soilModels", /-1.4%/);
  await tap('[data-soilband="full"]');
  await matches("#soilModels", /3.233/);
  await tap('[data-soilband="short"]');
  await matches("#soilModels", /5.89|5.90/);
  log("soil field holdouts");
  await go("lab/water", "#waterSvg");
  assert.equal(await loc("#waterSvg circle").count(), 666);
  await matches("main", /6.66 mg/);
  await choose("#waterSet", "porewater");
  await matches(".answer", /18.46/);
  await tap("#largestWaterError");
  await matches("#waterPoint", /336.89/);
  await matches("#waterPoint", /108.00/);
  await matches("#waterPoint", /Outside training range/);
  await matches("#rangeEffect", /311 \/ 319/);
  await matches("#rangeEffect", /99.88/);
  await matches("#rangeEffect", /228.89/);
  await loc("#waterSvg").press("Home");
  assert.doesNotMatch(await text("#waterPoint"), /336.89/);
  await tap("#showSource");
  assert.match(await loc("#waterSvg").textContent(), /UV254/);
  await choose("#waterModel", "isotonic");
  await matches(".answer", /12.70/);
  await choose("#highlight", "SC3");
  await matches(".outcome", /Negative R² on SC3/);
  await choose("#waterSplit", "region");
  assert.equal(await loc("#highlight").inputValue(), "");
  await matches(".answer", /17.26/);
  await tap('[data-alternative="mean"]');
  await matches(".answer", /36.73/);
  log("water observations, largest error and both groupings");
  await go("lab/streams", "#streamPlot svg");
  await matches("#streamEstimate", /32\.41 mg\/L/);
  await matches("#streamEstimate", /34\.10 mg\/L/);
  await matches("#streamEstimate", /1\.58 mg\/L/);
  await matches("#streamEstimate", /3 \/ 24/);
  await matches("#streamFollowup", /Zero intercept 32\.20 mg\/L/);
  await matches("#streamFollowup", /1\.58 to 0\.60 mg\/L/);
  await matches("#streamTransfer", /199 of 234/);
  const pooled = await loc("#coastalErrors tbody tr:first-child td").allTextContents();
  assert.deepEqual(pooled, ["Combined", "234", "0.671", "0", "0.807", "3", "0.788", "1"]);
  await choose("#streamStart", "420");
  await matches("#streamFollowup", /Original 32\.41 mg\/L · Zero intercept 32\.20 mg\/L/);
  await matches("#streamEstimate", /41\.62 mg\/L/);
  await matches("#streamEstimate", /4\.08 mg\/L/);
  await matches("#streamEstimate", /9 \/ 24/);
  await matches("#streamEstimate", /Exploratory/);
  await choose("#chooseCase", "au-2025-03-18");
  await matches("#streamEstimate", /Invalid negative estimate/);
  await matches("#streamFollowup", /Zero intercept 3\.75 mg\/L/);
  await tap("#streamWorst");
  assert.equal(await loc("#chooseCase").inputValue(), "nb-2025-07-02");
  await tap('[data-range="250"]');
  await choose("#streamGroup", "Arthur");
  await matches("#streamEstimate", /1\.87 mg\/L/);
  await matches("#streamFollowup", /Arthur Brook · 16 readings/);
  await choose("#streamTest", "same_brooks_2025");
  await matches("#streamFollowup", /Known brooks in 2025/);
  await matches("#streamEstimate", /0\.41 mg\/L/);
  await choose("#streamGroup", "All");
  await choose("#streamTest", "new_brook_all_years");
  await matches("#streamFollowup", /1\.98 to 1\.63 mg\/L/);
  assert.equal(await loc("#chooseCase option").count(), 96);
  await matches("#streamEstimate", /1\.98 mg\/L/);
  await matches("#streamMethods", /15\.66/);
  await tap("#next");
  await matches("#streamEstimate", /451 of 451/);
  log("refits on 96 records, independent groups, missing UV, negative predictions and replay");
  await tap('#streamTransfer a[href="#lab/coastal"]');
  await loc("#coastPlot svg").waitFor();
  await matches("#coastSummary", /199 outside the training range/);
  await matches("#coastEstimates", /0\.715 mg\/L/);
  await matches("#coastEstimates", /0\.722 mg\/L/);
  assert.equal(await loc(".coastMark.impossible").count(), 2);
  assert.equal(await loc("#chooseCase option").count(), 234);
  await tap("#coastInvalid");
  assert.equal(await loc("#chooseCase").inputValue(), "Mississippi_Plume/sample-163");
  await choose("#coastMethod", "post_zero");
  await tap("#coastInvalid");
  assert.equal(await loc("#chooseCase").inputValue(), "Mississippi_Plume/sample-090");
  await choose("#coastMethod", "uv254");
  assert.ok(await loc("#coastInvalid").isDisabled());
  await tap("#coastWorst");
  await matches("#coastEstimates", /3\.797 mg\/L/);
  assert.equal(await loc("#chooseCase").inputValue(), "Atchafalaya/GOM18S");
  await choose("#coastSurvey", "Atchafalaya");
  await matches("#coastSummary", /0\.644/);
  assert.equal(await loc("#chooseCase option").count(), 37);
  await tap("#next");
  await tap("#prev");
  assert.equal(await loc("#chooseCase").inputValue(), "Atchafalaya/GOM18S");
  await choose("#coastSurvey", "Mississippi_Plume");
  assert.equal(await loc("#chooseCase option").count(), 197);
  await matches("#coastSummary", /0\.658/);
  await matches("#coastEstimates", /5\.107 mg\/L/);
  log("coastal fits, missing references, negative estimates, survey filters and largest errors");
  await go("lab/library", "#catalogPlot svg");
  await matches("#total", /190 of 190/);
  assert.equal(await loc("#compareRef").inputValue(), "row-23");
  assert.equal(await loc("#compareRef option").count(), 50);
  await loc("#lookup").fill("hematite");
  assert.ok((await loc("#records button").count()) > 1);
  await tap("#records button:first-child");
  await matches("#catalogTitle", /Hematite/);
  await matches(".recordmeta", /Reflectance/);
  await choose("#domain", "reflectance");
  await choose("#role", "outside");
  await matches("#total", /^0 of/);
  await loc("#lookup").fill("");
  await matches("#total", /^41 of/);
  await tap("#clearSearch");
  await loc("#lookup").fill("row-27");
  await tap('[data-record="row-27"]');
  const ref = JSON.parse((await download("#exportRef")).bytes);
  assert.equal(ref.source.unit, "OD");
  assert.equal(ref.source.axis.length, 635);
  assert.equal(ref.record.role, "challenge");
  assert.equal(ref.record.values.length, 635);
  assert.equal(ref.source.license, "CC BY-NC-SA 4.0");
  await tap(".recordmeta a");
  await loc("#mainPlot svg").waitFor();
  assert.equal(await loc("#chooseCase").inputValue(), "row-27");
  await go("lab/library/r154", "#catalogTitle");
  assert.equal(await loc('#compareRef option[value="r154"]').count(), 0);
  await tap(".recordmeta a");
  await loc("#mineralPlot svg").waitFor();
  assert.equal(await loc("#chooseCase").inputValue(), "f1-r154");
  log("catalog, eligible neighbors, exports, case links");
  await go("studies", ".paper");
  await matches("main", /USB4000/);
  assert.equal(await loc(".paper").count(), 13);
  await matches("main", /60\.4%/);
  await tap("#opticalPapers summary");
  await matches("#opticalPapers", /2\.43 mg\/L/);
  assert.equal(await loc("#opticalPapers .paper").count(), 7);

  await go("desk", "#plotabsorbance svg");
  await matches(".runbar", /Simulation/);
  const demo = await download("#save");
  assert.ok(demo.name.startsWith("simulation-"));
  const d = JSON.parse(demo.bytes);
  assert.deepEqual(
    d.project.samples.map((s) => s.slot),
    ["03", "03"],
  );
  await choose("#compareabsorbance", "A-02");
  assert.equal(await loc("#plotabsorbance .swatch").count(), 2);
  await tap('[data-sample="1"]');
  await matches(".empty", /No intensity/);
  await matches(".samplehead", /Position unconfirmed/);
  await tap("#import");
  await matches("#dialog", /new run/);
  await tap("#cancel");
  await tap("#visit");
  await matches("#dialog", /new run/);
  await tap("#close");
  log("simulated rehearsal and missing observations");
  await tap("#fresh");
  await fill("run", "field-1");
  await submit();
  await tap("#first");
  await fill("id", "a01");
  await fill("site", "ridge");
  await fill("slot", "03");
  await fill("container", "C04");
  await fill("depthCm", "0");
  await fill("depthEvidence", "log-3");
  await fill("handoff", "H04");
  await fill("reason", "A separately mapped site");
  await fill("notes", "<strong>Literal notes & a quotation</strong>");
  await submit();
  assert.equal(await loc("p.pre strong").count(), 0);
  await matches(".samplehead", /0 cm/);
  await tap("#visit");
  const receipt = {
    run: "field-1",
    site: "basin",
    schema: "rover-site-receipt-v1",
    revision: 2,
    epoch: 3,
    subject: "rock",
    fingerprint: "af".repeat(32),
    flags: ["needs_review"],
  };
  await field("receipt").setInputFiles(jsonFile(receipt));
  await submit(/does not match/);
  receipt.site = "ridge";
  await field("receipt").setInputFiles(jsonFile(receipt));
  await submit();
  await matches(".samplehead", /Site · needs_review/);
  await matches("#visit", /Visit r2/);
  log("new run, sample, related receipt and escaped user notes");
  const a = "\uFEFFwavelength_nm,absorbance_od\r\n401,-0.014\r\n450,0.02\r\n690,0.29\r\n";
  const b = "wavelength_nm,absorbance_od\n403,-0.014\n450,0.021\n715,0.278\n";
  const c = "wavelength_nm,intensity_counts\n404,180.6\n547.5,-3.12\n825,300\n";
  await tap("#import");
  await field("trace").setInputFiles(file("missing.csv", "wavelength_nm,y\n405,10\n"));
  await submit(/headers with units/);
  await field("trace").setInputFiles(file("scan1.csv", a));
  await fill("positionMm", "7");
  await submit(/position in mm/);
  await field("positionSource").selectOption("commanded");
  await fill("capturedAt", "2024-02-29T02:03:59Z");
  await fill("instrument", "AA-1");
  await fill("dark", "D-1");
  await fill("reference", "ref-1");
  await fill("settings", "config-v2");
  await submit();
  await matches(".samplehead", /Position unconfirmed/);
  await tap("#import");
  await field("trace").setInputFiles(file("duplicate.csv", a));
  await submit(/already linked/);
  await field("trace").setInputFiles(file("scan2.csv", b));
  await field("positionSource").selectOption("measured");
  await fill("positionMm", "11.2");
  await submit();
  await tap("#import");
  await field("trace").setInputFiles(file("scan3.csv", c));
  await submit();
  await choose("#compareabsorbance", "R-01");
  assert.equal(await loc("#plotabsorbance .swatch").count(), 2);
  assert.equal(await loc("#plotintensity .swatch").count(), 1);
  assert.equal(await loc("#traceintensity option").count(), 1);
  await tap("#details");
  const original = await download('[data-export="0"]');
  assert.deepEqual(original.bytes, Buffer.from(a));
  await tap('[data-correct="0"]');
  await field("positionSource").selectOption("measured");
  await fill("positionMm", "7.5");
  await submit();
  await tap("#details");
  await matches("#dialog", /7.5 mm · measured/);
  assert.deepEqual((await download('[data-export="0"]')).bytes, Buffer.from(a));
  await tap('[data-unlink="2"]');
  await tap("#cancel");
  await matches("#details", /3/);
  log("typed imports, duplicated scan rejection, overlays and reversible metadata edits");
  await tap("#addSample");
  await fill("id", "a01");
  await fill("site", "basin");
  await submit(/Duplicate sample/);
  await fill("id", "b02");
  await fill("slot", "03");
  await submit();
  await tap('nav a[href="#debrief"]');
  await loc(".debriefitem").first().waitFor();
  assert.equal(await loc(".debriefitem").count(), 2);
  assert.equal(await loc(".previews .plotstage").count(), 2);
  await tap("#cache");
  await fill("id", "returned-1");
  await field("sampleId").selectOption("a01");
  await fill("massG", "28.2");
  await field("state").selectOption("recorded");
  await submit();
  const saved = await download("#save");
  const packet = JSON.parse(saved.bytes);
  assert.equal(packet.project.run, "field-1");
  assert.equal(packet.project.origin, "user");
  assert.equal(packet.project.samples[0].scans[0].text, a);
  assert.equal(packet.project.samples[0].scans[0].info.positionMm, 7.5);
  assert.equal(packet.project.samples[0].scans[1].info.positionSource, "measured");
  assert.equal(packet.project.samples[0].scans[2].unit, "counts");
  assert.equal(packet.project.cache.sampleId, "a01");
  await tap('.debriefitem [data-sample="0"]');
  await loc("#details").waitFor();
  await tap("#details");
  await tap('[data-unlink="2"]');
  await submit();
  await matches(".empty", /No intensity/);
  await loc("#projectFile").setInputFiles(file(demo.name, demo.bytes, "application/json"));
  await loc("#dialog").waitFor({ state: "visible" });
  await tap("#cancel");
  await matches(".runbar", /field-1/);
  await loc("#projectFile").setInputFiles(file(saved.name, saved.bytes, "application/json"));
  await loc("#dialog").waitFor({ state: "visible" });
  await submit();
  await matches("#details", /3/);
  const change = structuredClone(packet);
  change.project.samples[0].scans[0].text = a.replace("401", "402");
  await loc("#projectFile").setInputFiles(jsonFile(change, "altered.json"));
  await loc("#status")
    .filter({ hasText: /Review not opened/ })
    .waitFor();
  assert.deepEqual((await download("#save")).bytes, saved.bytes);
  await loc("#projectFile").setInputFiles(file(demo.name, demo.bytes, "application/json"));
  await loc(".runbar").filter({ hasText: "rehearsal-07" }).waitFor();
  await matches(".runbar", /Simulation/);
  await go("debrief", ".debriefitem");
  assert.equal(await loc(".previews .plotstage svg").count(), 3);
  await matches(".previews .missing", /No intensity/);
  await matches(".previews .dark:last-of-type .swatch.s0 >> nth=0", /measured/);
  await page.emulateMedia({ media: "print" });
  await page.evaluate(
    () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
  );
  const pdf = await page.pdf({
    format: "Letter",
    printBackground: true,
    margin: { top: "0.4in", bottom: "0.4in", left: "0.4in", right: "0.4in" },
    path: dest + "rehearsal.pdf",
  });
  assert.ok(pdf.length > 14000);
  await page.emulateMedia({ media: "screen" });
  log("return record, save, removal, reload, invalid packet, restore and print");
  assert.deepEqual(errors, []);
  log("no external requests or console errors");
} catch (e) {
  console.error(
    errors,
    await text("h1").catch(() => ""),
    await loc("#dialogTitle").allTextContents(),
  );
  await page.screenshot({ path: dest + "debug.png", fullPage: true });
  throw e;
} finally {
  await browser.close();
}

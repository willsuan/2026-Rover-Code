/** Cost of submitting a note through the sample UI, including validation and plot reconstruction.
 * The final browser paint and human typing time are excluded. Inputs are synthetic.
 * Run after building. Optional arguments name local HTML files directly in build/.
 */
import { launch } from "../../drive_review/tests/browser.mjs";
import assert from "node:assert/strict";

const browser = await launch();
try {
  const names = process.argv.slice(2);
  if (!names.length) names.push("index.html");
  let last;
  for (const name of names) {
    assert.match(name, /^[a-zA-Z0-9_.-]+\.html$/);
    const base = new URL("../build/" + name, import.meta.url);
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 800 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => {
      if (!r.url().startsWith(base.href) && !r.url().startsWith("data:")) errors.push(r.url());
    });
    await page.goto(base.href + "#desk");
    await page.locator("#plotabsorbance svg").waitFor({ timeout: 5000 });
    const result = await page.evaluate(async () => {
      const S = globalThis.Science,
        P = globalThis.RoverProject;
      const review = P.newProject("synthetic-perf", true);
      const sample = P.sample({ id: "test", site: "sim" });
      const make = (k) =>
        "wavelength_nm,absorbance_od\n" +
        Array.from(
          { length: 50000 },
          (_, i) =>
            (300 + i * 0.01).toFixed(2) +
            "," +
            (i === 42300 ? 1 : 0.2 + 0.04 * Math.sin(i / 400 + k)).toFixed(5) +
            "\n",
        ).join("");
      for (let k = 0; k < 10; k++)
        sample.scans.push(
          await P.reading("sim" + k + ".csv", make(k), P.metadata({ id: "obs" + k })),
        );
      review.samples.push(sample);
      const packet = await P.serialize(review);
      S.project = await P.deserialize(packet);
      S.desk(false);
      const timings = [];
      const dialog = document.querySelector("#dialog");
      for (let i = 0; i < 23; i++) {
        await new Promise((resolve) => requestAnimationFrame(resolve));
        document.querySelector("#editSample").click();
        const notes = "Test note " + i;
        document.querySelector('[name="notes"]').value = notes;
        const completion = new Promise((resolve, reject) => {
          const observer = new MutationObserver(() => {
            if (!dialog.open) {
              observer.disconnect();
              resolve();
            } else if (!document.querySelector("#formError").hidden) {
              observer.disconnect();
              reject(Error("Edit failed"));
            }
          });
          observer.observe(dialog, { attributeFilter: ["open", "hidden"], subtree: true });
        });
        const start = performance.now();
        document.querySelector("#edit").requestSubmit();
        await completion;
        const elapsed = performance.now() - start;
        if (i >= 3) timings.push(elapsed);
        if (
          S.project.samples[0].notes !== notes ||
          document.querySelectorAll("#traceabsorbance option").length !== 10
        )
          throw Error("Incomplete edit");
      }
      timings.sort((a, b) => a - b);
      return {
        browser: navigator.userAgent.match(/HeadlessChrome\/[\d.]+/)?.[0],
        rows: sample.scans.reduce((s, t) => s + t.rows, 0),
        bytes: packet.length,
        runs: timings.length,
        p50_ms: +timings[10].toFixed(2),
        p95_ms: +timings[18].toFixed(2),
        output: JSON.parse(await P.serialize(S.project)).sha256,
      };
    });
    await page.close();
    assert.deepEqual(errors, []);
    assert.equal(result.rows, 500000);
    if (last) assert.equal(result.output, last.output);
    last = result;
    console.log(name, JSON.stringify(result));
  }
} finally {
  await browser.close();
}

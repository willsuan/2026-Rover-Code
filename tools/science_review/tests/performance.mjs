/** Local browser cost on synthetic inputs and public test spectra. No device timing. */
import { launch } from "../../drive_review/tests/browser.mjs";
import assert from "node:assert/strict";
const base = new URL("../build/index.html", import.meta.url);
const browser = await launch();
try {
  const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 800 } });
  const faults = [];
  page.on("pageerror", (err) => faults.push(err.message));
  await page.goto(base.href + "#desk");
  await page.locator("#plotabsorbance svg").waitFor({ timeout: 6000 });
  const result = await page.evaluate(async () => {
    const S = globalThis.Science,
      P = globalThis.RoverProject,
      T = globalThis.RoverTraces,
      M = globalThis.RoverPlotMath;
    const pack = P.newProject("synthetic-perf", true);
    const sample = P.sample({ id: "test", site: "sim" });
    const make = (k, n) =>
      "wavelength_nm,absorbance_od\n" +
      Array.from(
        { length: n },
        (_, i) =>
          (300 + i * 0.01).toFixed(2) +
          "," +
          (i === 42300 ? 1 : 0.2 + 0.04 * Math.sin(i / 400 + k)).toFixed(5) +
          "\n",
      ).join("");
    const row = make(0, 2048),
      full = make(0, 50000);
    function measure(rounds, run) {
      const times = [];
      for (let i = 0; i < rounds + 5; i++) {
        const begin = performance.now();
        run(i);
        if (i >= 5) times.push(performance.now() - begin);
      }
      times.sort((a, b) => a - b);
      return {
        runs: rounds,
        p50_ms: times[Math.floor(0.5 * rounds)],
        p95_ms: times[Math.ceil(0.95 * rounds) - 1],
      };
    }
    const streamFolds = S.assets.streams
      ? measure(150, () =>
          globalThis.RoverStreamFit.replay(
            S.assets.streams.observations.rows,
            "new_brook_2025",
            250,
          ),
        )
      : null;
    const parseSmall = measure(140, () => T.parse(row));
    const parseLarge = measure(20, () => T.parse(full));
    const trace = T.parse(full);
    const envelope = measure(100, () => M.envelope(trace.points, 300, 800, 600));
    const thin = M.envelope(trace.points, 300, 800, 600);
    const block = S.assets.absorbance?.full;
    const estimate = block
      ? measure(150, (i) =>
          globalThis.RoverEstimates.estimate(
            block,
            block.cases[i % 30].id,
            "Single standards",
            "observed",
          ),
        )
      : null;
    for (let k = 0; k < 10; k++)
      sample.scans.push(
        await P.reading("sim" + k + ".csv", make(k, 50000), P.metadata({ id: "obs" + k })),
      );
    pack.samples.push(sample);
    let now = performance.now();
    const data = await P.serialize(pack);
    const save = performance.now() - now;
    now = performance.now();
    S.project = await P.deserialize(data);
    const open = performance.now() - now;
    now = performance.now();
    S.desk(false);
    const render = performance.now() - now;
    return {
      streamFolds,
      parse2048: parseSmall,
      parse50000: parseLarge,
      envelope,
      estimate,
      plotted: thin.length,
      recoveredPeak: thin.some(([x, y]) => x === 723 && y === 1),
      rows: sample.scans.reduce((a, t) => a + t.rows, 0),
      bytes: data.length,
      save_ms: save,
      open_ms: open,
      renderFirst_ms: render,
      loaded: document.querySelectorAll("#traceabsorbance option").length,
      browser: navigator.userAgent.match(/HeadlessChrome\/[\d.]+/)?.[0],
    };
  });
  assert.deepEqual(faults, []);
  assert.equal(result.loaded, 10);
  assert.equal(result.rows, 500000);
  assert.ok(result.recoveredPeak && result.plotted <= 4 * 600 + 2);
  console.log(JSON.stringify(result, (k, v) => (typeof v === "number" ? +v.toFixed(3) : v), 2));
} finally {
  await browser.close();
}

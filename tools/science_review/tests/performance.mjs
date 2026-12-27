/** Local browser cost on synthetic inputs and public test spectra. No device timing. */
import { launch } from "../../drive_review/tests/browser.mjs";
import assert from "node:assert/strict";
const names = process.argv.slice(2);
if (!names.length) names.push("index.html");
const browser = await launch();
try {
  let prior;
  for (const name of names) {
    assert.match(name, /^[a-zA-Z0-9_.-]+\.html$/);
    const base = new URL("../build/" + name, import.meta.url);
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 800 } });
    const faults = [];
    page.on("pageerror", (err) => faults.push(err.message));
    page.on("request", (r) => {
      if (!r.url().startsWith(base.href) && !r.url().startsWith("data:")) faults.push(r.url());
    });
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
        return summary(times);
      }
      function summary(times) {
        const rounds = times.length;
        times.sort((a, b) => a - b);
        return {
          runs: rounds,
          p50_ms: times[Math.floor(0.5 * rounds)],
          p95_ms: times[Math.ceil(0.95 * rounds) - 1],
        };
      }
      async function measurePackets(run) {
        const times = [];
        for (let i = 0; i < 19; i++) {
          const start = performance.now();
          await run();
          if (i >= 4) times.push(performance.now() - start);
        }
        return summary(times);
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
      const data = await P.serialize(pack);
      const save = await measurePackets(() => P.serialize(pack));
      const open = await measurePackets(() => P.deserialize(data));
      // Exercise a newly parsed object separately, without reusing validation state.
      const fresh = await measurePackets(() => P.serialize(JSON.parse(data).project));
      S.project = await P.deserialize(data);
      if ((await P.serialize(S.project)) !== data) throw Error("Packet changed after reopening");
      const now = performance.now();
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
        save_ms: save.p50_ms,
        open_ms: open.p50_ms,
        saveVerified: save,
        reopen: open,
        saveFresh: fresh,
        checksum: JSON.parse(data).sha256,
        renderFirst_ms: render,
        loaded: document.querySelectorAll("#traceabsorbance option").length,
        browser: navigator.userAgent.match(/HeadlessChrome\/[\d.]+/)?.[0],
      };
    });
    await page.close();
    assert.deepEqual(faults, []);
    assert.match(result.checksum, /^[0-9a-f]{64}$/);
    if (prior) assert.equal(result.checksum, prior.checksum);
    prior = result;
    assert.equal(result.loaded, 10);
    assert.equal(result.rows, 500000);
    assert.ok(result.recoveredPeak && result.plotted <= 4 * 600 + 2);
    console.log(
      JSON.stringify(
        { build: name, ...result },
        (k, v) => (typeof v === "number" ? +v.toFixed(3) : v),
        names.length === 1 ? 2 : 0,
      ),
    );
  }
} finally {
  await browser.close();
}

/** Offline chart regression and timing. Optional argument: directory with earlier chart sources.
 * Measures synchronous browser work plus forced layout, excluding rasterization and file parsing.
 */
import { launch } from "../../drive_review/tests/browser.mjs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import assert from "node:assert/strict";

const root = fileURLToPath(new URL("../", import.meta.url));
const dir = process.argv[2] || root;
const browser = await launch();
try {
  const page = await browser.newPage({ offline: true, viewport: { width: 2600, height: 1400 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.setContent('<!doctype html><div id="plot"></div>');
  await page.addStyleTag({ path: path.resolve(root, "science.css") });
  for (const file of ["plot_math.js", "charts.js"])
    await page.addScriptTag({ path: path.resolve(dir, file) });
  await page.mouse.move(1, 1);
  // The sample desk allows two traces. Three at large width stress the renderer.
  for (const config of [
    [2048, 640, 2],
    [50000, 680, 2],
    [50000, 2280, 3],
  ]) {
    const result = await page.evaluate(async ([rows, width, count]) => {
      const host = document.querySelector("#plot");
      host.style.width = width + "px";
      const series = Array.from({ length: count }, (_, k) => ({
        name: "Trace " + k,
        points: Array.from({ length: rows }, (_, i) => [
          300 + (i * 500) / rows + k * 0.27,
          0.2 * Math.sin(i * 0.004 + k) + 0.002 * ((i * 17) % 71) + (i === 1992 ? 1 : 0),
        ]),
      }));
      let cleanup, chart;
      function mount() {
        cleanup?.();
        cleanup = RoverCharts.plot(host, series, "OD");
        chart = host.querySelector("svg");
      }
      function measure(fn, batch = 1) {
        const t = [];
        for (let i = 0; i < 36; i++) {
          const start = performance.now();
          for (let j = 0; j < batch; j++) {
            fn(i * batch + j);
            host.getBoundingClientRect();
          }
          if (i >= 5) t.push((performance.now() - start) / batch);
        }
        t.sort((a, b) => a - b);
        return { p50_ms: +t[15].toFixed(3), p95_ms: +t[29].toFixed(3) };
      }
      const times = { mount: measure(mount) };
      const left = 63,
        right = width - 25;
      const pointer = (type, p) =>
        chart.dispatchEvent(
          new PointerEvent("pointer" + type, { pointerId: 1, clientX: left + (right - left) * p }),
        );
      const key = (key, shiftKey = false) =>
        chart.dispatchEvent(new KeyboardEvent("keydown", { key, shiftKey, cancelable: true }));
      function drag(start, end) {
        pointer("down", start);
        pointer("move", end);
        pointer("up", end);
        if (host.querySelector(".unzoom").hidden) throw new Error("drag failed");
      }
      times.cursor = measure((i) => pointer("move", ((i * 13) % 211) / 211), 30);
      times.arrow = measure(() => key("ArrowRight"), 30);
      times.dragAndReset = measure((i) => {
        drag(0.11 + (i % 17) * 0.004, 0.78);
        host.querySelector(".unzoom").click();
      });
      // Independent source bounds and toFixed(2) protect the exact plotted positions,
      // including clipping neighbors, on the original and restored SVG.
      const wide = series.at(-1).points.at(-1)[0] - 300;
      function verifyPaths(start, end, chartWidth = width) {
        const lo = 300 + wide * start,
          hi = 300 + wide * end;
        const bounds = series.map((s) => RoverPlotMath.bounds(s.points, lo, hi));
        let low = Math.min(...bounds.map((b) => b[0])),
          high = Math.max(...bounds.map((b) => b[1]));
        const gap = (high - low) * 0.09;
        low -= gap;
        high += gap;
        const bottom = chart.height.baseVal.value - 32;
        const traces = chart.querySelectorAll("path[stroke]");
        const span = chartWidth - 25 - left;
        for (const [i, s] of series.entries()) {
          const line = RoverPlotMath.envelope(s.points, lo, hi, span)
            .map(
              ([x, y], j) =>
                (j ? "L" : "M") +
                (left + ((x - lo) / (hi - lo)) * span).toFixed(2) +
                " " +
                (bottom - ((y - low) / (high - low)) * (bottom - 30)).toFixed(2),
            )
            .join("");
          if (traces[i]?.getAttribute("d") !== line) throw Error("SVG path changed for trace " + i);
        }
      }
      verifyPaths(0, 1);
      drag(0.75, 0.25);
      verifyPaths(0.25, 0.75);
      key("Escape");
      verifyPaths(0, 1);
      if (chart.lastElementChild.getAttribute("width") !== "0") throw Error("Stale selection");
      const primary = series[0].points;
      for (const [action, i, shift] of [
        ["Home", 0],
        ["ArrowRight", 1],
        ["ArrowRight", 11, true],
        ["ArrowLeft", 10],
        ["End", rows - 1],
      ]) {
        key(action, shift);
        const [a, b] = primary[i],
          read = host.querySelector(".read.s0").textContent;
        const format = (x) =>
          Number(x.toPrecision(5)).toLocaleString("en-US", { maximumSignificantDigits: 5 });
        if (read !== format(a) + " nm  ·  " + format(b) + " OD")
          throw Error("Incorrect raw readout for " + action + " " + read);
        if (!i && host.querySelector(".read.s1").textContent !== "Outside trace")
          throw Error("Overlay outside range");
      }
      drag(0.25, 0.75);
      host.style.width = width - 120 + "px";
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      chart.dispatchEvent(new MouseEvent("dblclick"));
      verifyPaths(0, 1, width - 120);
      cleanup();
      return { rows, width, count, times };
    }, config);
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ chrome: browser.version(), ...result }));
  }
} finally {
  await browser.close();
}

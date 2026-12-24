/** Machine-specific timings for the bundled page. No network, no device benchmark. */
import { launch, load } from "./browser.mjs";
import { performance } from "node:perf_hooks";
import { strict as assert } from "node:assert";
const browser = await launch();
try {
  for (const options of [
    { width: 1280, height: 800 },
    { width: 1280, height: 800, overlay: true },
    { width: 1440, height: 900, plan: true },
  ]) {
    const begin = performance.now(),
      { page, errors } = await load(browser, options);
    const startup = performance.now() - begin;
    if (options.overlay) await page.locator("#compare").click();
    const result = await page.evaluate(async () => {
      const canvas = document.getElementById("world");
      const gl = canvas.getContext("webgl2");
      let gpu = null;
      if (gl) {
        const ext = gl.getExtension("WEBGL_debug_renderer_info");
        if (ext) gpu = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
      }
      const wait = () =>
        new Promise((resolve) => requestAnimationFrame(resolve));
      const control = document.getElementById("scrub");
      const intervals = [],
        costs = [];
      let first = await wait();
      for (let i = 0; i < 115; i++) {
        const start = performance.now();
        control.value = String(2000 + i * 40);
        control.dispatchEvent(new Event("input", { bubbles: true }));
        const end = performance.now();
        const now = await wait();
        if (i >= 15) {
          intervals.push(now - first);
          costs.push(end - start);
        }
        first = now;
      }
      function score(a) {
        const x = a.sort((x, y) => x - y);
        const t = (v) => Math.round(v * 100) / 100;
        return {
          n: x.length,
          p50: t(x[49]),
          p95: t(x[94]),
          max: t(x[99]),
          mean: t(x.reduce((u, v) => u + v, 0) / x.length),
        };
      }
      return {
        width: canvas.width,
        height: canvas.height,
        mode: gl ? "WebGL" : "plan",
        gpu,
        intervalMs: score(intervals),
        inputMs: score(costs),
      };
    });
    assert.deepEqual(errors, []);
    console.log(
      JSON.stringify({
        browser: browser.version(),
        overlay: !!options.overlay,
        startupMs: Math.round(startup),
        ...result,
      }),
    );
    await page.close();
  }
} finally {
  await browser.close();
}

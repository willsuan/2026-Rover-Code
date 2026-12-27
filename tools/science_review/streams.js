// This experiment only fits the pinned public data included in a local build.
(function () {
  "use strict";
  const S = globalThis.Science;
  if (!S.assets.streams) return;
  const {
    $,
    badge,
    title,
    select,
    pager,
    bindPager,
    btn,
    number,
    signed,
    info,
    srcLink,
    citation,
    replace,
    plot,
    bind,
  } = S;
  const { observations, report } = S.assets.streams;
  const { starts, replay } = globalThis.RoverStreamFit;
  const stations = { al: "Lower Arthur", au: "Upper Arthur", nb: "Nelson" };
  const tests = {
    new_brook_2025: [
      "New brook in 2025",
      "Train on the other brook through 2024. Test only on the held-out brook in 2025.",
    ],
    same_brooks_2025: [
      "Known brooks in 2025",
      "Train on both brooks through 2024. Test in 2025 at those same stations.",
    ],
    new_brook_all_years: [
      "New brook · all dates",
      "Hold out one brook at a time. The other brook contributes all years, including the same dates.",
    ],
  };
  const methods = {
    mean: "Training mean",
    uv254: "One wavelength · 254 nm",
    visible420: "One wavelength · 420 nm",
    two_band: "Two wavelengths · 254 + 365 nm",
    visible_ridge: "Ridge · 420–700 nm",
    ridge: "Ridge · 250–700 nm",
    pls2: "Partial least squares · 250–700 nm",
    gaussian: "Gaussian kernel · 250–700 nm",
  };
  const state = { test: "new_brook_2025", brook: "All", start: 250, key: "nb-2025-07-02" };
  const model = (start) => (start === 250 ? "pls2" : "pls_from_" + start);
  const compare = (p) => Math.abs(p.estimate - p.row.lab);
  const worst = (rows) => rows.reduce((a, b) => (compare(a) > compare(b) ? a : b));
  const label = (r) => stations[r.station] + " · " + r.date;
  const caseLabel = (r) => r.station.toUpperCase() + " · " + r.date;
  S.streams = (rail) => {
    function render(focus) {
      const { test, brook, start } = state;
      const bySite = report.splits[test].results,
        group = bySite[brook],
        scores = group.models;
      // Refit from measured inputs whenever the comparison changes.
      const all = replay(observations.rows, test, start);
      const rows = all.filter((p) => brook === "All" || p.brook === brook);
      const active = rows.find((r) => r.key === state.key) ?? worst(rows);
      state.key = active.key;
      const { row, estimate } = active;
      const score = scores[model(start)],
        error = estimate - row.lab;
      const rmse = Math.sqrt(
        rows.reduce((sum, p) => sum + (p.estimate - p.row.lab) ** 2, 0) / rows.length,
      );
      if (
        rows.length !== group.n ||
        rows.filter((p) => p.estimate < 0).length !== score.negative_estimates ||
        !Number.isFinite(rmse) ||
        Math.abs(rmse - score.rmse) > 0.000001
      )
        throw Error("Replay differs from the verified public comparison");
      const largest = Math.max(...starts.map((x) => scores[model(x)].rmse));
      const bars = starts
        .map((x) => {
          const value = scores[model(x)].rmse;
          return `<button type="button" class="streamRange" aria-pressed="${x === start}" data-range="${x}"><span>${x}–700 nm</span><span class="track"><i style="width:${(100 * value) / largest}%"></i></span><strong>${number(value)}</strong></button>`;
        })
        .join("");
      const other = Object.entries(methods)
        .map(([k, name]) => {
          const r = scores[k];
          return `<tr class="${k === "pls2" ? "picked" : ""}"><td>${name}</td><td>${number(r.rmse)}</td><td>${number(r.mae)}</td><td>${signed(r.bias)}</td><td>${number(r.worst_absolute_error)}</td><td>${r.negative_estimates} / ${group.n}</td><td>${number(bySite.Arthur.models[k].rmse)}</td><td>${number(bySite.Nelson.models[k].rmse)}</td></tr>`;
        })
        .join("");
      const scope = brook === "All" ? "Both brooks" : brook + " Brook";
      replace(
        rail +
          title(
            "05 &nbsp; / &nbsp; HARVARD FOREST",
            "How much does UV help?",
            "Fit a two-component partial least squares model on real stream spectra. Change the wavelength range and compare its estimates with lab measurements of dissolved organic carbon.",
            badge("96 spectra · Fitted locally", "blue"),
          ) +
          `<div class="panel toolbar mineraltools">
 ${select(
   "streamTest",
   "Test",
   Object.entries(tests).map(([k, [v]]) => [k, v]),
   test,
 )}
 ${select(
   "streamGroup",
   "Results for",
   Object.keys(bySite).map((k) => [k, k === "All" ? "Both brooks" : k + " Brook"]),
   brook,
 )}
 ${select(
   "streamStart",
   "Wavelengths",
   starts.map((x) => [x, x + "–700 nm"]),
   start,
 )}
 <div class="control">Reading ${rows.indexOf(active) + 1} of ${rows.length} ${pager(
   "Stream reading",
   rows.map((r) => [r.key, caseLabel(r.row)]),
   active.key,
 )}</div>
 </div>
 <section class="workgrid">
 <article class="panel dark">
  <div class="row between wrap"><h2>${label(row)}</h2>${badge("Held out")}</div>
  <div id="streamPlot"></div>
 </article>
 <article class="panel pad" id="streamEstimate">
 <div class="row between wrap"><h2>Estimated carbon</h2>${btn("Largest miss", "ghost small", 'id="streamWorst"')}</div>
 <h3 class="answer">${number(estimate)} mg/L</h3>
 <p class="fine">${start}–700 nm · Fit on ${active.n} other readings</p>
 <dl class="facts">
 ${info("Lab measurement", number(row.lab) + " mg/L")}
 ${info("Estimate minus lab", signed(error) + " mg/L")}
 ${info("Channels used", 701 - start + " of 451")}
 ${info("Test RMSE", number(rmse) + " mg/L · " + group.n + " readings")}
 ${info("Negative estimates", score.negative_estimates + " / " + group.n)}
 </dl>
 <div class="outcome ${estimate < 0 || start !== 250 ? "caution" : ""}"><strong>${estimate < 0 ? "Invalid negative estimate" : start === 250 ? "Original comparison" : "Exploratory wavelength range"}</strong>
 <p>${estimate < 0 ? "The fit returned a physically impossible value. The error still counts. " : start !== 250 ? "We tested this range after seeing the first results. " : ""}${tests[test][1]}</p></div>
 </article>
 </section>
 <p class="under">${label(row)} · Published absorption coefficients in m⁻¹. The graph shows only the channels supplied to this fit. The axes rescale as the range changes.</p>
 <section class="panel pad streamRanges">
 <div class="row between wrap"><h2>What changes when we remove wavelengths?</h2>${badge(scope + " · " + group.n + " readings")}</div>
 <p>Choose a bar to refit the model. A shorter bar means lower root mean squared error in mg/L.</p>
 <div class="streamBars">${bars}</div>
 <p class="fine">The original fit used 250–700 nm. The other four ranges reuse the same test readings. Choosing a winner here requires a fresh test on independent samples.</p>
 </section>
 <section class="panel pad" id="streamMethods">
 <div class="row between wrap"><h2>Original model comparison</h2>${badge(tests[test][0])}</div>
 <p>These eight models use fixed wavelength ranges. The first four error columns cover ${brook === "All" ? "both brooks" : scope} in mg/L. The final columns show separate results for each brook.</p>
 <div class="scroll"><table class="scoretable"><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>Bias</th><th>Largest miss</th><th>Negative</th><th>Arthur RMSE</th><th>Nelson RMSE</th></tr></thead><tbody>${other}</tbody></table></div>
 <details open><summary>How to interpret this comparison</summary>
 <p>Our main test asked whether full-spectrum ridge improved on 254 nm for a new brook in 2025. The error increased in both brooks. Two-component partial least squares did better in both. Physically impossible negative estimates remain in the scores. Another spectral dataset is needed to check that result.</p>
 <p>The laboratory data cover three stations on two nearby brooks in Massachusetts. Both Arthur stations stay together. Only eight dates per station fall in 2025. Dates and station labels select the groups and never enter the model. This is a separate study from the Finnish water readings.</p>
 <p>The published values are Napierian absorption coefficients. They cannot be interchanged with absorbance in OD or detector counts. No rover observations enter this experiment.</p>
 </details>
 </section>
 ${citation(`${srcLink(report.source, report.attribution)} · ${srcLink(report.license, "CC0 1.0")} · Independent reanalysis with dates paired to lab results and new held-out predictions.`)}
 `,
      );
      const points = observations.axis_nm
        .slice(start - 250)
        .map((x, i) => [x, row.values[i + start - 250]]);
      plot("#streamPlot", [{ name: "Measured · " + start + "–700 nm", points }], "m⁻¹", {
        axis: "Absorption coefficient (m⁻¹)",
        label: "Measured absorption coefficients for " + label(row),
      });
      bindPager(
        rows.map((r) => r.key),
        active.key,
        (key) => {
          state.key = key;
          render("#chooseCase");
        },
      );
      for (const [selector, k] of [
        ["#streamTest", "test"],
        ["#streamStart", "start"],
        ["#streamGroup", "brook"],
      ]) {
        $(selector).onchange = (e) => {
          state[k] = k === "start" ? Number(e.target.value) : e.target.value;
          render(selector);
        };
      }
      $("#streamWorst").onclick = () => {
        state.key = worst(rows).key;
        render("#streamWorst");
      };
      bind("[data-range]", (b) => {
        state.start = Number(b.dataset.range);
        render('[data-range="' + state.start + '"]');
      });
      if (focus) $(focus).focus({ preventScroll: true });
    }
    render();
  };
})();

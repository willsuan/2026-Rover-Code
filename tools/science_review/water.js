// Paired reference values with out-of-site and out-of-region predictions.
(function () {
  "use strict";
  const S = globalThis.Science;
  const {
    $,
    assets,
    esc,
    select,
    number,
    signed,
    btn,
    badge,
    title,
    info,
    citation,
    srcLink,
    replace,
    bind,
    onReplace,
  } = S;
  if (!assets.water) return;
  const { points, report } = assets.water;
  const matrix = { runoff: "Runoff", porewater: "Soil porewater" };
  const split = { site: "Whole sites", region: "Whole regions" };
  const methods = {
    linear: "Linear regression",
    isotonic: "Isotonic regression",
    mean: "Training mean",
  };
  const state = {
    waterSet: "runoff",
    waterSplit: "site",
    waterModel: "linear",
    view: "predictions",
    highlight: "",
  };
  const region = Object.fromEntries(
    Object.entries(report.regions).flatMap(([k, v]) => v.map((s) => [s, k])),
  );
  function scatter(points) {
    const root = $("#waterPlot"),
      canvas = $("#waterSvg");
    const paired = state.view === "predictions";
    const focus = points.filter((p) => p.active);
    const entries = focus.slice().sort((a, b) => a.x - b.x || a.y - b.y);
    let selected = entries.reduce((a, b) => (a.error > b.error ? a : b));
    let dot;
    const coord = (p) => `cx="${p.px}" cy="${p.py}"`;
    const point = (p) =>
      `<circle ${coord(p)} r="${p.active ? 3.45 : 2.6}" fill="${p.active ? (p.outside ? "#cca4ff" : "#68e3c2") : "#526573"}" opacity="${p.active ? 0.65 : 0.35}"/>`;
    function show(p) {
      selected = p;
      dot.setAttribute("cx", p.px);
      dot.setAttribute("cy", p.py);
      $("#waterPoint").innerHTML = `<span>${esc(p.site)} · ${number(p.uv, 3)} cm⁻¹</span>
        <span class="s0">Lab ${number(p.doc)} mg/L</span><span class="s1">Estimate ${number(p.estimate)} mg/L</span>
        <span>Δ ${signed(p.estimate - p.doc)} mg/L</span><span class="${p.outside ? "outsideUV" : ""}">${p.outside ? "Outside" : "Inside"} training range · ${number(p.lo, 3)}–${number(p.hi, 3)} cm⁻¹</span>`;
      canvas.setAttribute(
        "aria-label",
        $("#waterPoint").textContent + " · Arrow keys step through the selected group",
      );
    }
    function draw() {
      const w = root.clientWidth,
        h = root.clientHeight;
      if (w < 140 || h < 150) return;
      const l = 42,
        r = w - 20,
        t = 31,
        b = h - 39;
      const ticks = w < 470 ? 4 : 6;
      function scale(values) {
        const min = Math.min(0, ...values),
          max = Math.max(...values);
        const step = (max - min) / ticks,
          base = 10 ** Math.floor(Math.log10(step));
        const stepSize =
          ([1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((v) => v * base >= step) || 10) * base;
        const count = Math.ceil(max / stepSize) - Math.floor(min / stepSize);
        return Array.from(
          { length: count + 1 },
          (_, i) => (i + Math.floor(min / stepSize)) * stepSize,
        );
      }
      const both = points.flatMap((p) => [p.x, p.y]);
      const xt = scale(paired ? both : points.map((p) => p.x)),
        yt = paired ? xt : scale(points.map((p) => p.y));
      const sx = (x) => l + ((x - xt[0]) / (xt.at(-1) - xt[0])) * (r - l);
      const sy = (y) => b - ((y - yt[0]) / (yt.at(-1) - yt[0])) * (b - t);
      for (const p of points) {
        p.px = sx(p.x);
        p.py = sy(p.y);
      }
      const axes = `<g fill="#b6cad0" font-family="ui-monospace, monospace" font-size="11">
        ${xt.map((x) => `<path stroke="#28404c" d="M${sx(x)} ${t}V${b}"/><text x="${sx(x)}" y="${b + 18}" text-anchor="middle">${+x.toPrecision(4)}</text>`).join("")}
        ${yt.map((y) => `<path stroke="#28404c" d="M${l} ${sy(y)}H${r}"/><text x="${l - 9}" y="${sy(y) + 4}" text-anchor="end">${+y.toPrecision(4)}</text>`).join("")}
        <text x="${l}" y="14">${paired ? "Estimate" : "Lab value"} (mg/L)</text>
        <text text-anchor="end" x="${r}" y="${h - 2}">${paired ? "Lab value (mg/L)" : "UV254 (cm⁻¹)"}</text></g>`;
      canvas.setAttribute("viewBox", `0 0 ${w} ${h}`);
      canvas.innerHTML =
        axes +
        (paired
          ? `<path stroke="#f5bd6b" stroke-width="1.5" stroke-dasharray="6 5" d="M${l} ${b}L${r} ${t}"/>`
          : "") +
        points
          .filter((p) => !p.active)
          .map(point)
          .join("") +
        focus.map(point).join("") +
        '<circle r="5.5" fill="#f5bd6b" stroke="#14252f" stroke-width="1.5"/>';
      dot = canvas.lastElementChild;
      show(selected);
    }
    const pick = (e) => {
      if (!dot) return;
      const rect = canvas.getBoundingClientRect();
      const d = (p) => (p.px - e.clientX + rect.x) ** 2 + (p.py - e.clientY + rect.y) ** 2;
      show(focus.reduce((a, b) => (d(a) < d(b) ? a : b)));
    };
    canvas.onpointermove = canvas.onpointerdown = pick;
    canvas.onkeydown = (e) => {
      const i = entries.indexOf(selected);
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        show(entries[(i + (e.key === "ArrowRight" ? 1 : -1) + entries.length) % entries.length]);
      } else if (e.key === "Home" || e.key === "End") {
        e.preventDefault();
        show(entries[e.key === "Home" ? 0 : entries.length - 1]);
      }
    };
    $("#largestWaterError").onclick = () =>
      show(entries.reduce((a, b) => (a.error > b.error ? a : b)));
    const observer = new ResizeObserver(draw);
    observer.observe(root);
    onReplace(() => observer.disconnect());
    draw();
  }

  S.water = (rail) => {
    const st = state;
    const key = st.waterSplit + "_" + st.waterModel;
    const experiments = report.results.filter(
      (r) => r.matrix === st.waterSet && r.split === st.waterSplit,
    );
    const run = experiments.find((r) => r.model === st.waterModel);
    const source = points[st.waterSet];
    const keyFor = (p) => (st.waterSplit === "site" ? p.site : region[p.site]);
    // Use only the optical inputs from other groups to set each range.
    const intervals = new Map(
      Object.keys(run.groups).map((g) => {
        const uv = source.filter((p) => keyFor(p) !== g).map((p) => p.uv);
        return [g, [Math.min(...uv), Math.max(...uv)]];
      }),
    );
    const all = source.map((p) => {
      const [lo, hi] = intervals.get(keyFor(p));
      return {
        ...p,
        lo,
        hi,
        outside: p.uv < lo || p.uv > hi,
        active:
          !st.highlight || (st.waterSplit === "site" ? p.site : region[p.site]) === st.highlight,
        estimate: p[key],
        error: Math.abs(p.doc - p[key]),
        x: st.view === "predictions" ? p.doc : p.uv,
        y: st.view === "predictions" ? p[key] : p.doc,
      };
    });
    const subset = all.filter((p) => p.active);
    const rangeRows = [false, true]
      .map((outside) => {
        const selected = subset.filter((p) => p.outside === outside);
        const n = selected.length;
        const rmse = n > 0 ? Math.sqrt(selected.reduce((t, p) => t + p.error ** 2, 0) / n) : null;
        const worst = n > 0 ? Math.max(...selected.map((p) => p.error)) : null;
        return `<tr><td>${outside ? "Outside · withhold" : "Inside · keep"}</td>
      <td>${n} / ${subset.length}</td><td>${number((100 * n) / subset.length, 1)}%</td><td>${number(rmse)}</td><td>${number(worst)}</td></tr>`;
      })
      .join("");
    const group = st.highlight ? run.groups[st.highlight] : run.overall;
    const fail = Object.keys(run.groups).filter((g) => run.groups[g].r2 < 0);
    const stats = (r) =>
      `<td>${r.n}</td><td>${number(r.rmse)}</td><td>${number(r.mae)}</td><td>${signed(r.bias)}</td><td class="${r.r2 < 0 ? "negative" : ""}">${number(r.r2, 3)}</td><td>${number(r.worst_abs_error)}</td>`;
    const modelRows = experiments
      .map(
        (r) =>
          `<tr class="${st.waterModel === r.model ? "picked" : ""}"><td>${btn(methods[r.model], "link", `data-alternative="${r.model}"`)}</td>${stats(r.overall)}</tr>`,
      )
      .join("");
    const trials = [["", run.overall], ...Object.entries(run.groups)];
    const groupRows = trials
      .map(
        ([g, r]) =>
          `<tr class="${st.highlight === g ? "picked" : ""}"><td>${btn(esc(g || "Pooled"), "link", `data-watergroup="${esc(g)}"`)}</td>${stats(r)}</tr>`,
      )
      .join("");
    const table = (h, body) =>
      `<div class="scroll"><table class="scoretable"><thead><tr><th>${h}</th><th>Readings</th><th>RMSE</th><th>MAE</th><th>Bias</th><th>R²</th><th>Largest error</th></tr></thead><tbody>${body}</tbody></table></div>`;
    const sites = st.waterSplit === "site";
    const range = report.selection[st.waterSet];
    replace(
      rail +
        title(
          "04 &nbsp; / &nbsp; DISSOLVED CARBON",
          "How well does one band work?",
          "Compare independent laboratory values with predictions for Finnish peatland water. Each point was held out from its own fit.",
          badge("UV absorbance · 254 nm", "blue"),
        ) +
        `
      <section class="panel toolbar mineraltools">
         ${select("waterSet", "Water source", Object.entries(matrix), st.waterSet)}
         ${select("waterSplit", "Hold out", Object.entries(split), st.waterSplit)}
         ${select("waterModel", "Model", Object.entries(methods), st.waterModel)}
         ${select(
           "highlight",
           "Highlight",
           trials.map(([id, r]) => [id, (id || "All") + " · " + r.n + " readings"]),
           st.highlight,
         )}
      </section>
      <section class="workgrid">
        <article class="panel dark">
          <div class="row between wrap"><h2>${st.view === "predictions" ? "Predicted vs measured" : "Source measurements"}</h2>
          ${btn(st.view === "predictions" ? "Show source values" : "Show predictions", "unzoom small", 'id="showSource"')}</div>
          <div class="waterchart">
            <div class="legend"><span class="solid s0">In range</span><span class="solid outsideUV">Outside range</span>${st.highlight ? badge(st.highlight) : ""}${st.view === "predictions" ? '<span class="swatch s1">Perfect agreement</span>' : ""}</div>
            <div id="waterPlot"><svg role="img" tabindex="0" width="100%" height="100%" id="waterSvg"></svg></div>
            <div id="waterPoint" class="chartread"></div>
            <div class="row between wrap"><span class="charthelp">Point or use ← → to inspect a reading</span>${btn("Largest error", "unzoom small", 'id="largestWaterError"')}</div>
          </div>
        </article>
        <article class="panel pad">
          <div class="row between wrap"><h2>${esc(st.highlight || "Pooled results")}</h2>${badge(group.n + " readings")}</div>
          <h3 class="answer">${number(group.rmse)} mg/L</h3>
          <p class="fine">Root mean squared error · ${methods[st.waterModel]}</p>
          <dl class="facts">
            ${info("Mean absolute error", number(group.mae) + " mg/L")}
            ${info("Bias", signed(group.bias) + " mg/L")}
            ${info("R²", number(group.r2, 3))}
            ${info("Largest absolute error", number(group.worst_abs_error) + " mg/L")}
            ${info("Outside training UV range", group.outside_range + " / " + group.n)}
          </dl>
          <div class="outcome ${fail.length ? "caution" : ""}"><strong>${fail.length ? "Negative R² on " + esc(fail.join(", ")) : "Positive R² in every held-out group"}</strong>
          <p>${fail.length ? "The group’s own mean, known only in hindsight, explains more than this model." : "The model still misses individual samples. Inspect the largest error on the plot."}</p></div>
        </article>
      </section>
      <p class="under">The reference value is dissolved organic carbon in mg/L. The optical measurement is UV254 in cm⁻¹. An absorbance value in OD from a different setup cannot be substituted directly.</p>
      <section class="panel pad">
        <div class="row between wrap"><h2>When would a range check help?</h2>${badge(st.highlight || "All readings")}</div>
        <p>Explore a rule that withholds an estimate if its UV reading falls outside the range in that fold’s training data. The values below include errors for the withheld readings so the tradeoff stays visible.</p>
        <div class="scroll"><table class="scoretable" id="rangeEffect"><thead><tr><th>UV254</th><th>Readings</th><th>Share</th><th>RMSE</th><th>Largest error</th></tr></thead><tbody>${rangeRows}</tbody></table></div>
        <p class="fine">Errors are in mg/L. A dash means there were no readings in this subset. This retrospective check does not guarantee that an in-range result is reliable.</p>
      </section>
      <section class="panel pad">
        <div class="row between wrap"><h2>Model comparison</h2>${badge(matrix[st.waterSet] + " · " + split[st.waterSplit])}</div>
        <p>Choose a model to see its predictions. Errors and bias are in mg/L. All models use the same held-out groups.</p>
        ${table("All groups", modelRows)}
        <h3>${methods[st.waterModel]} · errors by ${sites ? "site" : "region"}</h3>
        <p class="fine">Choose a row to highlight those points. Bias is the estimate minus the laboratory result.</p>
        ${table(sites ? "Site" : "Region", groupRows)}
        <details open><summary>What the comparison covers</summary>
          <p>Each test leaves out ${sites ? "one of eight sites" : "one of just two regions, containing six and two sites"} at a time, including every date. The table combines all held-out estimates. Repeated observations from a site are related. The readings do not represent hundreds of independent sites.</p>
          <p>We retained ${range.retained} of ${range.source_rows} site-date rows for this water source, with both reported values positive. The worksheet spans 2008–2022. Source zeros and missing pairs are excluded. The laboratory values range from ${range.doc_range[0]} to ${range.doc_range[1]} mg/L.</p>
          <p>The baseline predicts the training mean. Linear regression fits a straight line and can extrapolate. Isotonic regression fits a nondecreasing curve that stops at its fitted endpoints. No site ID, date, sample chemistry or carbon-normalized variable enters the models.</p>
          <p>These results belong to one Finnish dataset. Water held in soil pores and water running off the land behave differently. Neither estimates carbon by mass in dry soil. No CU instrument data were used.</p>
        </details>
      </section>
      ${citation(`Independent reanalysis of ${srcLink(report.source, report.attribution)} · ${srcLink(report.license, "CC BY 4.0")} · ${srcLink(report.paper, "Original study")} · Paired observations with new held-out estimates.`)}
    `,
    );
    scatter(all);
    for (const prop of ["waterSet", "waterSplit", "waterModel", "highlight"]) {
      $("#" + prop).onchange = (e) => {
        st[prop] = e.target.value;
        if (prop === "waterSplit" || prop === "waterSet") st.highlight = "";
        S.water(rail);
      };
    }
    $("#showSource").onclick = () => {
      st.view = st.view === "predictions" ? "raw" : "predictions";
      S.water(rail);
    };
    bind("[data-alternative]", (b) => {
      st.waterModel = b.dataset.alternative;
      st.highlight = "";
      S.water(rail);
      window.scrollTo(0, 0);
    });
    bind("[data-watergroup]", (b) => {
      st.highlight = b.dataset.watergroup;
      S.water(rail);
      window.scrollTo(0, 0);
    });
  };
})();

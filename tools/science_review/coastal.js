// Independent check on public coastal absorption coefficients. No field input.
(function () {
  "use strict";
  const S = globalThis.Science;
  if (!S.assets.streams?.coastal) return;
  const {
    $,
    esc,
    badge,
    title,
    select,
    btn,
    number,
    signed,
    pager,
    bindPager,
    srcLink,
    citation,
    replace,
    plot,
  } = S;
  const { observations, external, coastal, report } = S.assets.streams;
  const surveys = {
    All: "Both surveys",
    Atchafalaya: "Atchafalaya · 2007",
    Mississippi_Plume: "Mississippi plume · 2000",
  };
  const methods = {
    uv254: "Line at 254 nm",
    pls2: "Original PLS",
    post_zero: "Zero-intercept PLS",
  };
  const state = { survey: "All", model: "pls2", key: "Mississippi_Plume/sample-090" };
  const key = (r) => r.campaign + "/" + r.station;
  const date = (d) => d.slice(0, 4) + "-" + d.slice(4, 6) + "-" + d.slice(6, 8);
  const [lo, hi] = external.training.uv254_range;
  const outside = (r) => r.values[4] < lo || r.values[4] > hi;

  function fitCoast() {
    const predict = globalThis.RoverStreamFit.transfer(observations.rows);
    const rows = coastal.map((r) => ({ ...r, estimates: predict(r.values) }));
    // Check all three methods in each campaign before showing any estimate.
    for (const name of Object.keys(surveys)) {
      const group = rows.filter((r) => name === "All" || r.campaign === name);
      const saved = external.groups[name];
      for (const k of Object.keys(methods)) {
        const rmse = Math.sqrt(
          group.reduce((s, r) => s + (r.estimates[k] - r.lab) ** 2, 0) / group.length,
        );
        const m = saved.models[k];
        if (
          group.length !== saved.n ||
          !Number.isFinite(rmse) ||
          !Number.isFinite(m.rmse) ||
          Math.abs(rmse - m.rmse) > 1e-6 ||
          group.filter((r) => r.estimates[k] < 0).length !== m.negative_estimates
        )
          throw Error("Coastal estimates disagree with the verified comparison");
      }
    }
    return rows;
  }
  // All estimates for the same reading share a linear scale, including negatives.
  function markers(r) {
    const estimates = Object.entries(methods);
    const values = [r.lab, ...Object.values(r.estimates)];
    const min = Math.min(0, ...values),
      max = Math.max(...values);
    const pos = (x) => 3 + (94 * (x - min)) / (max - min);
    return estimates
      .map(([k, label]) => {
        const v = r.estimates[k];
        return `<div class="coastMark ${v < 0 ? "impossible" : ""}">
        <div class="row between wrap"><strong>${label}</strong><b>${number(v, 3)} mg/L</b></div>
        <div class="coastScale" aria-hidden="true"><i style="left:${pos(r.lab)}%"></i><span style="left:${pos(v)}%"></span></div>
        <div class="row between wrap"><span>${v < 0 ? "Invalid negative estimate" : "Estimate minus lab"}</span><span>${signed(v - r.lab, 3)} mg/L</span></div>
      </div>`;
      })
      .join("");
  }
  S.coastal = (rail) => {
    const all = fitCoast();
    function render(focus) {
      const { survey, model } = state;
      const rows = all.filter((r) => survey === "All" || r.campaign === survey);
      const err = (r) => Math.abs(r.estimates[model] - r.lab);
      const worst = rows.reduce((a, b) => (err(a) > err(b) ? a : b));
      const invalid = rows.filter((r) => r.estimates[model] < 0);
      const row = rows.find((r) => key(r) === state.key) ?? worst;
      state.key = key(row);
      const scores = external.groups[survey].models;
      const summary = Object.entries(methods)
        .map(([k, name]) => {
          const m = scores[k];
          return `<tr class="${k === model ? "picked" : ""}"><th scope="row">${name}</th><td>${number(m.rmse, 3)}</td><td>${number(m.mae, 3)}</td><td>${signed(m.bias, 3)}</td><td>${number(m.worst_absolute_error, 3)}</td><td>${m.negative_estimates} / ${rows.length}</td></tr>`;
        })
        .join("");
      const measured = row.values[4];
      replace(
        rail +
          title(
            "06 &nbsp; / &nbsp; GULF OF MEXICO",
            "How well do stream models fit coastal water?",
            "Compare three estimates with a lab measurement from a different survey. All three models train on the same 72 Harvard Forest readings from 2023–24.",
            badge("234 spectra · Fitted locally", "blue"),
          ) +
          `<div class="panel toolbar mineraltools">
          ${select("coastSurvey", "Test survey", Object.entries(surveys), survey)}
          ${select("coastMethod", "Find errors for", Object.entries(methods), model)}
          <div class="control">Reading ${rows.indexOf(row) + 1} of ${rows.length}
            ${pager(
              "Coastal reading",
              rows.map((r) => [key(r), r.station]),
              state.key,
            )}
          </div>
          <div class="coastActions">${btn("Largest miss", "ghost small", 'id="coastWorst"')}
            ${btn(invalid.length ? "Negative (" + invalid.length + ")" : "No negatives", "ghost small", 'id="coastInvalid"' + (invalid.length ? "" : " disabled"))}</div>
        </div>
        <section class="workgrid">
          <article class="panel dark">
            <div class="row between wrap"><h2>${esc(row.station)} · ${date(row.date)}</h2>${badge(surveys[row.campaign])}</div>
            <div id="coastPlot"></div>
          </article>
          <article class="panel pad" id="coastEstimates">
            <h2>Lab result · ${number(row.lab, 3)} mg/L</h2>
            <p class="fine">The vertical mark is the lab result. Each dot is a prediction. All three rows use the same scale for this reading.</p>
            ${markers(row)}
          </article>
        </section>
        <p class="under">Published absorption coefficients, 250–700 nm. The archive contains processed spectra. Negative coefficients remain visible. A negative carbon estimate is physically impossible.</p>
        <section class="panel pad" id="coastSummary">
          <div class="row between wrap"><h2>${surveys[survey]} · ${rows.length} readings</h2>${badge(rows.filter(outside).length + " outside the training range")}</div>
          <div class="outcome ${outside(row) ? "caution" : ""}"><strong>${esc(row.station)} at 254 nm · ${number(measured, 4)} m⁻¹</strong>
          <p>This is ${measured < lo ? "below" : measured > hi ? "above" : "within"} the training range of ${number(lo, 2)}–${number(hi, 2)} m⁻¹. The range check describes a single channel. It does not establish whether a prediction is reliable.</p></div>
          <p>Errors are in mg/L of dissolved organic carbon. Lower RMSE means less error. Bias is the average estimate minus the lab value. All three methods use the same cases.</p>
          <div class="scroll"><table class="scoretable"><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>Bias</th><th>Largest miss</th><th>Negative</th></tr></thead><tbody>${summary}</tbody></table></div>
          <p>${survey === "All" ? "The 254 nm line has the lowest pooled error. The Mississippi plume accounts for 197 of the 234 readings. Switch surveys to see why the ranking changes." : survey === "Atchafalaya" ? "Both full-spectrum fits beat the 254 nm line in this smaller survey." : "This larger survey favors the line. Both full-spectrum fits produce negative values."}</p>
          <details><summary>What was held out?</summary><p>The browser fits the 254 nm line and two partial least squares (PLS) models without any coastal lab values. The second PLS fit forces zero input to give zero output. It was proposed after seeing the Harvard Forest results. All coastal observations predate the training data. Eleven of 245 spectra had no lab result and were left out. This is a transfer check across archives. It does not establish rover accuracy.</p></details>
        </section>
        ${citation(`${srcLink(external.external.source, external.external.credit)} · ${srcLink(external.external.license, "CC BY 4.0")} · Lab carbon converted to mg/L and spectra restricted to 250–700 nm. Training data from ${srcLink(report.source, report.attribution)} · ${srcLink(report.license, "CC0 1.0")}.`)}`,
      );
      const points = observations.axis_nm.map((x, i) => [x, row.values[i]]);
      plot("#coastPlot", [{ name: "Published · 250–700 nm", points }], "m⁻¹", {
        axis: "Absorption coefficient (m⁻¹)",
        label: "Published absorption coefficients for " + row.station,
      });
      bindPager(rows.map(key), state.key, (k) => {
        state.key = k;
        render("#chooseCase");
      });
      $("#coastSurvey").onchange = (e) => {
        state.survey = e.target.value;
        render("#coastSurvey");
      };
      $("#coastMethod").onchange = (e) => {
        state.model = e.target.value;
        render("#coastMethod");
      };
      $("#coastWorst").onclick = () => {
        state.key = key(worst);
        render("#coastWorst");
      };
      if (invalid.length)
        $("#coastInvalid").onclick = () => {
          const i = invalid.indexOf(row);
          state.key = key(invalid[(i + 1) % invalid.length]);
          render("#coastInvalid");
        };
      if (focus) $(focus).focus({ preventScroll: true });
    }
    render();
  };
})();

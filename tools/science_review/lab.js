(function () {
  "use strict";
  const S = globalThis.Science;
  const {
    $,
    esc,
    number,
    signed,
    info,
    btn,
    icons,
    badge,
    select,
    title,
    choices,
    assets,
    citation,
    srcLink,
    plot,
    replace,
    bind,
    pager,
    bindPager,
  } = S;
  const E = globalThis.RoverEstimates;
  const A = assets.absorbance,
    M = assets.minerals,
    F = assets.soil;
  const rail = (current) => `<div class="strip"><div class="switcher">${[
    ["mixtures", "Mixtures", A],
    ["minerals", "Minerals", M],
    ["fields", "Soil carbon", F],
    ["water", "Water", assets.water],
    ["streams", "UV range", assets.streams],
    ["coastal", "Coastal test", assets.streams?.coastal],
    ["library", "Library", assets.library],
  ]
    .map(([mode, label, obj]) =>
      obj
        ? `<a href="#lab/${mode}" ${current === mode ? 'aria-current="page"' : ""}>${label}</a>`
        : "",
    )
    .join("")}</div>
   <span class="quiet">Public research data &nbsp; / &nbsp; Independent of your files</span></div>`;
  const metric = (title, value, desc) =>
    `<div class="metric"><span>${title}</span><strong>${value}</strong><small>${desc}</small></div>`;
  const series = (name, axis, Y) => ({ name, points: axis.map((x, i) => [x, Y[i]]) });
  const labels = {
    "Single standards": "Additive fit",
    "Forward fit": "Learned forward fit",
    "Nearest angle": "Nearest spectrum",
    PLS: "Partial least squares",
    Ridge: "Ridge regression",
  };
  const rowId = (id) => id.replace("row-", "Row ");
  const aState = {
    id: "row-49",
    window: "full",
    method: "Single standards",
    scenario: "observed",
    omit: -1,
    answer: true,
    cutoff: "0.05",
  };
  const effects = [
    ["observed", "Recorded"],
    ["background", "Added drift"],
    ["shift", "4 nm shift"],
  ];
  const names = ["Copper", "Cobalt", "Chromium", "Nickel"];
  const count = (y) => y.filter((v) => v > 0).length;
  const exact = (truth, estimate) =>
    truth.every((x, i) => x > 0 === estimate[i] >= Number(aState.cutoff));
  function assay() {
    const st = aState,
      db = A[st.window],
      c = db.cases.find((r) => r.id === st.id);
    const hidden = st.omit >= 0;
    const outcome = E.diagnostics(db, c.id, st.method, st.scenario, st.omit);
    const method = db.report.methods[st.method],
      score = method.tests[st.scenario];
    const dropped = c.actual[st.omit] > 0;
    const current = db.cases.indexOf(c) + 1;
    const allowed = count(c.actual) === 3;
    const bars = A.components
      .map((el, i) => {
        const scale = A.scale_molar[i] * 1000;
        const v = outcome.estimate[i],
          target = c.actual[i];
        return `<div class="component">
        <div class="row between"><span><strong>${el}</strong> ${names[i]}</span>
          <div class="values">${i === st.omit ? "Omitted" : number(v * scale, 1)} ${st.answer ? `<small>/ ${number(target * scale, 1)}</small>` : ""}</div></div>
        <div class="track" title="Relative to each component’s own largest standard">
           <i style="width:${Math.min(100, v * 100)}%"></i>
           ${st.answer ? `<b style="left:${Math.min(100, target * 100)}%"></b>` : ""}
        </div>
      </div>`;
      })
      .join("");
    const criterion = Number(st.cutoff) * 100;
    const selectedMethod = labels[st.method];
    let note;
    if (hidden) {
      const wrong = outcome.refused !== dropped;
      note = `<div class="outcome ${st.answer && wrong ? "caution" : ""}"><strong>${outcome.refused ? "Unknown · poor fit" : "Accepted by the model"}</strong>
       <p>Relative residual ${number(outcome.score * 100, 1)}% · cutoff ${number(outcome.threshold * 100, 1)}%.
       ${st.answer ? (dropped ? (wrong ? "It missed a component present in this sample." : "It detected a mismatch. It cannot name the missing component.") : "The omitted component is absent from this sample.") : "Reveal the labels to check the decision."}</p></div>`;
    } else {
      const hit = exact(c.actual, outcome.estimate);
      const worst = Math.max(...c.actual.map((v, i) => Math.abs(v - outcome.estimate[i]))) * 100;
      note = `<div class="outcome ${st.answer && !hit ? "caution" : ""}"><strong>${st.answer ? (hit ? "Component set matches" : "Component set differs") : "Reference hidden"}</strong>
        <p>${st.answer ? `${criterion}% cutoff · largest error ${number(worst, 1)}% of one standard’s range.` : "Check the estimate before revealing the workbook label."}</p></div>`;
    }
    const plots = [
      series(st.scenario === "observed" ? "Measured" : "Perturbed input", db.axis, outcome.source),
      series("Reconstructed", db.axis, outcome.reconstructed),
    ];
    const compare = Object.entries(db.report.methods)
      .sort(([, a], [, b]) => a.dev_mae_pct_scale - b.dev_mae_pct_scale)
      .map(([key, row]) => {
        let v = row.tests[st.scenario];
        return `<tr class="${key === st.method && !hidden ? "picked" : ""}">
       <td>${btn(labels[key], "link", "data-fit=" + JSON.stringify(key))} ${key === db.report.selected ? badge("Dev pick", "green") : ""}</td>
       <td>${number(row.dev_mae_pct_scale)}%</td><td><div class="barval"><i style="width:${Math.min(100, v.mae_pct_scale * 10)}%"></i><span>${number(v.mae_pct_scale)}%</span></div></td>
       <td>${v.presence[st.cutoff].exact} / ${v.rows}</td></tr>`;
      })
      .join("");
    const known = A.components.map((element, i) => [i, "Hide " + element]);
    const displayWindow = st.window === "full" ? "380.5–899.5 nm" : "420.1–780 nm";
    const titleRow = title(
      "01 &nbsp; / &nbsp; ABSORBANCE STUDY",
      "Mixture analysis",
      "Test five models on 30 measured mixtures withheld from training.",
      badge("Teaching data", "blue"),
    );
    replace(
      rail("mixtures") +
        titleRow +
        `
    <div class="panel toolbar">
      <div class="control">Test case ${current} of ${db.cases.length}
       ${pager(
         "Choose workbook row",
         db.cases.map((o) => [o.id, rowId(o.id)]),
         st.id,
       )}</div>
      ${select(
        "model",
        "Model",
        Object.keys(labels).map((k) => [k, labels[k]]),
        st.method,
      )}
      ${select(
        "window",
        "Wavelengths",
        [
          ["full", "380.5–899.5 nm"],
          ["visible", "420–780 nm"],
        ],
        st.window,
      )}
      ${select("effect", "Signal", effects, st.scenario)}
      ${select("omit", "Reference library", [[-1, "All four"], ...known], st.omit)}
    </div>
    <div class="workgrid">
      <article class="panel dark">
        <div class="row between"><h2>Absorbance spectrum</h2><span class="micro">${db.axis.length} channels</span></div>
        <div id="mainPlot"></div>
      </article>
      <article class="panel pad estimates">
        <div class="row between"><h2>Components</h2>${btn(icons.show + (st.answer ? "Hide labels" : "Reveal labels"), "subtle small", 'id="answer" aria-pressed="' + st.answer + '"')}</div>
        <div class="legend bars"><span class="solid">Estimate</span>${st.answer ? '<span class="tick">Published</span>' : ""} <span>mmol/L</span></div>
        ${bars}${note}
      </article>
    </div>
    <p class="under">${hidden ? "Hiding a reference uses the raw three-standard fit on recorded three-component mixtures. The cutoff comes from the remaining development samples." : `${selectedMethod} · ${displayWindow}. ${method.variant.detrend ? "The model removes a straight baseline. " : ""}The dashed curve combines the fitted amounts with the original single standards. Each bar uses that component’s own scale.`}</p>
    <div class="trio">
      ${
        hidden
          ? metric("Missing components caught", "62 / 72", "Four libraries on the same 24 rows") +
            metric("Low-level misses", "10 / 24", "Every miss was at 10% of its scale") +
            metric("False refusals", "0 / 24", "Known cases in this experiment only")
          : metric(
              "Scaled mean error",
              number(score.mae_pct_scale) + "%",
              "Across all four components and 30 rows",
            ) +
            metric(
              "Exact component sets",
              score.presence[st.cutoff].exact + " / 30",
              "At " + criterion + "% of each standard’s range",
            ) +
            metric(
              "Worst single error",
              number(score.worst_cell_pct_scale) + "%",
              "One component in one mixture",
            )
      }
    </div>
    <div class="panel pad">
      <div class="row between wrap"><h2>Model comparison</h2>${badge("Complete library · " + effects.find((e) => e[0] === st.scenario)[1])}</div>
      <div class="row between wrap cutoff"><h3>What counts as present?</h3>
         ${choices(
           "Illustrative presence threshold",
           "cutoff",
           [
             ["0.025", "2.5%"],
             ["0.05", "5%"],
             ["0.1", "10%"],
           ],
           st.cutoff,
         )}
      </div>
      <p id="calls">For the complete library, count an estimate at or above ${criterion}% of each component’s highest standard. ${selectedMethod} made ${score.presence[st.cutoff].missed} missed and ${score.presence[st.cutoff].spurious} extra calls across all 30 rows. This threshold changes the calls only. It is illustrative.</p>
      <p>We used 20 single-component and 30 two-component records for development. The test contains 24 three-component and 6 four-component mixtures. All belong to one four-component library.</p>
      <div class="scroll"><table><thead><tr><th>Model</th><th>Development error</th><th>Test error</th><th>Exact sets</th></tr></thead><tbody>${compare}</tbody></table></div>
      <details><summary>How to interpret the results</summary>
        <p>Development held out each two-component combination in turn. The model with the smallest development error was selected before looking at the test scores. Each output is scaled by its own largest single standard. These scales are independent. The four bars do not sum to 100%.</p>
        <p>On the full recorded axis, the additive fit matches all 30 component sets at 5%. At 10% it matches only 15. Its worst error is on workbook row 31. The nearest-spectrum method can only return components found together in a development row, at most two. It is a baseline with a known limit.</p>
        <p>Two binary series in worksheet rows 72–81 show a reversed trend relative to their labels. We kept the published labels intact. Removing both series from training and scoring changes the full-range development winner to partial least squares. No second instrument or site was evaluated here.</p>
        <p>Added drift is an artificial upward ramp from +0.002 to +0.022 OD over detector columns. The wavelength perturbation samples the curve 4 nm to the right with edge replication. Perturbed examples reuse the same test rows. Library omissions count repeated tests of each of 24 rows.</p>
      </details>
      <div class="row wrap examples"><span>Inspect a case</span>${btn("Missed omission", "ghost small", 'id="miss"')}${btn("Correct refusal", "ghost small", 'id="reject"')}${btn("Largest error", "ghost small", 'id="worst"')}</div>
    </div>
    ${citation(`${srcLink(A.url, "David Harvey · ASDL, Chemistry LibreTexts")} &nbsp; / &nbsp; ${srcLink(A.license, "CC BY-NC-SA 4.0")} · Adapted measurements, regression and display. Educational use. No classification of rover files.`)}
   `,
    );
    plot("#mainPlot", plots, "OD", {
      axis: "Absorbance (OD)",
      label: "Measured input and standard-based reconstruction in optical density",
    });
    $("#model").disabled = hidden;
    $("#effect").disabled = hidden;
    bindPager(
      db.cases.map((r) => r.id),
      st.id,
      (id) => {
        st.id = id;
        if (count(db.cases.find((r) => r.id === id).actual) !== 3) st.omit = -1;
        assay();
      },
    );
    $("#model").onchange = (e) => {
      st.method = e.target.value;
      assay();
    };
    $("#window").onchange = (e) => {
      st.window = e.target.value;
      assay();
    };
    $("#effect").onchange = (e) => {
      st.scenario = e.target.value;
      assay();
    };
    $("#omit").onchange = (e) => {
      st.omit = Number(e.target.value);
      if (st.omit >= 0) {
        st.scenario = "observed";
        st.method = "Single standards";
        if (!allowed) {
          st.id = "row-49";
          S.toast("The omission test uses three-component rows. Switched to row 49.");
        }
      }
      assay();
    };
    $("#answer").onclick = () => {
      st.answer = !st.answer;
      assay();
    };
    bind("[data-cutoff]", (b) => {
      st.cutoff = b.dataset.cutoff;
      assay();
    });
    bind("[data-fit]", (b) => {
      st.method = b.dataset.fit;
      st.omit = -1;
      assay();
      window.scrollTo(0, 0);
    });
    const showcase = (id, omit) => {
      Object.assign(st, {
        id,
        omit,
        window: "full",
        answer: true,
        cutoff: "0.05",
        scenario: "observed",
        method: "Single standards",
      });
      assay();
      window.scrollTo(0, 0);
    };
    $("#miss").onclick = () => showcase("row-49", 0);
    $("#reject").onclick = () => showcase("row-49", 1);
    $("#worst").onclick = () => showcase("row-31", -1);
  }

  const mState = { id: "f4-r7311", category: "known", match: "shape", filter: "all", reveal: true };
  const methods = { angle: "Spectral angle", shape: "Shape matching", ridge: "Ridge classifier" };
  const buckets = {
    known: "Known classes",
    unknown: "Outside library",
    mixture: "Artificial blends",
  };
  function mineral() {
    const st = mState;
    const right = (e, k) =>
      e.category === "known" ? e[k].accepted && e[k].label === e.actual : !e[k].accepted;
    const filter = (e) =>
      e.category === st.category &&
      (st.filter === "all" ||
        (st.filter === "errors" && !right(e, st.match)) ||
        (st.filter === "refused" && !e[st.match].accepted));
    let cases = M.cases.filter(filter);
    if (!cases.length) {
      st.filter = "all";
      cases = M.cases.filter(filter);
    }
    const ex = cases.find((e) => e.id === st.id) || cases[0];
    st.id = ex.id;
    const known = M.cases.filter((e) => e.category === "known");
    const unknown = M.cases.filter((e) => e.category === "unknown");
    const blends = M.cases.filter((e) => e.category === "mixture");
    const selected = ex[st.match],
      candidate = M.traces[ex.neighbors[0].id],
      isKnown = ex.category === "known";
    const testVector = M.axis.map(
      (_, i) => ex.ids.reduce((s, id) => s + M.traces[id].values[i], 0) / ex.ids.length,
    );
    const counted = (rows, fn) => rows.filter(fn).length;
    const compare = Object.keys(methods)
      .map((k) => {
        const n = known.filter((e) => e[k].accepted);
        return `<tr class="${st.match === k ? "picked" : ""}"><td>${btn(methods[k], "link", 'data-classifier="' + k + '"')}</td>
      <td>${counted(known, (e) => e[k].label === e.actual)} / 69</td>
      <td>${n.length} / 69</td>
      <td>${counted(n, (e) => e[k].label !== e.actual)} / ${n.length}</td>
      <td>${counted(unknown, (e) => e[k].accepted)} / 41</td>
      <td>${counted(blends, (e) => e[k].accepted)} / 416</td></tr>`;
      })
      .join("");
    const decision = selected.accepted ? selected.label : "Unknown";
    const truth = ex.category === "mixture" ? "Blend of " + ex.actual : ex.actual;
    const valid = right(ex, st.match);
    const judgment = isKnown
      ? selected.accepted
        ? valid
          ? "Correct label"
          : "Wrong label"
        : "Known specimen withheld"
      : selected.accepted
        ? ex.category === "mixture"
          ? "Blend accepted as one label"
          : "Unseen class accepted"
        : "Correctly withheld";
    replace(
      rail("minerals") +
        title(
          "02 &nbsp; / &nbsp; USGS REFLECTANCE STUDY",
          "Mineral matching",
          "See how three methods handle held-out specimens, new minerals and ambiguous inputs.",
          badge(ex.category === "mixture" ? "Artificial blend" : "Library measurement", "blue"),
        ) +
        `
     <div class="panel toolbar mineraltools">
       ${select("bucket", "Challenge", Object.entries(buckets), st.category)}
       ${select("classifier", "Method", Object.entries(methods), st.match)}
       ${select(
         "casefilter",
         "Show",
         [
           ["all", "All cases"],
           ["errors", "Errors & misses"],
           ["refused", "Refusals"],
         ],
         st.filter,
       )}
       <div class="control">Case ${cases.indexOf(ex) + 1} of ${cases.length} ${pager(
         "Mineral case",
         cases.map((e) => [e.id, e.id.toUpperCase()]),
         st.id,
       )}</div>
     </div>
     <div class="workgrid">
       <article class="panel dark"><div class="row between"><h2>Reflectance</h2><span class="micro">420–780 nm</span></div><div id="mineralPlot"></div></article>
       <article class="panel pad">
         <div class="row between wrap"><h2>Model decision</h2>${btn(icons.show + (st.reveal ? "Hide label" : "Reveal label"), "small subtle", 'id="reveal"')}</div>
         <h3 class="answer">${esc(decision)}</h3>
         ${st.reveal ? badge(judgment, valid ? "green" : "amber") : badge("Reference hidden")}
         <dl class="facts">
           ${st.reveal ? info("Reference", truth) : ""}
           ${info("Candidate", selected.label)}
           ${info("Mismatch score", number(selected.score, 5))}
           ${info("Refuse above", number(selected.threshold, 5))}
           ${info("Held-out fold", ex.fold + " of 5")}
         </dl>
         <p class="fine">A lower mismatch score means closer support in the training library. The cutoff uses training data alone. This score is not a probability.</p>
       </article>
     </div>
     <div class="under">The dashed spectrum always shows the closest training reference by angle, ${esc(candidate.label)} (${number(ex.neighbors[0].angleDeg, 2)}°). The selected model can favor another label.</div>
     <article class="panel pad">
       <div class="row between wrap"><h2>What gets through?</h2>${badge("9 known classes · 12 withheld")}</div>
       <p>We held out all measurements of the same specimen group together. The blends are equal-weight averages of held-out curves. Their parents repeat across cases.</p>
       <div class="scroll"><table><thead><tr><th>Method</th><th>Forced correct</th><th>Known accepted</th><th>Errors in accepted</th><th>Outside accepted</th><th>Blends accepted</th></tr></thead>
        <tbody>${compare}</tbody></table></div>
       <div class="row examples wrap"><span>Inspect a case</span>${btn("Clay confusion", "ghost small", 'data-example="f4-r7311"')}${btn("Unknown accepted", "ghost small", 'data-example="f1-r1515"')}${btn("A blend", "ghost small", 'data-example="f1-r154-r599"')}</div>
       <details><summary>Specimen records and study limits</summary>
        <p>${st.reveal ? ex.ids.map((id) => esc(id + " · " + M.traces[id].name)).join(" + ") : "Reveal the reference to see the source names."}</p>
        <p>Closest by spectral angle: ${ex.neighbors.map((v) => esc(M.traces[v.id].name) + " (" + number(v.angleDeg, 2) + "°)").join(" and ")}.</p>
        <p>Reflectance uses a fractional scale. Each trace comes from a Beckman reference on a 5 nm grid, rounded to six decimals for display. The model used unrounded values. A catalog label is not a guarantee of mineral purity. Neither reflectance nor these scores are interchangeable with absorbance or detector counts.</p>
       </details>
     </article>
     ${citation(`${srcLink(M.sourceUrl, "Kokaly et al. · USGS Spectral Library v7")} · CC0 1.0 · Resampled catalog data and held-out comparisons. The mixtures in this view are synthetic.`)}
   `,
    );
    plot(
      "#mineralPlot",
      [
        series(ex.ids.length === 1 ? "Measured specimen" : "Synthetic blend", M.axis, testVector),
        series("Angle neighbor", M.axis, candidate.values),
      ],
      "fraction",
      { axis: "Reflectance (fraction)", label: "Query and closest reference by spectral angle" },
    );
    bindPager(
      cases.map((o) => o.id),
      st.id,
      (id) => {
        st.id = id;
        mineral();
      },
    );
    $("#bucket").onchange = (e) => {
      st.category = e.target.value;
      st.filter = "all";
      mineral();
    };
    $("#classifier").onchange = (e) => {
      st.match = e.target.value;
      mineral();
    };
    $("#casefilter").onchange = (e) => {
      st.filter = e.target.value;
      mineral();
    };
    $("#reveal").onclick = () => {
      st.reveal = !st.reveal;
      mineral();
    };
    bind("[data-classifier]", (b) => {
      st.match = b.dataset.classifier;
      mineral();
      window.scrollTo(0, 0);
    });
    bind("[data-example]", (b) => {
      let t = M.cases.find((e) => e.id === b.dataset.example);
      Object.assign(st, {
        id: t.id,
        category: t.category,
        filter: "all",
        reveal: true,
        match: "shape",
      });
      mineral();
      window.scrollTo(0, 0);
    });
  }
  const soilNames = {
    mean: "Training mean",
    brightness: "One brightness value",
    ridge: "Linear ridge",
    pls: "Partial least squares",
    rbf: "Gaussian kernel ridge",
    inner_choice: "Model selected on training fields",
  };
  let soilBand = "visible";
  function soilModels() {
    const models = assets.soilModels,
      group = models.results.filter(
        (r) => r.window === soilBand && Object.hasOwn(soilNames, r.model),
      );
    const base = group.find((r) => r.model === "ridge"),
      nonlinear = group.find((r) => r.model === "rbf");
    const wins = (m) => models.fields.filter((k) => m.fields[k].rmse < base.fields[k].rmse).length;
    const rows = group
      .map(
        (m) => `<tr class="${m === base ? "picked" : ""}">
     <td>${soilNames[m.model]}</td><td>${number(m.overall.rmse, 3)}</td><td>${number(m.overall.mae, 3)}</td>
     <td>${number(m.worst_field_rmse, 3)}</td><td>${m === base ? "Benchmark" : wins(m) + " / 6"}</td>
     ${models.fields.map((k) => `<td class="${m.fields[k].r2 < 0 ? "negative" : ""}" title="Field ${k} · R² ${number(m.fields[k].r2, 3)}">${number(m.fields[k].rmse)}</td>`).join("")}
     </tr>`,
      )
      .join("");
    const main = 100 * (nonlinear.overall.rmse / base.overall.rmse - 1);
    return `<section class="panel pad" id="soilModels">
     <div class="row between wrap"><h2>Did more complex ML help?</h2>
       ${choices(
         "Comparison spectrum",
         "soilband",
         Object.entries(models.windows_nm).map(([k, v]) => [k, v.join("–") + " nm"]),
         soilBand,
       )}</div>
     <p>We repeated the comparison on the same 386 samples. This time, both model tuning and testing held out whole fields. The earlier experiment tuned on locations. That difference can change the linear result.</p>
     <div class="trio inpanel">
       ${metric("Kernel vs linear error", signed(main, 1) + "%", "Change in pooled RMSE")}
       ${metric("Fields improved", wins(nonlinear) + " / 6", "Lower RMSE with the kernel")}
       ${metric("Worst field", number(nonlinear.worst_field_rmse, 2) + " g/kg", "Linear benchmark " + number(base.worst_field_rmse, 2) + " g/kg")}
     </div>
     <div class="scroll"><table class="scoretable"><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>Worst</th><th>Wins</th>${models.fields.map((k) => "<th>" + k + "</th>").join("")}</tr></thead><tbody>${rows}</tbody></table></div>
     <p class="fine">Error in g/kg of soil. Columns A–F show each field’s RMSE. Rust numbers mark negative R² on that field. Wins count fields with lower RMSE than linear ridge. The final row selects a model separately for each test using the five remaining fields.</p>
     <details><summary>How we judged consistency</summary>
       <p>To prefer a more complex model, we looked for lower pooled and average field RMSE, no increase in the worst field and improvement on at least four fields. Neither the nonlinear model nor partial least squares met all four checks at any tested wavelength range.</p>
       <p>This follow-up is exploratory. The original aggregate results were already known. These are six fields from a single region and laboratory. The ranges test information content and do not imply a particular detector is available to the rover.</p>
     </details>
   </section>`;
  }
  let fWindow = "visible";
  function fields() {
    const pick = (split, window) => F.results.find((r) => r.split === split && r.window === window);
    const within = pick("location", fWindow),
      unseen = pick("field", fWindow),
      baseline = pick("field", "none");
    const delta = (unseen.overall.rmse / within.overall.rmse - 1) * 100;
    const max = Math.ceil(
      Math.max(...F.fields.flatMap((k) => [within.fields[k].rmse, unseen.fields[k].rmse])),
    );
    const failures = F.fields.filter((k) => unseen.fields[k].r2 < 0);
    const table = [...F.fields, "Pooled"]
      .map((k) => {
        const a = k === "Pooled" ? within.overall : within.fields[k],
          b = k === "Pooled" ? unseen.overall : unseen.fields[k];
        const pair = (v, cls) =>
          `<div class="hbar ${cls}"><i style="width:${(v / max) * 100}%"></i><span>${number(v)}</span></div>`;
        return `<tr class="${k === "Pooled" ? "picked" : ""}"><td>${k}</td><td>${b.n} / ${b.points}</td>
       <td>${pair(a.rmse, "local")}${pair(b.rmse, "newsite")}</td><td>${signed(b.bias)}</td><td class="${b.r2 < 0 ? "negative" : ""}">${number(b.r2, 3)}</td></tr>`;
      })
      .join("");
    replace(
      rail("fields") +
        title(
          "03 &nbsp; / &nbsp; SOIL CARBON STUDY",
          "Does it travel?",
          "Six Swiss fields, 188 locations and 386 labeled soil measurements. The same regression faces two tests.",
          badge("Laboratory reflectance", "blue"),
        ) +
        `
    <div class="panel pad">
      <div class="row between wrap"><h2>Organic carbon prediction</h2>${choices(
        "Spectral range",
        "window",
        [
          ["visible", "420–780 nm"],
          ["full", "350–2500 nm"],
        ],
        fWindow,
      )}</div>
      <div class="trio inpanel">
       ${metric("Unseen locations", number(within.overall.rmse) + " g/kg", "Other locations on the field are known")}
       ${metric("Unseen fields", number(unseen.overall.rmse) + " g/kg", "All locations on one field withheld")}
       ${metric("Error increase", signed(delta, 1) + "%", "Compared with familiar fields")}
      </div>
      <div class="legend bars fieldlegend"><span class="solid">Held-out location</span><span class="yellow">Held-out field</span></div>
      <div class="scroll"><table class="fieldtable"><thead><tr><th>Field</th><th>Samples / locations</th><th>Prediction error · RMSE (g/kg)</th><th>New-field bias</th><th>New-field R²</th></tr></thead><tbody>${table}</tbody></table></div>
      <div class="outcome caution"><strong>Negative R² on ${failures.length} fields</strong><p>On ${failures.join(", ")}, predicting the field’s own mean would have lower squared error. This is a retrospective yardstick. An available baseline using the other fields’ mean scored ${number(baseline.overall.rmse)} g/kg overall.</p></div>
      <details open><summary>What changed between tests</summary>
        <p>Only spectra enter a ridge regression predicting soil organic carbon by mass. All depths and dates at one location stay together. The first split holds out locations within each field. The second holds out every sample from one field. Both tune the penalty inside the training data only.</p>
        <p>Bias is prediction minus reference in g/kg. Errors with opposite signs can cancel when fields are pooled. The target here is soil carbon by mass, distinct from dissolved carbon in water. These laboratory results cannot validate rover measurements.</p>
      </details>
    </div>
    ${assets.soilModels ? soilModels() : ""}
    ${citation(`New analysis of ${srcLink(F.source, "Oberholzer & Summerauer · Swiss fields")} · ${srcLink(F.license, "CC BY 4.0")} · ${srcLink("https://soil.copernicus.org/articles/10/231/2024/", "Original study")} · Independent split and model.`)}
   `,
    );
    bind("[data-soilband]", (b) => {
      soilBand = b.dataset.soilband;
      fields();
    });
    bind("[data-window]", (b) => {
      fWindow = b.dataset.window;
      fields();
    });
  }
  S.lab = (mode, id) => {
    if (mode === "water" && assets.water) S.water(rail("water"));
    else if (mode === "streams" && assets.streams) S.streams(rail("streams"));
    else if (mode === "coastal" && assets.streams?.coastal) S.coastal(rail("coastal"));
    else if (mode === "library" && assets.library) S.library(rail("library"), id);
    else if (mode === "minerals" && M) {
      const ex = M.cases.find((v) => v.id === id);
      if (ex)
        Object.assign(mState, {
          id,
          category: ex.category,
          filter: "all",
          reveal: true,
          match: "shape",
        });
      mineral();
    } else if (mode === "fields" && F) fields();
    else if (A) {
      if (A.full.cases.some((c) => c.id === id))
        Object.assign(aState, {
          id,
          window: "full",
          scenario: "observed",
          omit: -1,
          answer: true,
          method: "Single standards",
          cutoff: "0.05",
        });
      assay();
    } else if (M) mineral();
    else if (F) fields();
    else if (assets.water) S.water(rail("water"));
    else if (assets.streams) S.streams(rail("streams"));
    else if (assets.library) S.library(rail("library"), id);
    else
      replace(
        title(
          "REFERENCE LAB",
          "Optional research data",
          "Build the local review with one of the documented public datasets to explore the reference studies. The sample desk is available without them.",
        ) + '<a class="primary button" href="#desk">Open samples</a>',
      );
  };
})();

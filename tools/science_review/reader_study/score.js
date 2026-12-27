(function () {
  "use strict";
  const R = typeof module === "object" ? require("./core.js") : globalThis.Reader;
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  function error(rows, key) {
    if (!rows.length) return null;
    const values = rows.map((r) => r[key] - r.lab);
    return {
      rmse: Math.sqrt(mean(values.map((v) => v * v))),
      mae: mean(values.map(Math.abs)),
      bias: mean(values),
      worst: Math.max(...values.map(Math.abs)),
      negative: rows.filter((r) => r[key] < 0).length,
    };
  }
  function revision(rows) {
    const gain = rows.map((r) => Math.abs(r.value - r.lab) - Math.abs(r.final - r.lab));
    return {
      n: rows.length,
      improvement: mean(gain),
      better: gain.filter((v) => v > 1e-10).length,
      worse: gain.filter((v) => v < -1e-10).length,
      unchanged: gain.filter((v) => Math.abs(v) <= 1e-10).length,
      initial: error(rows, "value"),
      final: error(rows, "final"),
      holds: rows.filter((r) => r.finalHold).length,
    };
  }
  function score(form, packet) {
    R.validate(form, packet);
    R.check(
      packet.first.length === packet.order.length,
      "This copy is missing first readings. Finish the first pass before scoring.",
    );
    const complete = packet.second.length === packet.first.length;
    const rows = packet.first.map((r, i) => {
      const truth = form.cases[r.case],
        after = packet.second.find((a) => a.case === r.case);
      return {
        ...truth,
        index: i + 1,
        value: r.value,
        hold: r.hold,
        floor: Math.max(0, truth.pls),
        assisted: packet.advised.includes(r.case),
        final: complete ? after.value : null,
        finalHold: complete ? after.hold : null,
      };
    });
    const reported = rows.filter((r) => !r.hold);
    const all = {};
    for (const name of ["value", "pls", "floor", "uv"]) all[name] = error(rows, name);
    return {
      rows,
      all,
      reportOnly: {
        n: reported.length,
        reader: error(reported, "value"),
        pls: error(reported, "pls"),
      },
      assisted: complete ? revision(rows.filter((r) => r.assisted)) : null,
      control: complete ? revision(rows.filter((r) => !r.assisted)) : null,
    };
  }
  async function suggestions(form, packet) {
    R.validate(form, packet);
    R.check(
      packet.first.length === packet.order.length,
      "Finish the first pass before making suggestions.",
    );
    return JSON.stringify({
      study: packet.study,
      ticket: await R.ticket(packet),
      advice: Object.fromEntries(packet.advised.map((key) => [key, form.cases[key].pls])),
    });
  }
  if (typeof module === "object") {
    module.exports = { score, suggestions };
    return;
  }
  const { $, status, pick, config, unseal, file, check } = R;
  const page = $("#main");
  const number = (v) => (v == null ? "—" : v.toFixed(2));
  const signed = (v) => (v > 0 ? "+" : "") + number(v);
  const label = { al: "Lower Arthur", au: "Upper Arthur", nb: "Nelson" };
  function table(head, body) {
    return `<div class="wide"><table><thead><tr>${head.map((v) => "<th>" + v + "</th>").join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
  }
  function metrics(name, r) {
    return `<tr><th>${name}</th><td>${number(r.rmse)}</td><td>${number(r.mae)}</td><td>${signed(r.bias)}</td><td>${number(r.worst)}</td><td>${r.negative}</td></tr>`;
  }
  function review(s, packet) {
    if (!s.assisted)
      return `<p class="small">${packet.second.length > 0 ? "The second pass is incomplete. Only the first pass is scored." : "This file contains a first pass only."}</p>`;
    const diff = s.assisted.improvement - s.control.improvement;
    const row = (name, r) =>
      `<tr><th>${name}</th><td>${r.n}</td><td>${number(r.initial.mae)}</td><td>${number(r.final.mae)}</td><td>${signed(r.improvement)}</td><td>${r.better} / ${r.unchanged} / ${r.worse}</td><td>${r.holds}</td></tr>`;
    return `<section class="panel"><div class="row"><h2>Did seeing advice help?</h2><span class="pill">Second pass</span></div>
 <p>The change in mean absolute error favored <strong>${Math.abs(diff) < 0.005 ? "neither condition at this precision" : (diff > 0 ? "model advice" : "an unaided second look") + " by " + number(Math.abs(diff)) + " mg/L"}</strong>. Both groups include every assigned case.</p>
 ${table(["Condition", "Cases", "First MAE", "Final MAE", "Gain", "Better / Same / Worse", "Held"], row("With suggestion", s.assisted) + row("Second look only", s.control))}
 <p class="small">The groups use different cases within each station. A gain is the decrease in mean absolute error. A reader could learn from earlier suggestions. This small exercise cannot establish a general benefit.</p></section>`;
  }
  function display(packet) {
    const s = score(config.forms[packet.form], packet);
    const { rows, all, reportOnly } = s,
      total = rows.length;
    const max = Math.max(1e-9, all.value.rmse, all.pls.rmse, all.floor.rmse, all.uv.rmse);
    const bar = (name, M) =>
      `<div class="bar"><span>${name}</span><div><i style="width:${(100 * M.rmse) / max}%"></i></div><b>${number(M.rmse)}</b></div>`;
    const heads = ["Estimate", "RMSE", "MAE", "Bias", "Worst miss", "Negative"];
    const detail = rows
      .map(
        (r) =>
          `<tr><th>${r.index} · ${label[r.station]}</th><td>${r.date}</td><td>${number(r.lab)}</td><td>${number(r.value)}</td><td>${number(r.pls)}</td><td>${signed(r.value - r.lab)}</td><td>${signed(r.pls - r.lab)}</td><td>${r.hold ? "Hold" : "Report"}</td><td>${s.assisted ? (r.assisted ? "Shown" : "Hidden") : "—"}</td><td>${number(r.final)}</td><td>${r.finalHold == null ? "—" : r.finalHold ? "Hold" : "Report"}</td></tr>`,
      )
      .join("");
    const who =
      packet.profile === "new"
        ? "First exposure · Self-reported"
        : "Practice · Prior exposure possible";
    const retained = reportOnly.n
      ? `<p>Among the ${reportOnly.n} the reader would report, their RMSE was ${number(reportOnly.reader.rmse)} mg/L. PLS had ${number(reportOnly.pls.rmse)} mg/L RMSE on those same readings.</p>`
      : "<p>Every reading was held. There is no reported subset to compare.</p>";
    $("#results").innerHTML =
      `<div class="row meta"><span class="eyebrow">Set ${packet.form} · ${packet.id.slice(0, 8)}</span><span class="pill">${who}</span></div>
 <div class="cards overview"><article class="panel dark"><h2>First reading · RMSE</h2>
 <p>Lower is better · mg/L on all ${total} readings</p>
 ${bar("Reader", all.value)}${bar("Original PLS", all.pls)}${bar("PLS floored at 0", all.floor)}${bar("254 nm line", all.uv)}
 </article><article class="panel"><h2>Which readings would be used?</h2><p class="stat">${reportOnly.n} of ${total}</p><p>The reader held ${total - reportOnly.n} for review. Every estimate still counts in the first-pass comparison.</p>${retained}</article></div>
 <section class="panel"><h2>Compare the same cases</h2>
 ${table(heads, metrics("Reader", all.value) + metrics("Original PLS", all.pls) + metrics("PLS floored at 0", all.floor) + metrics("254 nm line", all.uv))}
 <p class="small">RMSE is root mean squared error. MAE is mean absolute error. Bias is estimate minus lab. All errors are in mg/L. The last column counts physically impossible estimates. Flooring a negative prediction at zero is an extra comparison only.</p>
 </section>
 ${review(s, packet)}
 <section class="panel"><h2>Readings in the first-pass order</h2>
 ${table(["Case", "Date", "Lab", "Reader", "PLS", "Reader Δ", "PLS Δ", "Initial call", "Advice", "Final", "Final call"], detail)}
 <p class="small">Lab values and estimates are dissolved organic carbon in mg/L. Δ is the estimate minus the lab result. Numbers are rounded for display. Each row is a station and date. One reader and one held-out brook cannot establish a general winner.</p>
 </section><button id="print">Print comparison</button>`;
    $("#print").onclick = () => window.print();
  }
  page.innerHTML = `<div class="eyebrow">Coordinator &nbsp; / &nbsp; Lab results included</div>
 <h1>Reader and model comparison</h1>
 <p class="lead">Open a complete first pass to issue suggestions, or a final file to compare outcomes. Keep this page with the coordinator.</p>
 <div class="panel row import"><label class="file">Open a response<input type="file" id="responses" accept=".json"></label>
 <span class="small">One anonymous session at a time. All scoring runs on this device.</span></div>
 <div id="results"><section class="panel"><h2>No responses loaded</h2><p>The lab key covers 24 station readings across two forms. Each result compares a reader against the original model on that reader’s exact cases.</p></section></div>`;
  pick("#responses", async ([item]) => {
    $("#results").replaceChildren();
    const p = await unseal(config.forms, await file(item));
    check(p.study === config.study, "Wrong study.");
    const form = config.forms[p.form];
    check(
      p.first.length === p.order.length,
      "A complete first pass is required. No lab results are shown.",
    );
    const id = p.id.slice(0, 8);
    const done = p.second.length === p.first.length;
    $("#results").innerHTML = `<section class="panel"><h2>Set ${p.form} · Session ${id}</h2>
 <p>${done ? "Both passes are complete." : "First pass complete. Give the reader their suggestions file to continue. Keep the scores hidden until all readings are finished."}</p>
 <div class="stack">${done ? "" : '<button class="primary" id="issue">Download this reader’s suggestions</button>'}
 <button id="reveal">Reveal lab scores${done ? "" : " for first pass only"}</button></div></section>`;
    if (!done)
      $("#issue").onclick = async (e) => {
        const target = e.currentTarget;
        try {
          const text = await suggestions(form, p);
          if (target === $("#issue")) R.save("suggestions-" + id + ".json", text);
        } catch (err) {
          status(err.message);
        }
      };
    $("#reveal").onclick = () => display(p);
  });
})();

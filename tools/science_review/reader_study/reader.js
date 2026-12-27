(function () {
  "use strict";
  const { $, config, start, file, pick, status, check, save, seal, unseal, hints } =
    globalThis.Reader;
  const form = Object.values(config.forms)[0],
    n = Object.keys(form.cases).length;
  const root = $("#main");
  let response,
    model,
    closePlot,
    pending = false,
    saved = false;
  const code = () => response.id.slice(0, 8);
  function show(html) {
    closePlot?.();
    closePlot = null;
    root.innerHTML = html;
    status("");
    window.scrollTo(0, 0);
  }
  function welcome() {
    show(`<div class="eyebrow">First reading &nbsp; / &nbsp; Set ${form.id}</div>
 <h1>What does the spectrum tell you?</h1>
 <p class="lead">Estimate dissolved organic carbon in stream water. Each reading has an independent laboratory result that stays hidden until scoring.</p>
 <div class="cards">
 <article class="panel"><h2>How it works</h2>
 <ol><li>Compare each of <b>${n} readings</b> with ${form.references.length} labeled examples. The examples come from a different brook and earlier years. Your estimate may be outside their range in either direction.</li>
 <li>Enter your best estimate in mg/L. Choose <b>Hold</b> when you would want a second opinion. Your estimate still counts.</li>
 <li>Save the first pass. A coordinator may offer an optional second pass with model advice on half the cases.</li></ol>
 <p>Use only this set and its examples. The main science app and brief contain answers.</p></article>
 <article class="panel"><h2>Start a session</h2>
 <p>If you have seen the results, cases, other set or demonstration before, use Practice.</p>
 <div class="stack"><button id="new" class="primary">I’m new to these readings</button>
 <button id="practice">Practice with this set</button>
 <label class="file">Resume from a saved file<input type="file" id="resume" accept=".json"></label></div>
 <p class="small">No names, accounts, network requests or automatic saves. You can download progress between readings.</p></article></div>`);
    for (const mode of ["practice", "new"]) {
      $("#" + mode).onclick = () => {
        response = start(form, mode);
        advance();
      };
    }
    pick("#resume", async ([f]) => {
      const loaded = await unseal(config.forms, await file(f));
      check(!response, "A session already started. Keep working in this window.");
      response = loaded;
      saved = true;
      advance();
    });
  }
  function progress() {
    return `<div class="row meta"><span class="eyebrow">Set ${form.id} &nbsp;/&nbsp; ${response.profile === "practice" ? "Practice" : "First exposure"} &nbsp;·&nbsp; ${code()}</span>
 <div class="row"><button id="export" class="smallbtn">Save ${response.second.length === n ? "results" : response.first.length === n && !response.second.length ? "first pass" : "progress"}</button></div></div>`;
  }
  function exportButton() {
    const button = $("#export");
    button.onclick = async () => {
      if (pending)
        return status("Record this estimate first. Downloads contain completed readings only.");
      button.disabled = true;
      try {
        const snapshot = JSON.stringify(response);
        const data = await seal(form, response);
        if (button !== $("#export") || pending || JSON.stringify(response) !== snapshot) return;
        save(
          "reader-" +
            form.id +
            "-" +
            code() +
            "-" +
            response.first.length +
            "-" +
            response.second.length +
            ".json",
          data,
        );
        status("Download requested. Check that your copy is saved before closing.");
        if ($("#confirmed")) $("#confirmed").hidden = false;
      } catch (e) {
        status(e.message);
      } finally {
        button.disabled = false;
      }
    };
  }
  function checkpoint() {
    const complete = response.second.length === n,
      mid = response.second.length > 0;
    show(
      progress() +
        `<h1>${complete ? "Both passes complete" : mid ? "Continue the second pass" : "First pass complete"}</h1>
 <p class="lead">${n} first readings locked. ${complete ? "The coordinator can now compare them with the second pass and the independent lab results." : mid ? "Reopen the suggestions file to resume your review." : "Your first readings can be scored independently. They can no longer change in this session."}</p>
 <div class="cards"><article class="panel">
 <h2>${saved ? "Progress loaded" : "Keep your responses"}</h2>
 <p>${saved ? "This copy matches the saved session." : "Use the save button above. Check your Downloads folder. This page keeps nothing after it closes."}</p>
 <p>Give the final response file to the study coordinator. Your session code is <b>${code()}</b>.</p>
 <label class="check" hidden id="confirmed"><input type="checkbox" id="confirm"> I have saved my copy</label></article>
 <article class="panel">${
   complete
     ? `<h2>Ready for scoring</h2><p>Finish all readings before viewing scores. Avoid opening another set if you plan to take part in the study.</p>`
     : `<h2>Optional second pass</h2><p>Give your saved first-pass file to the coordinator to get <b>suggestions-${code()}.json</b>. You will see your own previous estimate each time. Only half will include model advice.</p><label class="file">Open suggestions file<input id="advice" type="file" accept=".json" ${saved ? "" : "disabled"}></label>`
 }
 </article></div>`,
    );
    exportButton();
    $("#confirm").onchange = (e) => {
      saved = e.target.checked;
      status("");
      if ($("#advice")) $("#advice").disabled = !saved;
    };
    if (!complete)
      pick("#advice", async ([f]) => {
        const possible = await hints(config, response, await file(f));
        check(saved, "Save the first pass before you continue.");
        model = possible;
        advance();
      });
  }
  function points(values) {
    return values.map((v, i) => [250 + i, v]);
  }
  function advance() {
    const reviewing = response.first.length === n;
    if (reviewing && (!model || response.second.length === n)) {
      checkpoint();
      return;
    }
    const answers = reviewing ? response.second : response.first;
    const id = (reviewing ? response.again : response.order)[answers.length];
    const curve = form.cases[id].values;
    const before = response.first.find((r) => r.case === id);
    const suggestion = reviewing && response.advised.includes(id);
    const prior = reviewing
      ? `<div class="advice"><span>First reading</span> <strong>${before.value} mg/L · ${before.hold ? "Hold" : "Report"}</strong>
 <p>${suggestion ? (model[id] < 0 ? "Model estimate " + model[id].toFixed(2) + " mg/L. A negative concentration is invalid." : "Model estimate " + model[id].toFixed(2) + " mg/L. Check it against the spectrum.") : "Second look without a model estimate."}</p></div>`
      : "";
    show(
      progress() +
        `<div class="row title"><h1>${reviewing ? "Second look" : "Blind reading"}</h1>
 <div class="counter">${answers.length + 1} of ${n}</div></div>
 <div class="meter"><div style="width:${(100 * answers.length) / n}%"></div></div>
 <section class="cards reading">
 <article class="panel dark"><div class="row"><h2>Absorption spectrum</h2><span class="tag">250–700 nm</span></div>
 <div id="curve"></div>
 <div class="ref"><label for="example">Overlay a labeled example</label><select id="example"><option value="">Show reading alone</option>${form.references.map((r, i) => `<option value="${i}">Example ${i + 1} · ${r.lab.toFixed(3)} mg/L</option>`).join("")}</select></div>
 <small>${form.references.length} earlier reference curves, ordered by lab value. The axes rescale when you add an example.</small></article>
 <article class="panel answer">
 <h2>Dissolved organic carbon</h2>${prior}
 <form id="record" autocomplete="off">
 <label for="estimate">Your estimate in mg/L</label>
 <input id="estimate" type="text" inputmode="decimal" required placeholder="0.00" aria-describedby="help">
 <p class="small" id="help">Use a decimal point with no thousands separators. A hold keeps the reading out of your proposed report.</p>
 <fieldset><legend>Would you report it?</legend><div class="decide"><label><input type="radio" name="decision" required value="report">Report</label><label><input type="radio" name="decision" required value="hold">Hold</label></div></fieldset>
 <button type="submit" class="primary" id="commit">Lock reading ${answers.length + 1} ${answers.length + 1 === n ? "&amp; finish" : "&amp; continue"} →</button>
 </form>
 <p class="small">Locked answers can’t be edited. Save between readings to keep your place.</p>
 </article></section>
 <label class="check" hidden id="confirmed"><input type="checkbox" id="confirm"> I saved the completed readings</label><details class="panel"><summary>See the numerical measurements</summary><div id="values" class="scroll"></div></details>`,
    );
    function draw() {
      const i = $("#example").value;
      const selected = i === "" ? null : form.references[Number(i)];
      const lines = [{ name: "Test reading", points: points(curve) }];
      if (selected)
        lines.push({ name: selected.lab.toFixed(3) + " mg/L", points: points(selected.values) });
      closePlot?.();
      closePlot = RoverCharts.plot($("#curve"), lines, "m⁻¹", {
        axis: "Absorption (m⁻¹)",
        label: "Absorption coefficients by wavelength",
      });
      const details = $("details");
      function table() {
        if (!details.open) return;
        $("#values").innerHTML =
          `<table><thead><tr><th>nm</th><th>Reading (m⁻¹)</th>${selected ? "<th>Example (m⁻¹)</th>" : ""}</tr></thead><tbody>${curve.map((v, j) => `<tr><td>${250 + j}</td><td>${v}</td>${selected ? "<td>" + selected.values[j] + "</td>" : ""}</tr>`).join("")}</tbody></table>`;
      }
      details.ontoggle = table;
      table();
    }
    $("#example").onchange = draw;
    draw();
    exportButton();
    const editor = $("#record");
    $("#confirm").onchange = (e) => {
      saved = e.target.checked;
      status("");
    };
    editor.oninput = () => {
      pending = true;
      $("#confirmed").hidden = true;
      status("");
    };
    editor.onsubmit = (e) => {
      e.preventDefault();
      if (editor !== $("#record")) return;
      const data = $("#estimate").value.trim();
      if (data.length > 16) return status("Use up to 16 characters. No estimate was recorded.");
      const decision = new FormData(editor).get("decision");
      if (!/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(data) || !Reader.validEstimate(Number(data)))
        return status(
          "Enter a nonnegative number up to 1,000,000 mg/L with a decimal point and no commas.",
        );
      if (!["report", "hold"].includes(decision)) return status("Choose Report or Hold.");
      answers.push({ case: id, value: Number(data), hold: decision === "hold" });
      pending = false;
      saved = false;
      advance();
    };
  }
  window.addEventListener("beforeunload", (e) => {
    if (pending || (!saved && response?.first.length)) {
      e.preventDefault();
      e.returnValue = "";
    }
  });
  welcome();
})();

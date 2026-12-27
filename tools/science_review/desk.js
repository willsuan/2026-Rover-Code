(function () {
  "use strict";
  const S = globalThis.Science,
    P = globalThis.RoverProject;
  const {
    $,
    esc,
    icons,
    btn,
    choices,
    options,
    select,
    info,
    badge,
    title,
    modal,
    bind,
    replace,
    plot,
    download,
    toast,
  } = S;
  const click = (selector, fn) => {
    const el = $(selector);
    if (el) el.onclick = fn;
  };
  const sim = () => S.project.origin === "simulation";
  const kinds = ["absorbance", "intensity"];
  const names = { absorbance: "Absorbance", intensity: "Intensity" };
  const units = { absorbance: "OD", intensity: "counts" };
  let index = 0,
    summary = false,
    selected = {};
  const limit = (v, max) => {
    if (v.size > max || !v.size) throw Error("File is empty or exceeds the size limit.");
  };
  const input = (k, name, value = "", p = "", extra = "") =>
    `<label class="control">${esc(name)}<input name="${k}" type="text" maxlength="160" value="${esc(value)}" placeholder="${esc(p)}" ${extra}></label>`;
  const decimal = (n, name, value, min = "") =>
    `<label class="control">${esc(name)}<input type="number" step="any" name="${n}" value="${esc(value)}" placeholder="Unknown" ${min}></label>`;
  const area = (k, name, value = "", max = 600) =>
    `<label class="control">${esc(name)}<textarea name="${k}" rows="3" maxlength="${max}">${esc(value)}</textarea></label>`;
  const num = (v) => (v === "" ? null : Number(v));
  const position = (t) =>
    t.info.positionMm === null
      ? "Unknown position"
      : t.info.positionMm + " mm · " + t.info.positionSource;
  const scanText = (t) => t.info.id + " · " + position(t);
  const btns = () => `<div class="row wrap options">
   ${btn("New run", "ghost small", 'id="fresh"')}
   ${btn("Open review", "ghost small", 'id="open"')}
   ${btn(icons.save + "Save review", "primary small", 'id="save"')}
   ${summary ? btn("Print", "ghost small", 'id="print"') : btn("Example", "ghost small", 'id="example"')}
 </div>`;
  const chip = (t) => `<span class="tag">${esc(t)}</span>`;
  function active() {
    return S.project.samples[index];
  }
  function context() {
    return `<div class="strip runbar"><div class="row wrap"><strong>${esc(S.project.run)}</strong>
     ${badge(sim() ? "Simulation" : "User files", sim() ? "amber" : "blue")}
     ${S.dirty ? badge("Changes in memory") : ""}</div>${btns()}</div>`;
  }
  function reset(p) {
    S.project = p;
    index = 0;
    selected = {};
    S.dirty = false;
    S.desk(summary);
  }
  function checkReplace(fn) {
    if (!S.dirty) return fn();
    modal(
      "Replace the current review?",
      "<p>Unsaved entries in memory will be lost. You can cancel to save a copy first.</p>",
      fn,
      "Replace review",
    );
  }
  async function commit(p) {
    await P.serialize(p);
    S.project = p;
    S.dirty = true;
    S.desk(summary);
  }
  function controls() {
    click("#fresh", () =>
      modal(
        "New sample run",
        `<p>Use the same run and site IDs as a visit receipt if you plan to link it. All work stays in memory until you save.</p>
     ${S.dirty ? '<p class="warn">This will replace your unsaved review. Cancel to save a copy first.</p>' : ""}
     ${input("run", "Run ID", "", "field-01", "required")}`,
        (fd) => {
          reset(P.newProject(fd.get("run").trim()));
        },
        "Start run",
      ),
    );
    click("#save", async () => {
      try {
        const p = S.project;
        download((sim() ? "simulation-" : "") + p.run + ".science.json", await P.serialize(p));
        S.dirty = false;
        S.desk(summary);
        toast("Review download requested. Keep the original instrument files too.");
      } catch (e) {
        toast(e.message, true);
      }
    });
    click("#open", () => {
      $("#projectFile").value = "";
      $("#projectFile").click();
    });
    $("#projectFile").onchange = async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      try {
        limit(f, P.maxBytes);
        const p = await P.deserialize(P.decode(await f.arrayBuffer()));
        checkReplace(() => {
          reset(p);
          toast("Review bytes match the saved checksums. The source is operator-supplied.");
        });
      } catch (ex) {
        toast("Review not opened. " + ex.message, true);
      }
    };
    click("#example", () => checkReplace(async () => reset(await RoverDemo())));
    click("#print", () => window.print());
    click("#cache", editCache);
    click("#addSample", () => (sim() ? $("#fresh").click() : editSample(null)));
    click("#editSample", () => editSample(active()));
    click("#visit", () =>
      sim()
        ? modal(
            "Use a new run for visit receipts",
            "<p>Choose New run to link your archived visit. The example uses simulated data only.</p>",
          )
        : linkVisit(),
    );
    click("#import", newScan);
    click("#details", showFiles);
    bind("[data-sample]", (el) => {
      index = Number(el.dataset.sample);
      selected = {};
      if (summary) location.hash = "#desk";
      else S.desk(false);
    });
  }
  function editSample(prev) {
    const s = prev || P.sample();
    const key = prev ? "readonly" : "required";
    const form = `<p>Sample IDs stay fixed. Record unknown facts by leaving optional fields blank.</p><div class="formgrid">
     ${input("id", "Sample ID", s.id, "S-01", key)}
     ${input("site", "Site ID", s.site, "ridge", s.receipt ? "readonly" : "required")}
     ${input("container", "Cuvette ID", s.container, "C-14")}
     ${input("slot", "Slot at handoff", s.slot, "03")}
     ${input("handoff", "Arm handoff record", s.handoff, "Record or event ID")}
     ${decimal("depthCm", "Reported depth (cm)", s.depthCm, 'min="0"')}
    </div>
    ${input("depthEvidence", "Depth evidence", s.depthEvidence, "File or log reference")}
    ${area("reason", "Why this site?", s.reason)}
    ${area("notes", "Science notes and uncertainty", s.notes, 3000)}`;
    modal(
      prev ? "Review sample details" : "Add sample",
      form,
      async (fd) => {
        const p = structuredClone(S.project);
        const j = prev ? index : p.samples.length;
        const x = P.sample(prev ? { ...p.samples[j] } : {});
        for (const k of [
          "id",
          "site",
          "container",
          "slot",
          "handoff",
          "depthEvidence",
          "reason",
          "notes",
        ])
          x[k] = fd.get(k).trim();
        x.depthCm = num(fd.get("depthCm"));
        p.samples[j] = x;
        await P.validateProject(p);
        const old = index;
        try {
          index = j;
          selected = {};
          await commit(p);
        } catch (e) {
          index = old;
          throw e;
        }
      },
      prev ? "Save details" : "Add sample",
    );
  }
  function linkVisit() {
    const s = active(),
      r = s.receipt;
    const content = `<p>Run <b>${esc(S.project.run)}</b> · site <b>${esc(s.site)}</b>. Choose a receipt created from one specific revision of the landscape archive.</p>
     ${
       r
         ? `<div class="box long">Revision ${r.revision} · epoch ${r.epoch} · subject ${esc(r.subject)}
         <p>${esc(r.fingerprint)}</p>${r.flags.map(chip).join("")}</div>`
         : ""
     }
     <label class="control">Site receipt (.json)<input type="file" name="receipt" accept=".json" ${r ? "" : "required"}></label>
     ${r ? '<label class="row"><input type="checkbox" name="remove"> Unlink existing receipt</label>' : ""}
     <p>Receipt files are editable references. Check them against the original archive separately. They do not establish physical sample identity.</p>`;
    modal(
      "Link a visit",
      content,
      async (fd) => {
        const p = structuredClone(S.project),
          f = fd.get("receipt");
        if (fd.get("remove")) {
          if (f.size) throw Error("Choose a new receipt or unlink the existing one.");
          p.samples[index].receipt = null;
        } else {
          limit(f, 65536);
          const next = P.validateReceipt(JSON.parse(P.decode(await f.arrayBuffer())));
          p.samples[index].receipt = next;
        }
        await commit(p);
      },
      "Update link",
    );
  }
  function editCache() {
    const p = S.project,
      c = p.cache || { id: "", sampleId: "", massG: null, state: "unknown", note: "" };
    const carried = [
      ["", "No recorded link"],
      ...p.samples.map((s) => [s.id, s.id + " · " + s.site]),
    ];
    const states = ["unknown", "recorded", "sealed", "returned", "handed over"];
    const form = `<p>Record the returned container separately. It can refer to a sample that also has observations. The link alone cannot verify the contents.</p>
      <div class="formgrid">
        ${input("id", "Return ID", c.id, "RET-01", "required")}
        <label class="control">Linked sample<select name="sampleId">${options(carried, c.sampleId)}</select></label>
        ${decimal("massG", "Reported mass (g)", c.massG, 'min="0"')}
        <label class="control">Recorded state<select name="state">${options(states, c.state)}</select></label>
      </div>
      ${area("note", "Mass, depth, seal and handoff evidence", c.note, 900)}`;
    modal("Return record", form, async (fd) => {
      const next = structuredClone(p);
      next.cache = {
        id: fd.get("id").trim(),
        sampleId: fd.get("sampleId"),
        massG: num(fd.get("massG")),
        state: fd.get("state"),
        note: fd.get("note").trim(),
      };
      await commit(next);
    });
  }
  function metadataForm(meta, fixed) {
    return `<div class="formgrid">
       ${input("id", "Reading ID", meta.id, "R-01", fixed ? "readonly" : "required")}
       ${input("instrument", "Instrument ID", meta.instrument, "Local alias")}
       <label class="control">Position source<select name="positionSource">${options(["unknown", "measured", "commanded"], meta.positionSource)}</select></label>
       ${decimal("positionMm", "Optical position (mm)", meta.positionMm)}
       ${input("dark", "Dark record ID", meta.dark)}
       ${input("reference", "Reference record ID", meta.reference)}
     </div>
     ${input("capturedAt", "Original capture time (UTC)", meta.capturedAt, "2026-01-01T12:00:00Z")}
     ${area("settings", "Source, settings and file origin", meta.settings)}`;
  }
  function metadataFrom(fd) {
    const meta = P.metadata();
    for (const k of Object.keys(meta))
      meta[k] = k === "positionMm" ? num(fd.get(k)) : fd.get(k).trim();
    return meta;
  }
  function correctScan(i) {
    const old = active().scans[i];
    modal(
      "Correct observation details",
      `<p>${esc(old.info.id)} · ${esc(old.name)}. The reading ID and original trace stay fixed. Save a separate review to preserve earlier notes.</p>${metadataForm(old.info, true)}`,
      async (fd) => {
        const p = structuredClone(S.project);
        p.samples[index].scans[i].info = { ...metadataFrom(fd), id: old.info.id };
        await commit(p);
        toast("Details updated. The source file is unchanged.");
      },
      "Save details",
    );
  }
  function unlinkScan(i) {
    const old = active().scans[i];
    modal(
      "Unlink this observation?",
      `<p>Remove ${esc(old.info.id)} · ${esc(old.name)} from ${esc(active().id)} in this review. The source file and previous downloads remain on disk. Keep a copy of the reading before unlinking.</p>`,
      async () => {
        const p = structuredClone(S.project);
        p.samples[index].scans.splice(i, 1);
        selected = {};
        await commit(p);
        toast("Observation unlinked from this review.");
      },
      "Unlink reading",
    );
  }
  function newScan() {
    const s = active();
    if (sim()) {
      modal(
        "Use a new run for your files",
        "<p>The rehearsal keeps simulated readings separate. Start a run, add a sample, then import one file for each position and quantity.</p>",
      );
      return;
    }
    modal(
      "Add an observation",
      `
     <p>Link one normalized UTF-8 file to <b>${esc(s.id)}</b> at <b>${esc(s.site)}</b>. Keep the unmodified instrument export separately.</p>
     <div class="box"><div>Supported two-column headers</div>
       <code>wavelength_nm,absorbance_od</code><br><code>wavelength_nm,intensity_counts</code>
       <div class="fine">Increasing wavelengths · finite signed values · 50,000 rows or 4 MiB maximum. No native instrument files.</div>
     </div>
     <label class="control">Trace file<input type="file" accept=".txt,.csv,.tsv" name="trace" required></label>
     ${metadataForm(P.metadata({ id: "R-" + String(s.scans.length + 1).padStart(2, "0") }), false)}
     <p>No time, height, sample identity or measurement type is inferred from a filename.</p>`,
      async (fd) => {
        const f = fd.get("trace");
        limit(f, 4 * 1024 * 1024);
        const meta = metadataFrom(fd);
        const scan = await P.reading(f.name, P.decode(await f.arrayBuffer()), meta);
        const p = structuredClone(S.project);
        p.samples[index].scans.push(scan);
        await P.validateProject(p);
        selected[scan.kind] = meta.id;
        await commit(p);
        toast("Reading added. Save the review to keep it.");
      },
      "Add observation",
    );
  }
  function showFiles() {
    const s = active();
    let list = s.scans
      .map(
        (t, i) => `<article class="box long">
       <h3>${esc(t.info.id)} · ${names[t.kind]}</h3>
       <p>${esc(t.name)} · ${t.rows.toLocaleString()} points · ${t.bytes.toLocaleString()} bytes</p>
       <dl class="facts">${info("Position", position(t))}${info("Time", t.info.capturedAt)}${info("Instrument", t.info.instrument)}
         ${info("Dark", t.info.dark)}${info("Reference", t.info.reference)}${info("Settings", t.info.settings)}</dl>
       <div class="mono tiny">SHA-256 · ${esc(t.sha256)}</div>
       <div class="row wrap">${btn(icons.save + "Export source bytes", "subtle small", 'data-export="' + i + '"')}
       ${sim() ? "" : btn("Correct details", "ghost small", 'data-correct="' + i + '"') + btn("Unlink", "ghost small", 'data-unlink="' + i + '"')}</div>
     </article>`,
      )
      .join("");
    modal("Observation files", list || "<p>No files recorded.</p>");
    bind("[data-correct]", (b) => correctScan(Number(b.dataset.correct)));
    bind("[data-unlink]", (b) => unlinkScan(Number(b.dataset.unlink)));
    bind("[data-export]", (b) => {
      const item = s.scans[Number(b.dataset.export)];
      download(
        (sim() ? "sim-" : "") + s.id + "-" + item.info.id + "-" + item.kind + ".txt",
        item.text,
        "text/plain;charset=utf-8",
      );
    });
  }

  function panel(s, k) {
    const items = s.scans.filter((t) => t.kind === k);
    if (!items.length)
      return `<article class="panel dark empty"><h2>${names[k]} · ${units[k]}</h2>
      <div><strong>No ${k} file</strong><p>Missing data stays visible. No replacement curve has been generated.</p></div></article>`;
    if (!items.some((t) => t.info.id === selected[k])) selected[k] = items[0].info.id;
    const values = items.map((t) => [t.info.id, scanText(t)]);
    return `<article class="panel dark"><div class="row between wrap"><h2>${names[k]}</h2>${badge(items.length + " file" + (items.length === 1 ? "" : "s"))}</div>
      <div class="formgrid positions">
       ${select("trace" + k, "Primary", values, selected[k])}
       ${select("compare" + k, "Overlay", [["", "None"], ...values.filter(([id]) => id !== selected[k])], selected[k + "2"] || "")}
      </div>
      <div id="plot${k}"></div></article>`;
  }
  function drawScans(s) {
    for (const k of kinds) {
      const files = s.scans.filter((t) => t.kind === k);
      if (!files.length) continue;
      const primary = files.find((t) => t.info.id === selected[k]);
      const overlay = files.find((t) => t.info.id === selected[k + "2"] && t !== primary);
      const traces = [primary, overlay]
        .filter(Boolean)
        .map((t) => ({ name: t.info.id, points: RoverTraces.parse(t.text).points }));
      plot("#plot" + k, traces, units[k], {
        label: s.id + " " + k,
        axis: names[k] + " (" + units[k] + ")",
      });
      $("#trace" + k).onchange = (e) => {
        selected[k] = e.target.value;
        if (selected[k + "2"] === selected[k]) selected[k + "2"] = "";
        S.desk(false);
      };
      $("#compare" + k).onchange = (e) => {
        selected[k + "2"] = e.target.value;
        S.desk(false);
      };
    }
  }
  function preview(s, i) {
    if (!s.scans.length) return "";
    return `<div class="previews">${kinds
      .map((k) => {
        const files = s.scans.filter((t) => t.kind === k);
        if (!files.length)
          return `<div class="missing"><strong>No ${k} file</strong><p>This observation is missing.</p></div>`;
        const t = files[0];
        return `<div class="panel dark">
       <div class="row between wrap"><h3>${names[k]} <span class="micro">/ ${esc(t.info.id)}</span></h3>
          <span class="micro">${files.length === 1 ? "One file" : "First of " + files.length + " linked files"}</span></div>
       <div id="preview-${i}-${k}"></div>
     </div>`;
      })
      .join("")}</div>`;
  }
  function debriefRow(s, i) {
    const r = s.receipt;
    const issues = P.issues(s);
    return `<article class="panel pad debriefitem">
     <div class="print-context">${esc(S.project.run)} &nbsp; / &nbsp; ${sim() ? "Simulation" : "User files"} &nbsp; / &nbsp; Sample ${i + 1} of ${S.project.samples.length}</div>
     <div class="row between wrap"><h2>${esc(s.site)} <span class="quiet">/</span> ${esc(s.id)}</h2>${btn("Inspect " + icons.arrow, "link", 'data-sample="' + i + '"')}</div>
     <p class="pre">${esc(s.reason) || "No site rationale recorded."}</p>
     <dl class="facts wide">
       ${info("Cuvette", s.container)}${info("Handoff slot", s.slot)}
       ${info("Depth", s.depthCm === null ? "" : s.depthCm + " cm")}${info("Depth source", s.depthEvidence)}
       ${info("Arm record", s.handoff)}
       ${info("Visit", r ? `${r.run} / ${r.site} · r${r.revision} · epoch ${r.epoch}` : "No receipt")}
     </dl>
     ${r ? `<p class="mono tiny long">${esc(r.fingerprint)} · operator reference</p>` : ""}
     ${preview(s, i)}
     ${
       s.scans.length
         ? `<div class="scroll"><table class="scanlist">
       <thead><tr><th>Reading</th><th>Quantity</th><th>Position</th><th>Captured</th><th>File SHA-256</th></tr></thead>
       <tbody>${s.scans
         .map(
           (
             t,
           ) => `<tr><td>${esc(t.info.id)}</td><td>${names[t.kind]} · ${t.unit}</td><td>${esc(position(t))}</td><td>${esc(t.info.capturedAt) || "Unknown"}</td>
       <td class="mono" title="${t.sha256}">${t.sha256.slice(0, 12)}…</td></tr>`,
         )
         .join("")}</tbody></table></div>`
         : "<p>No observations recorded.</p>"
     }
     <div class="row wrap tags">${issues.map(chip).join("") || badge("No missing fields detected")}</div>
     <h3>Science interpretation</h3><p class="pre">${esc(s.notes) || "No interpretation recorded."}</p>
   </article>`;
  }
  function debrief() {
    const p = S.project,
      c = p.cache;
    const nb = new Set(p.samples.map((s) => s.site)).size;
    const all = p.samples.reduce((n, s) => n + s.scans.length, 0);
    const lacking = p.samples.filter((s) =>
      kinds.some((k) => !s.scans.some((t) => t.kind === k)),
    ).length;
    replace(
      context() +
        title(
          "EVIDENCE REVIEW",
          "Debrief",
          "Check observations, missing evidence and the independent return record. Scientific interpretation stays with the team.",
        ) +
        `
     <div class="trio">
       <div class="metric"><span>Sites</span><strong>${nb}</strong><small>${p.samples.length} sample${p.samples.length === 1 ? "" : "s"} recorded</small></div>
       <div class="metric"><span>Observations</span><strong>${all}</strong><small>${lacking} sample${lacking === 1 ? "" : "s"} missing one or both quantities</small></div>
       <div class="metric"><span>Return record</span><strong>${esc(c?.state ?? "Unknown")}</strong><small>${esc(c?.id ?? "No linked return")}</small></div>
     </div>
     ${p.samples.map(debriefRow).join("") || '<article class="panel pad"><a href="#desk">Add a sample to begin</a></article>'}
     <article class="panel pad">
       <div class="row between wrap"><h2>Return record</h2>${btn(c ? "Edit record" : "Record a return", "ghost small", 'id="cache"')}</div>
       ${
         c
           ? `<dl class="facts wide">${info("Container ID", c.id)}${info("Linked sample", c.sampleId)}
         ${info("Mass", c.massG === null ? "" : c.massG + " g")}${info("State", c.state)}</dl><p class="pre">${esc(c.note) || "No supporting evidence recorded."}</p>`
           : "<p>No return recorded. Scans alone cannot establish what was returned.</p>"
       }
     </article><p class="credit">This review records what the operator supplied. It cannot verify the science, contents, physical handoff or competition compliance.</p>`,
    );
    p.samples.forEach((s, i) => {
      for (const k of kinds) {
        const t = s.scans.find((t) => t.kind === k);
        if (!t) continue;
        plot(
          "#preview-" + i + "-" + k,
          [{ name: position(t), points: RoverTraces.parse(t.text).points }],
          t.unit,
          { label: s.id + " " + k + " " + t.info.id, axis: names[k] + " (" + t.unit + ")" },
        );
      }
    });
    controls();
  }
  S.desk = (showDebrief) => {
    summary = showDebrief;
    if (summary) return debrief();
    const p = S.project,
      s = active();
    const head =
      context() +
      title(
        "SAMPLE WORKSPACE",
        "Observations",
        sim()
          ? "Simulated rehearsal. Start a new run to load your files."
          : "In memory on this device. Save a review before closing this page.",
        btn(icons.plus + (sim() ? "Start your run" : "Add sample"), "ghost", 'id="addSample"'),
      );
    if (!s) {
      replace(
        head +
          '<article class="panel pad blank"><h2>No samples yet</h2><p>Add a sample and record the site ID. Then attach one absorbance or intensity file for each observation.</p><button class="primary" id="first">Add first sample</button></article>',
      );
      controls();
      click("#first", () => editSample(null));
      return;
    }
    const chips = P.issues(s);
    const cards = p.samples
      .map((a, i) =>
        btn(
          esc(a.id) + " · " + esc(a.site),
          "sample",
          'data-sample="' + i + '" aria-pressed="' + (i === index) + '"',
        ),
      )
      .join("");
    replace(
      head +
        `
      <div class="row wrap samplebar">${cards}</div>
      <article class="panel pad samplehead">
        <div class="row between wrap">
          <h2>${esc(s.id)} <span class="quiet">/</span> ${esc(s.site)}</h2>
          <div class="row wrap">
            ${btn("Edit details", "ghost small", 'id="editSample"')}
            ${btn(s.receipt ? "Visit r" + s.receipt.revision : "Link visit", "ghost small", 'id="visit"')}
            ${btn("Files (" + s.scans.length + ")", "ghost small", 'id="details"')}
            ${btn(icons.plus + "Add reading", "primary small", 'id="import"')}
          </div>
        </div>
        <dl class="inlinefacts">${info("Cuvette", s.container)}${info("Slot", s.slot)}${info("Arm handoff", s.handoff)}${info("Depth", s.depthCm === null ? "" : s.depthCm + " cm")}</dl>
        ${chips.length ? `<div class="row wrap tags">${chips.map(chip).join("")}</div>` : ""}
      </article>
      <div class="twocol">${panel(s, "absorbance")}${panel(s, "intensity")}</div>
      <div class="under">Each trace retains its own wavelength coordinates. Cursor values come from the nearest recorded row. Position labels distinguish commands from reported measurements.</div>
      <div class="panel pad">
         <div class="row between wrap"><h2>Science notes</h2><a href="#debrief">View debrief →</a></div>
         <p class="pre">${esc(s.notes) || "No notes recorded. Use Edit details to add an interpretation or describe uncertainty."}</p>
         <details><summary>What can I import?</summary>
            <p>Start a new run, then add a sample and one normalized CSV or TSV per reading. Supply <code>wavelength_nm,absorbance_od</code> or <code>wavelength_nm,intensity_counts</code>. Positive wavelengths must increase. Negative readings are allowed. Each file may contain up to 50,000 rows and 4 MiB.</p>
            <p>Save review creates one JSON file with the source text and checksums. It holds up to 48 samples, 100 readings per sample and 500,000 total rows or 16 MiB of trace data. Open review checks saved data before replacing the current run. Keep original exports separately.</p>
            <p>The viewer keeps imported traces separate from the reference experiments. It never labels them using models trained on an unrelated library.</p>
         </details>
      </div>`,
    );
    controls();
    drawScans(s);
  };
})();

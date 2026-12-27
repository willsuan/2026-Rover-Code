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
    recorded,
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
  // The project validator reports length errors. HTML maxlength would
  // silently truncate pasted text before the operator could review it.
  const input = (k, name, value = "", p = "", extra = "") =>
    `<label class="control">${esc(name)}<input name="${k}" type="text" value="${esc(value)}" placeholder="${esc(p)}" ${extra}></label>`;
  const decimal = (n, name, value, min = "") =>
    `<label class="control">${esc(name)}<input type="number" step="any" name="${n}" value="${esc(value)}" placeholder="Unknown" ${min}></label>`;
  const area = (k, name, value = "") =>
    `<label class="control">${esc(name)}<textarea name="${k}" rows="3">
${esc(value)}</textarea></label>`;
  // Browsers normalize newlines in form controls. Changing an unrelated field
  // must leave the original notes, settings and identifiers intact.
  function editedText(fd, key, previous = "") {
    const value = fd.get(key);
    const multiline = ["notes", "reason", "settings", "note"].includes(key);
    const shown = multiline ? previous.replace(/\r\n?/g, "\n") : previous.replace(/[\r\n]/g, "");
    if (value === shown) return previous;
    return multiline && value.trim() ? value : value.trim();
  }
  function num(v) {
    if (v === "") return null;
    const value = Number(v);
    if (value === 0 && /[1-9]/.test(v.split(/[eE]/, 1)[0]))
      throw Error("A nonzero measurement is too small to represent. Check the value and unit.");
    return value;
  }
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
  // Saved reviews are immutable snapshots. Only an edit, a successful open
  // or an explicit confirmation can change which snapshot needs protection.
  let requested = null,
    writing = null,
    openVersion = 0;
  function context() {
    return `<div class="strip runbar"><div class="row wrap"><strong>${esc(S.project.run)}</strong>
     ${badge(sim() ? "Simulation" : "User files", sim() ? "amber" : "blue")}
     <span id="saveState" role="status"></span></div>${btns()}</div>
     <div class="savecheck" id="saveCheck" hidden>
     <p>Check that the file is in Downloads. Use Open review to verify the exact copy, or confirm you have saved it.</p>
     ${btn("I saved a copy", "ghost small", 'id="confirmSave"')}</div>`;
  }
  function saveStatus() {
    if (!$("#saveState")) return;
    const pending = requested === S.project;
    const busy = writing === S.project;
    $("#saveState").innerHTML = busy
      ? badge("Preparing file")
      : pending
        ? badge("Download requested", "amber")
        : S.dirty
          ? badge("Changes in memory")
          : "";
    $("#saveCheck").hidden = !pending;
    $("#save").disabled = busy;
  }
  function reset(p) {
    S.project = p;
    index = 0;
    selected = {};
    S.dirty = false;
    requested = null;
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
  // Create a replacement for just the edited path. Unchanged scan objects
  // retain the verified source bytes used by checkSave.
  function withSample(sample, at = index) {
    const samples = S.project.samples.slice();
    samples[at] = sample;
    return { ...S.project, samples };
  }
  async function commit(p, nextIndex = index, nextSelection = selected) {
    await P.checkSave(p);
    S.project = p;
    index = nextIndex;
    selected = nextSelection;
    S.dirty = true;
    requested = null;
    S.desk(summary);
  }
  async function saveReview() {
    const p = S.project;
    if (writing === p) return;
    writing = p;
    saveStatus();
    try {
      const text = await P.serialize(p);
      if (S.project !== p) {
        toast(
          "The review changed while preparing the download. Save the current review again.",
          true,
        );
        return;
      }
      download((p.origin === "simulation" ? "simulation-" : "") + p.run + ".science.json", text);
      // A browser download request provides no notice of completion or cancellation.
      if (S.dirty) requested = p;
      toast("Review download requested. Keep the original instrument files too.");
    } catch (e) {
      toast(e.message, true);
    } finally {
      if (writing === p) writing = null;
      saveStatus();
    }
  }
  async function openReview(file) {
    const current = S.project,
      version = ++openVersion;
    try {
      if (file) limit(file, P.maxBytes);
      const text = file ? P.decode(await file.arrayBuffer()) : null;
      const matches = file && requested === current && text === (await P.serialize(current));
      const next = matches ? current : file ? await P.deserialize(text) : await RoverDemo();
      if (version !== openVersion) return;
      if (current !== S.project || $("#dialog").open || !$("#saveState")) {
        toast("Review not opened. Finish your current work and try again.", true);
        return;
      }
      if (matches) {
        S.dirty = false;
        requested = null;
        saveStatus();
        toast("Verified. The file matches the current review byte for byte.");
        return;
      }
      checkReplace(() => {
        reset(next);
        if (file) toast("Review bytes match the saved checksums. The source is operator-supplied.");
      });
    } catch (ex) {
      if (version === openVersion) toast("Review not opened. " + ex.message, true);
    }
  }
  function controls() {
    saveStatus();
    click("#confirmSave", () => {
      if (requested !== S.project) return;
      requested = null;
      S.dirty = false;
      saveStatus();
      toast("Copy confirmed by operator.");
    });
    click("#fresh", () =>
      modal(
        "New sample run",
        `<p>Use the same run and site IDs as a visit receipt if you plan to link it. All work stays in memory until you save.</p>
     ${input("run", "Run ID", "", "field-01", "required")}
     ${S.dirty ? '<p class="warn">Unsaved entries in this review will be lost. Cancel to save a copy first.</p><label class="row"><input type="checkbox" required name="replace"> Replace this unsaved review</label>' : ""}`,
        (fd) => {
          reset(P.newProject(fd.get("run").trim()));
        },
        "Start run",
      ),
    );
    click("#save", saveReview);
    click("#open", () => {
      $("#projectFile").value = "";
      $("#projectFile").click();
    });
    $("#projectFile").onchange = (e) => {
      const file = e.target.files[0];
      if (file) openReview(file);
    };
    click("#example", () => openReview(null));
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
    ${area("notes", "Science notes and uncertainty", s.notes)}`;
    modal(
      prev ? "Review sample details" : "Add sample",
      form,
      async (fd) => {
        const j = prev ? index : S.project.samples.length;
        const x = { ...s };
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
          x[k] = editedText(fd, k, s[k]);
        x.depthCm = num(fd.get("depthCm"));
        await commit(withSample(x, j), j, prev ? selected : {});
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
        const f = fd.get("receipt");
        let receipt = null;
        if (fd.get("remove")) {
          if (f.name || f.size) throw Error("Choose a new receipt or unlink the existing one.");
        } else {
          limit(f, 65536);
          receipt = P.validateReceipt(JSON.parse(P.decode(await f.arrayBuffer())));
        }
        await commit(withSample({ ...s, receipt }));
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
      ${area("note", "Mass, depth, seal and handoff evidence", c.note)}`;
    modal("Return record", form, async (fd) => {
      const cache = {
        id: fd.get("id").trim(),
        sampleId: fd.get("sampleId"),
        massG: num(fd.get("massG")),
        state: fd.get("state"),
        note: editedText(fd, "note", c.note),
      };
      await commit({ ...p, cache });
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
  function metadataFrom(fd, previous = {}) {
    const meta = P.metadata();
    for (const k of Object.keys(meta))
      meta[k] = k === "positionMm" ? num(fd.get(k)) : editedText(fd, k, previous[k]);
    return meta;
  }
  function correctScan(i) {
    const s = active(),
      old = s.scans[i];
    modal(
      "Correct observation details",
      `<p>${esc(old.info.id)} · ${esc(old.name)}. The reading ID and original trace stay fixed. Save a separate review to preserve earlier notes.</p>${metadataForm(old.info, true)}`,
      async (fd) => {
        const scans = s.scans.slice();
        scans[i] = { ...old, info: { ...metadataFrom(fd, old.info), id: old.info.id } };
        await commit(withSample({ ...s, scans }));
        toast("Details updated. The source file is unchanged.");
      },
      "Save details",
    );
  }
  function unlinkScan(i) {
    const s = active(),
      old = s.scans[i];
    modal(
      "Unlink this observation?",
      `<p>Remove ${esc(old.info.id)} · ${esc(old.name)} from ${esc(active().id)} in this review. The source file and previous downloads remain on disk. Keep a copy of the reading before unlinking.</p>`,
      async () => {
        const scans = s.scans.filter((_, j) => i !== j);
        await commit(withSample({ ...s, scans }), index, {});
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
    const used = new Set(s.scans.map((t) => t.info.id));
    let n = s.scans.length + 1;
    while (used.has("R-" + String(n).padStart(2, "0"))) n++;
    modal(
      "Add an observation",
      `
     <p>Link one normalized UTF-8 file to <b>${esc(s.id)}</b> at <b>${esc(s.site)}</b>. Keep the unmodified instrument export separately.</p>
     <div class="box"><div>Supported two-column headers</div>
       <code>wavelength_nm,absorbance_od</code><br><code>wavelength_nm,intensity_counts</code>
       <div class="fine">Increasing wavelengths · finite signed values · 50,000 rows or 4 MiB maximum. No native instrument files.</div>
     </div>
     <label class="control">Trace file<input type="file" accept=".txt,.csv,.tsv" name="trace" required></label>
     ${metadataForm(P.metadata({ id: "R-" + String(n).padStart(2, "0") }), false)}
     <p>No time, height, sample identity or measurement type is inferred from a filename.</p>`,
      async (fd) => {
        const f = fd.get("trace");
        limit(f, 4 * 1024 * 1024);
        const meta = metadataFrom(fd);
        const scan = await P.reading(f.name, P.decode(await f.arrayBuffer()), meta);
        const scans = [...s.scans, scan];
        await commit(withSample({ ...s, scans }), index, { ...selected, [scan.kind]: meta.id });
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
  function scanContexts(scans) {
    // A sample can have several devices or settings, even at the same height.
    const groups = new Map();
    for (const { info: t } of scans) {
      const key = JSON.stringify([t.instrument, t.settings, t.dark, t.reference]);
      if (!groups.has(key)) groups.set(key, { setup: t, readings: [] });
      groups.get(key).readings.push(t.id);
    }
    return Array.from(
      groups.values(),
      ({ setup, readings }) =>
        `<div class="scanContext long"><strong>${groups.size === 1 ? "All readings" : esc(readings.join(", "))}</strong>
      · Instrument ${recorded(setup.instrument)} · Dark ${recorded(setup.dark)} · Reference ${recorded(setup.reference)}
      <div class="pre">Settings and source · ${recorded(setup.settings)}</div></div>`,
    ).join("");
  }
  function debriefRow(s, i) {
    const r = s.receipt;
    const issues = P.issues(s);
    return `<article class="panel pad debriefitem">
     <div class="print-context">${esc(S.project.run)} &nbsp; / &nbsp; ${sim() ? "Simulation" : "User files"} &nbsp; / &nbsp; Sample ${i + 1} of ${S.project.samples.length}</div>
     <div class="row between wrap"><h2>${esc(s.site)} <span class="quiet">/</span> ${esc(s.id)}</h2>${btn("Inspect " + icons.arrow, "link", 'data-sample="' + i + '"')}</div>
     <p class="pre">${recorded(s.reason, "No site rationale recorded.")}</p>
     <dl class="facts wide">
       ${info("Cuvette", s.container)}${info("Handoff slot", s.slot)}
       ${info("Depth", s.depthCm === null ? "" : s.depthCm + " cm")}${info("Depth source", s.depthEvidence)}
       ${info("Arm record", s.handoff)}
       ${info("Visit", r ? `${r.run} / ${r.site} · ${r.subject} · r${r.revision} · epoch ${r.epoch}` : "No receipt")}
     </dl>
     ${r ? `<p class="mono tiny long">${esc(r.fingerprint)} · operator reference</p>` : ""}
     ${preview(s, i)}
     ${
       s.scans.length
         ? `<div class="scroll"><table class="scanlist">
       <thead><tr><th>Reading</th><th>Quantity</th><th>Position</th><th>Captured (UTC)</th><th>SHA-256 prefix</th><th>Source file</th></tr></thead>
       <tbody>${s.scans
         .map(
           (
             t,
           ) => `<tr><td>${esc(t.info.id)}</td><td>${names[t.kind]} · ${t.unit}</td><td>${esc(position(t))}</td><td>${esc(t.info.capturedAt) || "Unknown"}</td>
       <td class="mono" title="${t.sha256}">${t.sha256.slice(0, 12)}…</td><td>${esc(t.name)}</td></tr>`,
         )
         .join("")}</tbody></table></div>${scanContexts(s.scans)}`
         : "<p>No observations recorded.</p>"
     }
     <div class="row wrap tags">${issues.map(chip).join("") || badge("No missing fields detected")}</div>
     <h3>Science interpretation</h3><p class="pre">${recorded(s.notes, "No interpretation recorded.")}</p>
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
       <div class="print-context">${esc(p.run)} &nbsp; / &nbsp; ${sim() ? "Simulation" : "User files"} &nbsp; / &nbsp; Return</div>
       <div class="row between wrap"><h2>Return record</h2>${btn(c ? "Edit record" : "Record a return", "ghost small", 'id="cache"')}</div>
       ${
         c
           ? `<dl class="facts wide">${info("Container ID", c.id)}${info("Linked sample", c.sampleId)}
         ${info("Mass", c.massG === null ? "" : c.massG + " g")}${info("State", c.state)}</dl><p class="pre">${recorded(c.note, "No supporting evidence recorded.")}</p>`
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
         <p class="pre">${recorded(s.notes, "No notes recorded. Use Edit details to add an interpretation or describe uncertainty.")}</p>
         <details><summary>What can I import?</summary>
            <p>Start a new run, then add a sample and one normalized CSV or TSV per reading. Supply <code>wavelength_nm,absorbance_od</code> or <code>wavelength_nm,intensity_counts</code>. Positive wavelengths must increase. Negative readings are allowed. Each file may contain up to 50,000 rows and 4 MiB.</p>
            <p>When you download an edited review, open the same file to check that it matches or choose I saved a copy after checking Downloads. Save review creates one JSON file with the source text and checksums. It holds up to 48 samples, 100 readings per sample and 500,000 total rows or 16 MiB of trace data. Open review checks saved data before replacing the current run. Keep original exports separately.</p>
            <p>The viewer keeps imported traces separate from the reference experiments. It never labels them using models trained on an unrelated library.</p>
         </details>
      </div>`,
    );
    controls();
    drawScans(s);
  };
})();

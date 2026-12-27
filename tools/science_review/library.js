// Search the pinned public catalog. Keep the same eligibility rules as schema.sql.
(function () {
  "use strict";
  const S = globalThis.Science;
  const {
    $,
    assets,
    esc,
    select,
    number,
    btn,
    icons,
    info,
    title,
    badge,
    citation,
    srcLink,
    bind,
    plot,
    replace,
    download,
  } = S;
  if (!assets.library) return;
  const { records, sources } = assets.library,
    all = Object.values(records);
  const labels = {
    development: "Development",
    challenge: "Held out",
    known: "Known class",
    outside: "Outside class",
  };
  const roles = Object.entries(labels),
    state = { id: "row-49", match: "", q: "", domain: "all", role: "all" };
  const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
  function angle(a, b) {
    const cosine = dot(a, b) / (Math.hypot(...a) * Math.hypot(...b));
    return (Math.acos(Math.min(1, Math.max(-1, cosine))) * 180) / Math.PI;
  }
  function candidates(r) {
    return all
      .filter(
        (s) =>
          s.domain === r.domain &&
          s.group_id !== r.group_id &&
          (s.role === "development" || (s.role === "known" && r.fold !== s.fold)),
      )
      .map((s) => ({ record: s, angle: angle(r.values, s.values) }))
      .sort((a, b) => a.angle - b.angle || a.record.id.localeCompare(b.record.id));
  }
  const abs = (r) => r.domain === "absorbance";
  const describe = (r) =>
    abs(r)
      ? Object.entries(r.concentrations_mol_l)
          .filter(([, v]) => v > 0)
          .map(([k]) => k)
          .join(" · ")
      : r.label;
  const recordName = (r) => r.id + "  /  " + describe(r);
  const axisName = (r) => (abs(r) ? "Absorbance (OD)" : "Reflectance (fraction)");
  const link = (r) => {
    if (abs(r)) return r.role === "challenge" && assets.absorbance ? "#lab/mixtures/" + r.id : "";
    return assets.minerals ? "#lab/minerals/f" + r.fold + "-" + r.id : "";
  };
  function filter() {
    const text = state.q.toLowerCase().trim().split(/\s+/);
    return all.filter(
      (r) =>
        (state.domain === "all" || r.domain === state.domain) &&
        (state.role === "all" || r.role === state.role) &&
        text.every((t) =>
          [r.id, r.label, r.sample_name, describe(r), r.group_id]
            .join(" ")
            .toLowerCase()
            .includes(t),
        ),
    );
  }

  S.library = (rail, id) => {
    if (typeof id === "string" && Object.hasOwn(records, id))
      Object.assign(state, { id, q: "", match: "", role: "all", domain: "all" });
    function view() {
      const r = records[state.id],
        source = sources[r.domain],
        nearest = candidates(r);
      const ref = nearest.find((n) => n.record.id === state.match) || nearest[0];
      const s = ref.record,
        more = link(r),
        nm = source.axis;
      const listrole = roles.filter(
        ([k], i) => state.domain === "all" || (state.domain === "absorbance") === i < 2,
      );
      const details = abs(r)
        ? Object.entries(r.concentrations_mol_l)
            .map(([k, v]) => info(k, number(v * 1000, 2) + " mmol/L"))
            .join("")
        : info("Specimen group", r.group_id) + info("Held-out fold", r.fold + " of 5");
      replace(
        rail +
          title(
            "PUBLIC DATA &nbsp; / &nbsp; 58,830 READINGS",
            "Reference library",
            "Explore 190 measured spectra. Each comparison uses eligible references of the same measurement type.",
            badge("Read only", "blue"),
          ) +
          `
        <div class="panel toolbar librarytools">
          <label class="control">Search by label, name or ID<input type="search" id="lookup" placeholder="Try hematite or row-49" value="${esc(state.q)}" maxlength="100"></label>
          ${select(
            "domain",
            "Measurement",
            [
              ["all", "All measurements"],
              ["absorbance", "Absorbance · 80"],
              ["reflectance", "Reflectance · 110"],
            ],
            state.domain,
          )}
          ${select("role", "Study role", [["all", "All roles"], ...listrole], state.role)}
          ${btn("Clear filters", "ghost small", 'id="clearSearch"')}
        </div>
        <div class="cataloggrid">
          <article class="panel lookup">
            <div class="row between"><h2>Records</h2><span class="quiet" id="total" role="status"></span></div>
            <div id="records" role="group" aria-label="Search results"></div>
          </article>
          <div class="record">
            <article class="panel dark">
             <div class="row between wrap"><h2 id="catalogTitle">${esc(recordName(r))}</h2>${badge(labels[r.role])}</div>
             <div id="catalogPlot"></div>
            </article>
            <article class="panel pad">
              <div class="row between wrap">
               <h2>Compare shapes</h2>${badge(number(ref.angle, 2) + "° apart")}
              </div>
              <div class="refpair">
                ${select(
                  "compareRef",
                  "Eligible references · " + nearest.length + " sorted by angle",
                  nearest.map((n) => [
                    n.record.id,
                    recordName(n.record) + "  /  " + number(n.angle, 2) + "°",
                  ]),
                  s.id,
                )}
                ${btn("Open reference " + icons.arrow, "subtle small", 'id="inspectRef"')}
              </div>
              <p class="fine">Smaller angles indicate more similar shapes. Every query has a closest neighbor, even when its class is missing. ${abs(r) ? "Only single and two-component rows from other combinations qualify." : "Only known minerals from a different specimen group and fold qualify."}</p>
            </article>
          </div>
        </div>
        <section class="panel pad recordmeta">
         <div class="row between wrap"><h2>Source record &nbsp;·&nbsp; ${esc(r.id)}</h2>
           <div class="row wrap">${more ? `<a href="${more}" class="button subtle small">Open test case ${icons.arrow}</a>` : ""}
             ${btn(icons.save + "Export with labels", "ghost small", 'id="exportRef"')}</div>
         </div>
         <dl class="facts wide">
            ${info("Original name", r.sample_name)}${info("Published label", describe(r))}
            ${info("Instrument", source.instrument)}${info("Measurement", axisName(r))}
            ${info("Range", nm[0] + "–" + nm.at(-1) + " nm")}${info("Readings", nm.length)}
            ${details}
         </dl>
         ${abs(r) && Number(r.id.slice(4)) >= 72 ? '<p class="outcome caution">Audit flag · The observed trend in rows 72–81 conflicts with the order of the published concentrations. These original labels are unchanged.</p>' : ""}
         <p class="fine">${esc(source.provenance)} Exports include the published answers for review.</p>
        </section>
        ${citation(`${srcLink(source.url, source.citation)} &nbsp; / &nbsp; ${srcLink(source.license_url, source.license)}`)}
      `,
      );
      const series = [r, s].map((t) => ({
        name: recordName(t),
        points: nm.map((x, i) => [x, t.values[i]]),
      }));
      plot("#catalogPlot", series, source.unit, {
        label: "Measured record and eligible reference",
        axis: axisName(r),
      });
      function choose(id, reset = false) {
        if (reset) Object.assign(state, { q: "", domain: "all", role: "all" });
        Object.assign(state, { id, match: "" });
        view();
        if (matchMedia("(max-width:800px)").matches)
          $("#catalogTitle").scrollIntoView({ block: "start" });
      }
      function hits(scroll = false) {
        const found = filter();
        $("#total").textContent = found.length + " of " + all.length;
        $("#records").innerHTML = found.length
          ? found
              .map((t) =>
                btn(
                  `<span>${esc(describe(t))}<small>${esc(t.id)} &nbsp;·&nbsp; ${labels[t.role]}</small></span>${icons.next}`,
                  "result",
                  `data-record="${esc(t.id)}" aria-pressed="${r === t}"`,
                ),
              )
              .join("")
          : '<p class="nohits">No matching records. Clear the filters or search by ID.</p>';
        bind("[data-record]", (el) => choose(el.dataset.record));
        const active = $('#records [aria-pressed="true"]');
        if (scroll && active)
          $("#records").scrollTop = Math.max(
            0,
            active.offsetTop - active.offsetHeight * ($("#records").clientHeight > 300 ? 2 : 0),
          );
        else $("#records").scrollTop = 0;
      }
      hits(true);
      $("#lookup").oninput = (e) => {
        state.q = e.target.value;
        hits();
      };
      $("#domain").onchange = (e) => {
        state.domain = e.target.value;
        state.role = "all";
        view();
      };
      $("#role").onchange = (e) => {
        state.role = e.target.value;
        hits();
      };
      $("#clearSearch").onclick = () => {
        choose(r.id, true);
        $("#lookup").focus();
      };
      $("#compareRef").onchange = (e) => {
        state.match = e.target.value;
        view();
      };
      $("#inspectRef").onclick = () => choose(s.id, true);
      $("#exportRef").onclick = () =>
        download(
          r.id + ".reference.json",
          JSON.stringify(
            {
              format: "public-spectrum-with-labels-v1",
              source,
              record: r,
              description:
                "Public reference with labels. Independent of field records. Axis in nm, values in source.unit.",
            },
            null,
            2,
          ) + "\n",
        );
    }
    view();
  };
})();

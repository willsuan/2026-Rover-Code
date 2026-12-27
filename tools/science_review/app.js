(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const main = $("#main"),
    dialog = $("#dialog"),
    assets = JSON.parse($("#assets").textContent);
  const esc = (v) =>
    String(v ?? "").replace(
      /[<>"'&]/g,
      (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", "'": "&#39;", '"': "&quot;" })[c],
    );
  const number = (n, places = 2) => (Number.isFinite(n) ? n.toFixed(places) : "—");
  const signed = (v, places = 2) => (v > 0 ? "+" : "") + number(v, places);
  const btn = (s, cls = "", extra = "") =>
    `<button type="button" class="${cls}" ${extra}>${s}</button>`;
  const options = (values, current) =>
    values
      .map((v) => {
        const [k, t] = Array.isArray(v) ? v : [v, v];
        return `<option value="${esc(k)}" ${String(current) === String(k) ? "selected" : ""}>${esc(t)}</option>`;
      })
      .join("");
  const select = (id, label, values, current, cls = "") =>
    `<label class="control ${cls}">${esc(label)}<select id="${id}">${options(values, current)}</select></label>`;
  const choices = (label, name, values, value) =>
    `<div class="choices" role="group" aria-label="${esc(label)}">${values.map(([k, t]) => btn(esc(t), "", `aria-pressed="${k === value}" data-${name}="${esc(k)}"`)).join("")}</div>`;
  const title = (kicker, name, description, aside = "") =>
    `<div class="lead"><div><div class="eyebrow">${kicker}</div><h1>${name}</h1><p>${description}</p></div>${aside}</div>`;
  const recorded = (value, fallback = "Unknown") =>
    esc(String(value ?? "").trim() ? value : fallback);
  const info = (label, value) =>
    `<div><dt>${esc(label)}</dt><dd${/[\r\n\t]|  /.test(value) ? ' class="pre"' : ""}>${recorded(value)}</dd></div>`;
  const badge = (text, style = "") => `<span class="badge ${style}">${esc(text)}</span>`;
  const srcLink = (href, label) =>
    `<a href="${esc(href)}" target="_blank" rel="noreferrer noopener">${esc(label)} ↗</a>`;
  const citation = (text) => `<p class="credit">${text}</p>`;
  const icons = {
    prev: '<svg viewBox="0 0 20 20"><path d="m12.5 4-6 6 6 6"/></svg>',
    next: '<svg viewBox="0 0 20 20"><path d="m7.5 4 6 6-6 6"/></svg>',
    close: '<svg viewBox="0 0 20 20"><path d="m5 5 10 10M5 15 15 5"/></svg>',
    save: '<svg viewBox="0 0 20 20"><path d="M10 2v10m-4-4 4 4 4-4M3 12v5h14v-5"/></svg>',
    plus: '<svg viewBox="0 0 20 20"><path d="M10 3v14M3 10h14"/></svg>',
    show: '<svg viewBox="0 0 20 20"><path d="M1 10Q10-3 19 10 10 23 1 10Z"/><circle cx="10" cy="10" r="3"/></svg>',
    arrow: '<svg viewBox="0 0 20 20"><path d="M3 10h14M11 4l6 6-6 6"/></svg>',
  };
  const iconButton = (icon, id, label) =>
    btn(icons[icon], "icon", `id="${id}" aria-label="${esc(label)}" title="${esc(label)}"`);
  const pager = (label, values, current) =>
    `<div class="pager">${iconButton("prev", "prev", "Previous case")}<label><span class="sr">${esc(label)}</span><select id="chooseCase">${options(values, current)}</select></label>${iconButton("next", "next", "Next case")}</div>`;
  const bindPager = (values, id, fn) => {
    const i = values.indexOf(id);
    $("#prev").onclick = () => fn(values[(i + values.length - 1) % values.length]);
    $("#next").onclick = () => fn(values[(i + 1) % values.length]);
    $("#chooseCase").onchange = (e) => fn(e.target.value);
  };
  const plots = [];
  function plot(selector, series, units, options) {
    plots.push(RoverCharts.plot($(selector), series, units, options));
  }
  function replace(html) {
    while (plots.length) plots.pop()();
    main.innerHTML = html;
  }
  function bind(sel, fn) {
    for (const el of document.querySelectorAll(sel)) el.onclick = () => fn(el);
  }
  function download(name, content, type = "application/json") {
    const a = document.createElement("a");
    a.download = name;
    a.href = URL.createObjectURL(new Blob([content], { type }));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  let formChanged = false,
    submitting = false,
    pendingNavigation = false;
  function modal(title, contents, submit = null, action = "Save") {
    formChanged = false;
    $("#dialogBody").innerHTML =
      `<form id="edit" method="dialog"><div class="row between"><h2 id="dialogTitle">${esc(title)}</h2>${iconButton("close", "close", "Close")}</div>
     ${contents}
     <p id="formError" role="alert" hidden></p>
     <div class="row end">${btn(submit ? "Cancel" : "Close", "plain", 'id="cancel"')}${submit ? `<button type="submit" class="primary">${esc(action)}</button>` : ""}</div></form>`;
    dialog.setAttribute("aria-labelledby", "dialogTitle");
    $("#close").onclick = $("#cancel").onclick = () => dialog.close();
    $("#edit").oninput = $("#edit").onchange = () => {
      formChanged = true;
    };
    $("#edit").onsubmit = async (e) => {
      e.preventDefault();
      if (!submit) {
        dialog.close();
        return;
      }
      const form = e.currentTarget,
        b = form.querySelector('[type="submit"]'),
        err = $("#formError");
      if (b.disabled) return;
      // A file import may await reads and several checksums. Keep the target
      // sample and inputs fixed until this transaction completes.
      const data = new FormData(form);
      submitting = true;
      form.inert = true;
      form.setAttribute("aria-busy", "true");
      b.disabled = true;
      try {
        await submit(data);
        dialog.close();
      } catch (ex) {
        err.textContent = ex.message;
        err.hidden = false;
        err.scrollIntoView({ block: "nearest" });
      } finally {
        submitting = false;
        form.inert = false;
        form.removeAttribute("aria-busy");
        b.disabled = false;
      }
    };
    dialog.showModal();
  }
  let timer;
  function toast(text, error = false) {
    const box = $("#status");
    clearTimeout(timer);
    box.hidden = false;
    box.classList.toggle("error", error);
    box.textContent = text;
    timer = setTimeout(() => (box.hidden = true), error ? 8000 : 4200);
  }
  const S = (globalThis.Science = {
    $,
    main,
    assets,
    esc,
    number,
    signed,
    onReplace: (fn) => plots.push(fn),
    btn,
    icons,
    info,
    recorded,
    select,
    options,
    choices,
    title,
    badge,
    srcLink,
    citation,
    pager,
    bindPager,
    plot,
    replace,
    bind,
    download,
    modal,
    toast,
    iconButton,
  });
  let current = "";
  function navigate() {
    const [page, mode, id] = location.hash.slice(1).split("/");
    const view = ["desk", "debrief", "lab", "studies"].includes(page)
      ? page
      : assets.absorbance
        ? "lab"
        : "desk";
    if (dialog.open) {
      pendingNavigation = true;
      return;
    }
    document.querySelectorAll("nav a").forEach((a) => {
      if (a.hash === "#" + view) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    if (view === "lab") S.lab(mode, id);
    else if (view === "studies") S.research();
    else S.desk(view === "debrief");
    if (current !== view + ":" + mode) {
      window.scrollTo(0, 0);
      current = view + ":" + mode;
    }
  }
  async function init() {
    try {
      S.project = await RoverDemo();
    } catch (err) {
      S.project = RoverProject.newProject("review-01");
      toast("Example data unavailable. " + err.message, true);
    }
    navigate();
    window.addEventListener("hashchange", navigate);
    dialog.addEventListener("cancel", (event) => {
      if (submitting) event.preventDefault();
    });
    dialog.addEventListener("close", () => {
      if (dialog.open) return;
      formChanged = false;
      if (pendingNavigation) {
        pendingNavigation = false;
        navigate();
      }
    });
    window.addEventListener("beforeunload", (e) => {
      if (S.dirty || (dialog.open && (formChanged || submitting))) {
        e.preventDefault();
        e.returnValue = true;
      }
    });
  }
  window.addEventListener("DOMContentLoaded", () =>
    init().catch((e) => {
      main.textContent = "Unable to open the local science review. " + e.message;
    }),
  );
})();

// The study has no network or persistent storage. Files can be reopened by their owner.
(function () {
  "use strict";
  const version = "hf459-readers-1",
    format = "reading-session-1";
  function check(condition, message) {
    if (!condition) throw Error(message);
  }
  function keys(o, fields) {
    return (
      o &&
      typeof o === "object" &&
      !Array.isArray(o) &&
      Object.keys(o).sort().join(" ") === fields.split(" ").sort().join(" ") &&
      fields.split(" ").every((k) => Object.hasOwn(o, k))
    );
  }
  function shuffle(list) {
    const out = list.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }
  function strata(form) {
    const groups = new Map();
    for (const [key, r] of Object.entries(form.cases)) {
      if (!groups.has(r.stratum)) groups.set(r.stratum, []);
      groups.get(r.stratum).push(key);
    }
    return Array.from(groups.values());
  }
  function start(form, profile) {
    const ids = Object.keys(form.cases);
    const packet = {
      study: version,
      form: form.id,
      id: crypto.randomUUID(),
      profile,
      order: shuffle(ids),
      again: shuffle(ids),
      advised: shuffle(strata(form).flatMap((g) => shuffle(g).slice(0, g.length / 2))),
      first: [],
      second: [],
    };
    return validate(form, packet);
  }
  function validEstimate(value) {
    return Number.isFinite(value) && value >= 0 && value <= 1e6;
  }
  function validate(form, p) {
    check(
      keys(p, "study form id profile order again advised first second") &&
        p.study === version &&
        form &&
        p.form === form.id,
      "Choose a response from this reader set and study.",
    );
    check(
      ["practice", "new"].includes(p.profile) &&
        typeof p.id === "string" &&
        /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(p.id),
      "Invalid session identity.",
    );
    const n = Object.keys(form.cases).length;
    for (const [list, count] of [
      [p.order, n],
      [p.again, n],
      [p.advised, n / 2],
    ]) {
      check(
        Array.isArray(list) &&
          list.length === count &&
          new Set(list).size === count &&
          list.every((id) => typeof id === "string" && Object.hasOwn(form.cases, id)),
        "Missing, repeated or unrelated case.",
      );
    }
    for (const g of strata(form))
      check(
        g.filter((id) => p.advised.includes(id)).length === g.length / 2,
        "Unbalanced suggestion assignment.",
      );
    for (const [list, order] of [
      [p.first, p.order],
      [p.second, p.again],
    ]) {
      check(
        Array.isArray(list) &&
          list.length <= n &&
          list.every(
            (r, i) =>
              keys(r, "case value hold") &&
              r.case === order[i] &&
              validEstimate(r.value) &&
              typeof r.hold === "boolean",
          ),
        "Incorrect answer order, value or decision.",
      );
    }
    check(
      !p.second.length || p.first.length === n,
      "The first pass must be complete before review.",
    );
    return p;
  }
  async function hash(s) {
    const data = new TextEncoder().encode(s);
    const bytes = await crypto.subtle.digest("SHA-256", data);
    return Array.from(new Uint8Array(bytes), (v) => v.toString(16).padStart(2, "0")).join("");
  }
  async function seal(form, p) {
    const payload = JSON.stringify(validate(form, p));
    const checksum = await hash(payload);
    return JSON.stringify({ format, payload: JSON.parse(payload), checksum });
  }
  async function unseal(forms, text) {
    let o;
    try {
      o = JSON.parse(text);
    } catch {
      throw Error("Expected a saved response file.");
    }
    check(
      keys(o, "format payload checksum") && o.format === format && o.payload,
      "Expected a saved response file.",
    );
    check(
      (await hash(JSON.stringify(o.payload))) === o.checksum,
      "The response file no longer matches its checksum.",
    );
    return validate(forms[o.payload.form], o.payload);
  }
  function ticket(p) {
    return hash(JSON.stringify({ ...p, second: [] }));
  }
  async function hints(config, p, text) {
    check(p.first.length === p.order.length, "Finish the first pass before viewing suggestions.");
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      throw Error("Expected a suggestions file.");
    }
    check(
      keys(data, "study ticket advice") &&
        data.study === version &&
        data.ticket === (await ticket(p)) &&
        keys(data.advice, p.advised.join(" ")),
      "Choose the suggestions file matching this saved first pass.",
    );
    for (const id of p.advised) {
      const v = data.advice[id];
      check(
        Number.isFinite(v) && (await hash(id + " " + v.toFixed(6))) === config.expected[id],
        "A model suggestion differs from the original fit.",
      );
    }
    return data.advice;
  }
  const api = { start, validate, seal, unseal, hints, validEstimate, check, ticket };
  if (typeof module === "object") module.exports = api;
  else {
    const config = JSON.parse(document.querySelector("#inputs").textContent);
    const $ = (s) => document.querySelector(s);
    function status(message) {
      $("#status").innerText = message;
      $("#status").hidden = !message;
    }
    function save(name, data) {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([data], { type: "application/json" }));
      a.download = name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 20000);
    }
    async function file(item) {
      check(item && item.size <= 64000, "Choose a small study JSON file.");
      return item.text();
    }
    function pick(selector, handler) {
      const input = $(selector);
      input.onchange = async () => {
        const selected = Array.from(input.files);
        input.value = "";
        if (!selected.length) return;
        input.disabled = true;
        try {
          status("");
          await handler(selected);
        } catch (e) {
          status(e.message);
        } finally {
          input.disabled = false;
        }
      };
    }
    globalThis.Reader = { ...api, config, $, status, save, file, pick };
  }
})();

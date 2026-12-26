"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const write = (id, value) => {
    $(id).textContent = value;
  };
  const colors = {
    base: "#f5c76c",
    active: "#7ed6ce",
    signal: "#ff9876",
    soft: "#9faab4",
    grid: "#323940",
  };
  const reading = {
    updated: "Visual update",
    ignored: "Match ignored",
    unsupported: "No usable match",
    between: "Between exposures",
    missing: "No pair received",
    unusable: "Unusable pair",
  };
  const blank = "—";
  let card,
    index = 0,
    sheets = null,
    loading = 0,
    anim = null,
    start = 0;
  const base = () => $("reference").value;
  const label = () => $("reference").selectedOptions[0].textContent;
  const mm = (value) =>
    value === null || value === undefined ? blank : value.toFixed(1);

  function fail() {
    pause();
    $("desk").hidden = true;
    $("startup").hidden = false;
    write(
      "startup",
      "The comparison could not be read. Regenerate the review from the archived paths.",
    );
  }
  const data = JSON.parse($("recording").textContent);
  if (
    data.scope !== "synthetic" ||
    data.format !== "exposure-review-1" ||
    data.cards.length !== 9
  ) {
    fail();
    return;
  }
  write("digest", "Comparison SHA-256 · " + data.comparison);

  function drawPictures() {
    if (!sheets) return;
    const k = Math.floor(index / 2);
    function draw(name, img, ok, why) {
      const canvas = $(name),
        msg = $(name + "Text");
      canvas.hidden = !ok;
      msg.hidden = ok;
      if (!ok) {
        msg.textContent = why;
        return;
      }
      const ctx = canvas.getContext("2d");
      ctx.drawImage(
        img,
        (k % 13) * 192,
        Math.floor(k / 13) * 120,
        192,
        120,
        0,
        0,
        192,
        120,
      );
    }
    draw("source", sheets[0], card.present[k], "No pair delivered");
    draw(
      "processed",
      sheets[1],
      card.usable[k],
      card.present[k] ? "Unusable pair" : "No image evidence",
    );
    write(
      "imageTime",
      (index % 2 ? "Last slot · " : "Slot · ") + (k / 5).toFixed(1) + " s",
    );
    write(
      "clipping",
      card.present[k] ? mm(card.clip[k]) + "% near rail" : "Absent",
    );
    const state = card.state[2 * k];
    write(
      "trace",
      {
        degraded: "Normalized",
        nominal: "Unchanged",
        absent: "Unavailable",
        unusable: "Rejected",
      }[state],
    );
    $("trace").classList.toggle("warn", !card.usable[k]);
    write("update", index ? reading[card.reason[index - 1]] : "Launch");
    const d = card.closure[index - 1],
      veto = card.veto[index - 1];
    $("cycle").classList.toggle("warn", Boolean(veto));
    if (d !== undefined && d !== null)
      write(
        "cycle",
        (veto ? "Rejected 1 s match" : "Loop check") +
          " · " +
          mm(d) +
          " mm apart",
      );
    else {
      const n = card.veto.filter(Boolean).length;
      write(
        "cycle",
        n
          ? "Rejected 1 s matches on this drive · " + n
          : "No long matches rejected",
      );
    }
  }

  async function loadLens(n) {
    const token = ++loading;
    pause();
    sheets = null;
    for (const id of ["source", "processed"]) {
      $(id).hidden = true;
      $(id + "Text").hidden = false;
      write(id + "Text", "Loading exposure…");
    }
    $("desk").dataset.ready = "false";
    for (const [i, id] of ["left", "right"].entries())
      $(id).setAttribute("aria-pressed", String(i === n));
    const load = async (url) => {
      const img = new Image();
      img.src = url;
      await img.decode();
      if (img.naturalWidth !== 2496 || img.naturalHeight !== 240)
        throw Error("Camera atlas dimensions");
      return img;
    };
    try {
      const pair = await Promise.all([
        load(card.received[n]),
        load(card.processed[n]),
      ]);
      if (token !== loading) return;
      sheets = pair;
      $("desk").hidden = false;
      $("startup").hidden = true;
      $("desk").dataset.ready = "true";
      update(index);
    } catch {
      if (token === loading) fail();
    }
  }

  function result(id, k) {
    const raw = card.summary[base()][k],
      candidate = card.summary.adaptive[k];
    const format = k === "over80" ? String : (x) => mm(1000 * x);
    const row = $(id);
    row.replaceChildren();
    function item(type, value, tag = "span") {
      const el = document.createElement(tag);
      el.className = type;
      el.textContent = value;
      row.appendChild(el);
    }
    item("base", format(raw));
    item("arrow", "→");
    item("active", format(candidate));
    item("", k === "over80" ? " / " + card.motions : " mm", "small");
  }

  function results() {
    write("baseName", label());
    write("before", mm(card.error[base()][49]));
    write("after", mm(card.error.adaptive[49]));
    write("cohort", card.motions + " drives · " + card.group);
    result("mean", "mean_m");
    result("tail", "p95_m");
    result("count", "over80");
  }

  function choose(which) {
    pause();
    card = data.cards[which];
    index = card.focus;
    $("select").value = String(which);
    for (const [i, button] of [...$("tabs").children].entries())
      button.setAttribute("aria-pressed", String(i === which));
    write("name", card.name);
    write(
      "sourceID",
      card.group +
        " · " +
        card.part +
        " " +
        String(card.index).padStart(2, "0"),
    );
    write("detail", card.caption);
    results();
    loadLens(card.eye);
  }

  function plot() {
    if (!card || $("desk").hidden) return;
    const canvas = $("error");
    const box = canvas.getBoundingClientRect(),
      dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = box.width,
      H = box.height;
    if (W < 120 || H < 60) return;
    const width = Math.round(W * dpr),
      height = Math.round(H * dpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const raw = card.error[base()],
      adaptive = card.error.adaptive,
      show = $("bound").checked;
    const peak = Math.max(
      12,
      ...raw,
      ...adaptive,
      ...(show ? card.radius : []),
    );
    const step =
      [
        5, 10, 15, 20, 25, 40, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500,
        800, 1000,
      ].find((n) => n * 4 >= peak * 1.05) || Math.ceil(peak * 0.3);
    const top = 11,
      bottom = H - 40,
      left = 39,
      right = W - 17,
      high = step * 4;
    const x = (i) => left + (i / 50) * (right - left);
    const y = (v) => bottom - ((bottom - top) * v) / high;
    $("seek").style.left = left - 8 + "px";
    $("seek").style.width = right - left + 16 + "px";
    const line = (x0, y0, x1, y1, color, weight = 1) => {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = weight;
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    };
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.fillStyle = colors.soft;
    for (let i = 0; i <= 4; i++) {
      const h = y(i * step);
      line(left, h, right, h, colors.grid);
      ctx.fillText(String(i * step), left - 9, h);
    }
    ctx.textAlign = "center";
    for (let i = 0; i <= 5; i++) {
      const at = x(i * 10);
      line(at, top, at, bottom, colors.grid);
      ctx.fillText(i + "s", at, H - 8);
    }
    const strip = bottom + 9;
    for (let i = 0; i <= 25; i++) {
      const start = Math.max(left, x(2 * i - 1) + 1),
        end = Math.min(right, x(2 * i + 1) - 1);
      ctx.fillStyle = "#303840";
      ctx.fillRect(start, strip, end - start, 8);
      if (card.present[i] && card.clip[i] > 0) {
        ctx.globalAlpha = 0.18 + 0.82 * Math.min(1, card.clip[i] / 100);
        ctx.fillStyle = colors.base;
        ctx.fillRect(start, strip, end - start, 8);
        ctx.globalAlpha = 1;
      }
      if (!card.present[i]) {
        for (let j = start; j + 5 < end; j += 6)
          line(j, strip + 7, j + 5, strip + 1, "#74828f");
      }
    }
    ctx.setLineDash([4, 4]);
    if (high >= 80) line(left, y(80), right, y(80), "#ff987687");
    if (index !== card.focus)
      line(x(card.focus), top, x(card.focus), strip + 8, "#c3c9cc66");
    ctx.setLineDash([]);
    const curve = (values, color, weight = 2) => {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = weight;
      ctx.lineJoin = "round";
      for (const [k, value] of values.entries()) {
        if (k) ctx.lineTo(x(k + 1), y(value));
        else ctx.moveTo(x(k + 1), y(value));
      }
      ctx.stroke();
    };
    if (show) {
      ctx.setLineDash([3, 4]);
      curve(card.radius, "#a7b9c6", 1.4);
      ctx.setLineDash([]);
    }
    ctx.setLineDash([6, 3]);
    curve(raw, colors.base);
    ctx.setLineDash([]);
    curve(adaptive, colors.active, 2.35);
    line(x(index), top - 4, x(index), strip + 10, "#eff7fdc4");
    card.veto.forEach((reject, k) => {
      if (!reject) return;
      ctx.save();
      ctx.translate(x(k + 1), strip + 4);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = colors.signal;
      ctx.fillRect(-4.2, -4.2, 8.4, 8.4);
      ctx.strokeStyle = "#111519";
      ctx.lineWidth = 1;
      ctx.strokeRect(-4.2, -4.2, 8.4, 8.4);
      ctx.restore();
    });
    if (index) {
      for (const [values, color] of [
        [raw, colors.base],
        [adaptive, colors.active],
      ]) {
        ctx.beginPath();
        ctx.arc(x(index), y(values[index - 1]), 4.1, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = "#111519";
        ctx.stroke();
      }
    }
  }

  function update(i) {
    index = Math.min(50, Math.max(0, i));
    $("seek").value = String(index);
    $("seek").setAttribute(
      "aria-valuetext",
      (index / 10).toFixed(1) + " seconds",
    );
    write("clock", (index / 10).toFixed(1) + " s");
    $("back").disabled = index === 0;
    $("forward").disabled = index === 50;
    write("e1", mm(card.error[base()][index - 1]));
    write("e2", mm(card.error.adaptive[index - 1]));
    write("e3", mm(card.radius[index - 1]));
    drawPictures();
    plot();
  }

  function pause() {
    if (anim !== null) cancelAnimationFrame(anim);
    anim = null;
    $("playIcon").setAttribute("href", "#play");
    $("playButton").setAttribute("aria-label", "Play");
  }

  function tick(now) {
    const i = Math.floor(((now - start) * Number($("rate").value)) / 100);
    if (i !== index) update(i);
    if (i >= 50) pause();
    else anim = requestAnimationFrame(tick);
  }

  function toggle() {
    if (anim !== null) {
      pause();
      return;
    }
    if (index === 50) update(0);
    start = performance.now() - (index * 100) / Number($("rate").value);
    $("playIcon").setAttribute("href", "#pause");
    $("playButton").setAttribute("aria-label", "Pause");
    anim = requestAnimationFrame(tick);
  }

  for (const [i, view] of data.cards.entries()) {
    const button = document.createElement("button");
    button.textContent = view.tab;
    button.onclick = () => choose(i);
    $("tabs").appendChild(button);
    $("select").appendChild(new Option(view.tab, String(i)));
  }
  $("select").onchange = (e) => choose(Number(e.target.value));
  $("left").onclick = () => loadLens(0);
  $("right").onclick = () => loadLens(1);
  $("playButton").onclick = toggle;
  $("back").onclick = () => {
    pause();
    update(index - 1);
  };
  $("forward").onclick = () => {
    pause();
    update(index + 1);
  };
  $("event").onclick = () => {
    pause();
    update(card.focus);
  };
  $("rate").onchange = () => {
    if (anim !== null) {
      pause();
      toggle();
    }
  };
  $("reference").onchange = () => {
    results();
    update(index);
  };
  $("bound").onchange = plot;
  $("seek").oninput = (e) => {
    pause();
    update(Number(e.target.value));
  };
  $("about").onclick = $("methods").onclick = () => {
    pause();
    $("dialog").showModal();
  };
  $("close").onclick = () => $("dialog").close();
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  document.addEventListener("keydown", (e) => {
    if (
      $("dialog").open ||
      $("desk").hidden ||
      e.altKey ||
      e.ctrlKey ||
      e.metaKey
    )
      return;
    if (e.target.closest("input,select")) return;
    if (e.code === "Space" && !e.target.closest("button")) {
      e.preventDefault();
      toggle();
    }
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      pause();
      update(index + (e.key === "ArrowRight" ? 1 : -1));
    }
  });
  new ResizeObserver(plot).observe($("error"));
  choose(0);
})();

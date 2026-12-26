"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const set = (id, text) => {
    $(id).textContent = text;
  };
  const data = JSON.parse($("metadata").textContent);
  const colors = {
    raw: "#f8c675",
    chosen: "#79dacf",
    muted: "#9aabb5",
    paper: "#151e24",
    grid: "#324149",
  };
  const titles = {
    original: "Original",
    glare: "Glare",
    asymmetric: "Unequal exposure",
    veil: "Veil",
    outages: "Outages",
  };
  const methods = {
    adaptive: "Adaptive",
    uniform: "Uniform",
    clahe: "CLAHE",
    local: "Local",
    switch: "Switch",
    raw: "Raw",
  };
  const treatment = {
    original: "Unchanged",
    uniform: "Weighted detail",
    clahe: "Equalized",
    local: "Local contrast",
    detail: "Detail boost",
    absent: "No pair",
    unusable: "Unusable pair",
  };
  const dash = "—";
  let mode = "adaptive",
    view = "asymmetric",
    frame = 0,
    displayed = null,
    eyeRow = "chosen",
    active = -1,
    token = 0,
    timer = null;
  const cache = new Map();
  const maxFrame = data.count - 1,
    seconds = data.step_us / 1e6;
  const tracked = ["raw", "chosen"];
  const metric = (n, d = 1) => (n === null ? dash : n.toFixed(d));
  const scene = () => data.groups[view];
  const reader = (side) => (side === "raw" ? "raw" : mode);
  const path = (side) => scene().methods[reader(side)];
  const displayTime = (i) => (i * seconds).toFixed(1) + " s";
  const rowElements = {};
  const create = (tag, kind, parent, txt) => {
    const node = document.createElement(tag);
    if (kind) node.className = kind;
    if (txt !== undefined) node.textContent = txt;
    parent.appendChild(node);
    return node;
  };
  function unavailable() {
    stop();
    $("bench").hidden = true;
    $("notice").hidden = false;
    set(
      "notice",
      "The measured stereo replay could not be loaded. Regenerate it from the simulation.",
    );
  }
  if (
    data.format !== "quarry-radiometry-1" ||
    data.scope !== "synthetic" ||
    data.count !== 43
  ) {
    unavailable();
    return;
  }
  set("signature", "Synthetic record SHA-256 · " + data.payload);
  set("encoding", data.display);
  for (const [id, title] of Object.entries(titles)) {
    const b = create("button", "", $("lights"), title);
    b.dataset.scene = id;
    b.onclick = () => selectView(id);
    $("scene").appendChild(new Option(title, id));
  }
  for (const [id, title] of Object.entries(methods)) {
    if (id !== "raw") $("mode").appendChild(new Option(title, id));
  }
  $("mode").value = mode;
  $("seek").max = String(maxFrame);
  for (const side of tracked) {
    const group = create("div", "reader " + side, $("stage"));
    const head = create("div", "readingHead", group);
    const name = create("div", "", head);
    const title = create("strong", "readerName", name);
    const state = create("span", "status", name);
    const score = create("div", "score", head);
    const images = create("div", "images", group);
    const eyes = ["Left", "Right"].map((label, k) => {
      const button = create("button", "eye", images);
      button.id = side + label;
      const canvas = create("canvas", "", button);
      canvas.width = 768;
      canvas.height = 576;
      create("span", "", button, label);
      const message = create("strong", "", button);
      message.hidden = true;
      button.addEventListener("click", (e) => pick(side, k, e));
      return { button, canvas, message };
    });
    rowElements[side] = { group, title, state, score, eyes };
  }

  // Image streams are local, decoded only on demand with a small cache.
  function load(index) {
    if (cache.has(index)) {
      const hit = cache.get(index);
      cache.delete(index);
      cache.set(index, hit);
      return hit;
    }
    const img = new Image();
    img.src = $("still-" + index).textContent;
    const done = img.decode().then(() => {
      if (img.naturalWidth !== 512 || img.naturalHeight !== 384)
        throw Error("Wrong camera dimensions");
      return img;
    });
    cache.set(index, done);
    if (cache.size > 16) cache.delete(cache.keys().next().value);
    return done;
  }
  function decode(pair) {
    return pair === null ? [null, null] : Promise.all(pair.map(load));
  }
  async function show(index) {
    const revision = ++token;
    $("bench").dataset.ready = "false";
    frame = Math.min(maxFrame, Math.max(0, index));
    const position = frame;
    const sample = {
      raw: path("raw").samples[position],
      chosen: path("chosen").samples[position],
    };
    try {
      const [raw, chosen] = await Promise.all([
        decode(scene().received[position]),
        decode(sample.chosen.images),
      ]);
      if (revision !== token) return;
      displayed = {
        raw: { sample: sample.raw, images: raw },
        chosen: { sample: sample.chosen, images: chosen },
      };
      $("bench").hidden = false;
      $("notice").hidden = true;
      $("seek").value = String(frame);
      $("seek").setAttribute(
        "aria-valuetext",
        "Frame " + frame + ", " + displayTime(frame),
      );
      set("clock", displayTime(frame));
      set("frameNumber", "Frame " + frame + " / " + maxFrame);
      $("back").disabled = frame === 0;
      $("forward").disabled = frame === maxFrame;
      active = nearest(displayed[eyeRow].sample.matches, 0, 256, 233);
      for (const side of tracked) headers(side);
      drawEyes();
      inspect();
      levels();
      plot();
      $("bench").dataset.ready = "true";
    } catch (e) {
      if (revision === token) unavailable();
    }
  }

  function nearest(marks, eye, x, y) {
    let best = -1,
      loss = Infinity;
    for (let i = 0; i < marks.length; i++) {
      const [u, v, d] = marks[i];
      const value = ((u - eye * d) / 1000 - x) ** 2 + (v / 1000 - y) ** 2;
      if (value < loss) {
        loss = value;
        best = i;
      }
    }
    return best;
  }
  function pick(side, eye, event) {
    if ($("bench").dataset.ready !== "true") return;
    stop();
    eyeRow = side;
    const r = rowElements[side].eyes[eye].canvas.getBoundingClientRect();
    const x = event.detail
      ? (512 * (event.clientX - r.left)) / r.width - 0.5
      : 256;
    const y = event.detail
      ? (384 * (event.clientY - r.top)) / r.height - 0.5
      : 233;
    active = nearest(displayed[side].sample.matches, eye, x, y);
    drawEyes();
    inspect();
  }
  function reason(s) {
    if (s.state === "absent") return "Pair absent";
    if (s.state === "unusable") return "White lens";
    return (
      {
        initial: "Launch",
        restart: "Restart",
        insufficient_tracks: "Too few tracks",
        poor_distribution: "Poor spread",
        insufficient_second_view: "Weak stereo",
        no_consensus: "No consensus",
        adjustment_support: "Low support",
        step_bounds: "Step rejected",
        depth_sign: "Depth sign",
        ill_conditioned: "Weak geometry",
        unstable_increment: "Unstable step",
        behind_camera: "Depth conflict",
        invalid_scale: "Scale conflict",
        malformed_tracks: "Invalid tracks",
        pnp: "Pose solver",
      }[s.reason] || "No pose"
    );
  }
  function headers(side) {
    const el = rowElements[side],
      s = displayed[side].sample;
    el.title.textContent = methods[reader(side)];
    el.state.textContent =
      side === "raw"
        ? s.state === "absent"
          ? "Missing"
          : "Received"
        : treatment[s.state];
    el.state.classList.toggle("bad", ["absent", "unusable"].includes(s.state));
    el.score.replaceChildren();
    if (s.accepted) {
      create("span", "value", el.score, s.matches.length + " inliers");
      create("span", "unit", el.score, metric(s.error_mm) + " mm");
      el.score.title = "Stereo inliers and translation error on this step";
    } else {
      create("span", frame ? "loss" : "unit", el.score, reason(s));
      el.score.title = s.reason;
    }
    for (const [k, eye] of el.eyes.entries()) {
      eye.button.setAttribute(
        "aria-label",
        "Inspect " +
          el.title.textContent +
          " " +
          (k ? "right" : "left") +
          " camera",
      );
      eye.message.hidden = Boolean(displayed[side].images[k]);
      eye.message.textContent =
        s.state === "unusable" ? "Unusable pair" : "No image received";
    }
  }

  function target(ctx, x, y, colour, size = 8) {
    ctx.save();
    ctx.translate(x, y);
    for (const [c, w] of [
      [colors.paper, 3.8],
      [colour, 1.6],
    ]) {
      ctx.strokeStyle = c;
      ctx.lineWidth = w;
      ctx.beginPath();
      ctx.arc(0, 0, size, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.beginPath();
      for (let i = 0; i < 4; i++) {
        ctx.moveTo(size - 3, 0);
        ctx.lineTo(size + 4, 0);
        ctx.rotate(Math.PI / 2);
      }
      ctx.stroke();
    }
    ctx.restore();
  }
  function drawEyes() {
    if (!displayed) return;
    const showAll = $("points").checked;
    for (const side of tracked) {
      const { sample, images } = displayed[side],
        colour = colors[side];
      for (const [k, { canvas, button }] of rowElements[side].eyes.entries()) {
        button.setAttribute("aria-pressed", String(side === eyeRow));
        const ctx = canvas.getContext("2d");
        ctx.setTransform(1.5, 0, 0, 1.5, 0, 0);
        ctx.clearRect(0, 0, 512, 384);
        if (!images[k]) continue;
        ctx.drawImage(images[k], 0, 0);
        // Integer optical coordinates lie at pixel centres. Canvas images
        // begin at the upper left edge of the first pixel.
        ctx.translate(0.5, 0.5);
        if (showAll) {
          ctx.beginPath();
          for (const [a, b, d] of sample.matches) {
            const x = (a - k * d) / 1000,
              y = b / 1000;
            ctx.moveTo(x + 2.2, y);
            ctx.arc(x, y, 2.2, 0, 2 * Math.PI);
          }
          ctx.strokeStyle = "#0c131bcd";
          ctx.lineWidth = 2.1;
          ctx.stroke();
          ctx.fillStyle = colour;
          ctx.fill();
        }
        if (side === eyeRow && active >= 0) {
          const [a, b, d] = sample.matches[active];
          const x = (a - k * d) / 1000,
            y = b / 1000;
          ctx.strokeStyle = "#0d151dc4";
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(512, y);
          ctx.stroke();
          ctx.setLineDash([6, 5]);
          ctx.strokeStyle = colour;
          ctx.lineWidth = 1.3;
          ctx.stroke();
          ctx.setLineDash([]);
          target(ctx, x, y, colour, 10);
        }
      }
    }
  }

  function currentPoint() {
    if (!displayed || active < 0) return null;
    return displayed[eyeRow].sample.matches[active].map((x) => x / 1000);
  }
  function inspect() {
    const point = currentPoint(),
      colour = colors[eyeRow];
    const { sample, images } = displayed[eyeRow];
    $("inspect").className = eyeRow;
    set("probeName", methods[reader(eyeRow)]);
    $("another").disabled = sample.matches.length < 2;
    $("emptyPoint").hidden = Boolean(point);
    if (!point) {
      set(
        "emptyPoint",
        frame
          ? reason(sample) + " · No stereo inliers to inspect"
          : "The first pair initializes tracking.",
      );
    }
    for (const [k, id] of ["left", "right"].entries()) {
      const ctx = $(id + "Detail").getContext("2d");
      ctx.clearRect(0, 0, 240, 176);
      if (!point) {
        set(id + "Label", dash);
        continue;
      }
      const [u, y, d] = point,
        x = u - k * d;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(
        images[k],
        x + 0.5 - 30,
        y + 0.5 - 22,
        60,
        44,
        0,
        0,
        240,
        176,
      );
      target(ctx, 120, 88, colour, 14);
      set(id + "Label", (k ? "R" : "L") + " · " + x.toFixed(2) + " px");
    }
    const cam = data.camera;
    const depth = (d) => (cam.f_px * cam.baseline_m) / (d + cam.offset_px);
    set("disparity", point ? point[2].toFixed(2) + " px" : dash);
    set(
      "shiftError",
      point && point[3] > 0
        ? Math.abs(point[2] - point[3]).toFixed(2) + " px"
        : dash,
    );
    set("measured", point ? depth(point[2]).toFixed(3) + " m" : dash);
    set(
      "rendered",
      point && point[3] > 0 ? depth(point[3]).toFixed(3) + " m" : dash,
    );
    $("baseline").disabled = !point;
    trial();
  }
  function trial() {
    const shift = Number($("baseline").value),
      cam = data.camera;
    const trialBase = cam.baseline_m * (1 + shift / 100);
    set("percent", (shift > 0 ? "+" : "") + shift.toFixed(1) + "%");
    $("reset").disabled = shift === 0;
    const point = currentPoint();
    const header = cam.f_px.toFixed(2) + " px × " + trialBase.toFixed(4) + " m";
    set(
      "formula",
      point
        ? header + " / " + point[2].toFixed(3) + " px"
        : "Select a measured match.",
    );
    set(
      "trialDepth",
      point
        ? ((trialBase * cam.f_px) / (point[2] + cam.offset_px)).toFixed(3) +
            " m"
        : dash,
    );
    $("baseline").setAttribute(
      "aria-valuetext",
      (trialBase * 1000).toFixed(1) + " millimetres",
    );
  }

  function levels() {
    const pair = scene().lenses[frame],
      sample = displayed.chosen.sample;
    for (const [k, name] of ["Left", "Right"].entries()) {
      const value = pair && pair[k].mean;
      set("level" + name, value === null ? dash : metric(value));
      $("bar" + name).style.width =
        (value === null ? 0 : (value / 255) * 100) + "%";
    }
    const explain = {
      original: "No correction triggered.",
      uniform: "The earlier normalization attenuated dark regions.",
      local:
        mode === "adaptive"
          ? "The two eyes differed by over 31 counts. Both were normalized."
          : "Both eyes received wide-area normalization.",
      clahe:
        mode === "switch"
          ? "A quality check triggered local histogram equalization."
          : "Local histogram equalization was applied.",
      detail: "A bright, low-contrast exposure triggered a 40% detail boost.",
      absent: "No stereo pair arrived. The next pair restarts tracking.",
      unusable: "The right image was white. Both readers rejected this pair.",
    };
    set("response", explain[sample.state]);
  }

  function paired(id, key, unit, precision = 1) {
    const node = $(id);
    node.replaceChildren();
    for (const side of tracked) {
      if (side === "chosen") create("small", "", node, " → ");
      create("span", side, node, metric(path(side)[key], precision));
    }
    create("small", "", node, " " + unit);
  }
  function failures() {
    return path("raw").samples.flatMap((s, i) =>
      i && (!s.accepted || !path("chosen").samples[i].accepted) ? [i] : [],
    );
  }
  function totals() {
    set("legendName", methods[mode]);
    paired("retained", "accepted", "/ " + maxFrame, 0);
    paired("median", "median_mm", "mm", 2);
    paired("tail", "p95_mm", "mm", 2);
    paired("worst", "worst_mm", "mm", 2);
    const lost = failures().length;
    $("loss").disabled = lost === 0;
    $("loss").title = lost
      ? lost + " intervals lost by at least one reader"
      : "Both readers kept every interval";
  }
  function plot() {
    if (!displayed) return;
    const el = $("plot");
    const w = el.clientWidth,
      h = el.clientHeight;
    if (w < 10 || h < 10) return;
    const scale = Math.min(2, devicePixelRatio || 1);
    el.width = Math.round(scale * w);
    el.height = Math.round(scale * h);
    const ctx = el.getContext("2d");
    ctx.scale(scale, scale);
    const left = 34,
      right = w - 14,
      top = 10,
      bottom = h - 26;
    const x = (i) => left + ((right - left) * i) / maxFrame;
    const values = tracked.map((side) =>
      path(side).samples.map((s) =>
        !s.accepted
          ? null
          : $("axis").value === "error"
            ? s.error_mm
            : s.matches.length,
      ),
    );
    const high = Math.max(1, ...values.flat().filter((v) => v !== null));
    const scaleStep = 10 ** Math.floor(Math.log10(high));
    const limit = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]
      .map((v) => v * scaleStep)
      .find((v) => v >= high);
    const y = (v) => bottom - (v / limit) * (bottom - top);
    const line = (x1, y1, x2, y2, col, weight = 1) => {
      ctx.beginPath();
      ctx.strokeStyle = col;
      ctx.lineWidth = weight;
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillStyle = colors.muted;
    ctx.textAlign = "right";
    for (const value of [0, limit / 2, limit]) {
      line(left, y(value), right, y(value), colors.grid);
      ctx.fillText(String(value), left - 6, y(value) + 3);
    }
    ctx.textAlign = "center";
    for (let i = 0; i <= maxFrame; i += w < 540 ? 10 : 5) {
      line(x(i), top, x(i), bottom, colors.grid);
      ctx.fillText((i * seconds).toFixed(0) + "s", x(i), h - 2);
    }
    for (const [column, series] of values.entries()) {
      const colour = colors[tracked[column]];
      ctx.strokeStyle = colour;
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.setLineDash(column ? [] : [5, 4]);
      ctx.beginPath();
      let restart = true;
      for (let j = 0; j < series.length; j++) {
        const v = series[j];
        if (v === null) {
          restart = true;
          continue;
        }
        if (restart) ctx.moveTo(x(j), y(v));
        else ctx.lineTo(x(j), y(v));
        restart = false;
      }
      ctx.stroke();
      ctx.setLineDash([]);
      for (let j = 1; j < series.length; j++) {
        const v = series[j];
        if (v === null) {
          line(
            x(j) - 2,
            bottom + 4 + column * 4,
            x(j) + 2,
            bottom + 4 + column * 4,
            colour,
            2.4,
          );
          continue;
        }
        if (
          j === frame ||
          (series[j - 1] === null && (series[j + 1] ?? null) === null)
        ) {
          ctx.beginPath();
          ctx.fillStyle = colour;
          ctx.arc(x(j), y(v), j === frame ? 4 : 2.1, 0, 2 * Math.PI);
          ctx.fill();
          ctx.strokeStyle = colors.paper;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }
    }
    line(x(frame), top - 3, x(frame), bottom + 9, "#f3f8ffbd");
  }

  function stop() {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    $("playIcon").setAttribute("href", "#play");
    $("toggle").setAttribute("aria-label", "Play");
  }
  function pauseAt(i) {
    stop();
    return show(i);
  }
  function cycle() {
    timer = setTimeout(
      async () => {
        if (frame >= maxFrame) {
          stop();
          return;
        }
        const current = timer;
        await show(frame + 1);
        if (current !== timer) return;
        if (frame === maxFrame) stop();
        else cycle();
      },
      (seconds * 1000) / Number($("rate").value),
    );
  }
  function toggle() {
    if (timer !== null) {
      stop();
      return;
    }
    if (frame === maxFrame) show(0);
    $("playIcon").setAttribute("href", "#pause");
    $("toggle").setAttribute("aria-label", "Pause");
    cycle();
  }
  function selectView(id) {
    view = id;
    eyeRow = "chosen";
    set("condition", titles[id]);
    $("scene").value = id;
    for (const b of $("lights").children)
      b.setAttribute("aria-pressed", String(b.dataset.scene === id));
    totals();
    pauseAt($("hold").checked ? frame : scene().focus);
  }
  $("scene").onchange = (e) => selectView(e.target.value);
  $("mode").onchange = (e) => {
    mode = e.target.value;
    eyeRow = "chosen";
    totals();
    pauseAt(frame);
  };
  $("points").onchange = drawEyes;
  $("another").onclick = () => {
    const n = displayed[eyeRow].sample.matches.length;
    if (n < 2) return;
    stop();
    active = (active + 1) % n;
    drawEyes();
    inspect();
  };
  $("baseline").oninput = trial;
  $("reset").onclick = () => {
    $("baseline").value = "0";
    trial();
  };
  $("seek").oninput = (e) => pauseAt(Number(e.target.value));
  $("back").onclick = () => pauseAt(frame - 1);
  $("forward").onclick = () => pauseAt(frame + 1);
  $("toggle").onclick = toggle;
  $("peak").onclick = () => pauseAt(scene().focus);
  $("loss").onclick = () => {
    const lost = failures();
    if (lost.length) pauseAt(lost.find((i) => i > frame) ?? lost[0]);
  };
  $("axis").onchange = plot;
  $("rate").onchange = () => {
    if (timer !== null) {
      stop();
      toggle();
    }
  };
  $("details").onclick = $("about").onclick = () => {
    stop();
    $("methods").showModal();
  };
  $("dismiss").onclick = () => $("methods").close();
  document.addEventListener("keydown", (e) => {
    if (
      !displayed ||
      $("methods").open ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.target.closest("input,select")
    )
      return;
    if (e.key === "ArrowLeft") pauseAt(frame - 1);
    else if (e.key === "ArrowRight") pauseAt(frame + 1);
    else if (e.key === " " && !e.target.closest("button")) toggle();
    else return;
    e.preventDefault();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  new ResizeObserver(plot).observe($("plot"));
  selectView(view);
})();

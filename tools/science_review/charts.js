(function () {
  "use strict";
  const M = globalThis.RoverPlotMath;
  const NS = "http://www.w3.org/2000/svg";
  const formatter = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 5 });
  const format = (x) => (Number.isFinite(x) ? formatter.format(Number(x.toPrecision(5))) : "—");

  // Same two decimals as toFixed(2) on the SVG path. Multiplication can
  // round up to an exact half (e.g. 2.675 * 100), so defer ties to toFixed.
  const decimals = Array.from({ length: 100 }, (_, i) => "." + String(i).padStart(2, "0"));
  function coordinate(value) {
    if (value >= 0 && value < 1e6) {
      const scaled = value * 100;
      const rounded = Math.round(scaled);
      if (rounded - scaled !== 0.5) return Math.floor(rounded / 100) + decimals[rounded % 100];
    }
    return value.toFixed(2);
  }
  const svg = (type, attrs, text) => {
    const el = document.createElementNS(NS, type);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text !== undefined) el.textContent = text;
    return el;
  };
  const palette = ["#67e5c3", "#f3bd67", "#9fa9ff"];
  let seq = 0;
  function tickValues(lo, hi, n) {
    const target = (hi - lo) / n;
    if (!Number.isFinite(target) || target <= 0) return [lo, hi];
    const base = 10 ** Math.floor(Math.log10(target));
    const step = ([1, 2, 2.5, 5, 10].find((k) => k * base >= target) || 10) * base;
    if (!step || !Number.isFinite(step) || Math.abs(lo / step) > 1e13) return [lo, hi];
    const first = Math.ceil(lo / step - 1e-9),
      last = Math.floor(hi / step + 1e-9);
    const a = [];
    for (let t = first; t <= Math.min(first + 24, last); t++) a.push(t * step);
    return a.length ? a : [lo, hi];
  }
  const display = (v) =>
    Math.abs(v) > 1e6 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : format(v);
  function plot(el, series, unit, options = {}) {
    const w = document.createElement("div");
    w.className = "chart";
    const header = document.createElement("div");
    header.className = "charthead";
    const names = document.createElement("div");
    names.className = "legend";
    for (const [i, s] of series.entries()) {
      const mark = document.createElement("span");
      mark.className = "swatch s" + i;
      mark.textContent = s.name;
      names.append(mark);
    }
    const reset = document.createElement("button");
    reset.type = "button";
    reset.className = "unzoom";
    reset.textContent = "Reset zoom";
    reset.hidden = true;
    header.append(names, reset);
    const stage = document.createElement("div");
    stage.className = "plotstage";
    const canvas = svg("svg", {
      role: "img",
      "aria-label": options.label || "Spectrum",
      tabindex: "0",
    });
    const cursor = document.createElement("div");
    cursor.className = "chartread";
    cursor.setAttribute("aria-live", "off");
    const help = document.createElement("div");
    help.className = "charthelp";
    help.textContent = "Drag to zoom  ·  Use ← → to inspect";
    stage.append(canvas);
    w.append(header, stage, cursor, help);
    el.replaceChildren(w);
    const uid = "plot" + ++seq;
    const xlo = Math.min(...series.map((s) => s.points[0][0]));
    const xhi = Math.max(...series.map((s) => s.points[s.points.length - 1][0]));
    const one = xlo === xhi;
    const minX = one ? xlo - Math.max(0.01, Math.abs(xlo) * 0.0001) : xlo;
    const maxX = one ? xhi + Math.max(0.01, Math.abs(xhi) * 0.0001) : xhi;
    let lo = minX,
      hi = maxX,
      clean = null,
      overview = null,
      active = series[0].points[0][0];
    let geometry,
      marker,
      drag = null,
      rectangle;
    const clamp = (a, l, r) => Math.min(r, Math.max(l, a));
    function inspect(nm) {
      if (!geometry || !marker) return;
      const { x, y, top, bottom } = geometry;
      const idx = M.nearest(series[0].points, nm);
      active = idx === -1 ? nm : series[0].points[idx][0];
      const pos = clamp(active, lo, hi);
      marker.replaceChildren(
        svg("line", {
          x1: x(pos),
          x2: x(pos),
          y1: top,
          y2: bottom,
          stroke: "#d8e5eb",
          "stroke-opacity": ".55",
          "stroke-dasharray": "2 4",
        }),
      );
      cursor.replaceChildren();
      for (const [i, s] of series.entries()) {
        const j = M.nearest(s.points, pos),
          read = document.createElement("span");
        read.className = "read s" + i;
        if (j < 0) {
          read.textContent = "Outside trace";
        } else {
          const [a, b] = s.points[j];
          read.textContent = display(a) + " nm  ·  " + display(b) + " " + unit;
          if (a >= lo && a <= hi)
            marker.append(
              svg("circle", {
                cx: x(a),
                cy: y(b),
                r: 4.3,
                fill: palette[i],
                stroke: "#112530",
                "stroke-width": 2,
              }),
            );
        }
        cursor.append(read);
      }
    }
    function draw() {
      const onPaper = el.closest(".previews") && matchMedia("print").matches;
      const width = onPaper ? 320 : Math.max(240, Math.floor(stage.getBoundingClientRect().width));
      const height = onPaper ? 160 : stage.clientHeight || 290;
      const key = width + "@" + height + ":" + lo + ":" + hi;
      if (clean === key) return;
      clean = key;
      canvas.setAttribute("viewBox", `0 0 ${width} ${height}`);
      canvas.setAttribute("width", width);
      canvas.setAttribute("height", height);
      // One unzoomed SVG per plot. Its series are fixed for the plot's
      // lifetime. Rebuild on resize and always inspect the original readings.
      if (overview?.key === key) {
        ({ geometry, marker, rectangle } = overview);
        canvas.replaceChildren(...overview.children);
        rectangle.setAttribute("width", 0);
        reset.hidden = true;
        inspect(clamp(active, lo, hi));
        return;
      }
      const left = width > 370 ? 63 : 54,
        right = width - 25,
        top = 30,
        bottom = height - 32;
      // Every occupied column retains both extrema. Filter the two possible
      // clipping neighbors when computing the exact visible range.
      const spans = series.map((s) => M.envelope(s.points, lo, hi, right - left));
      const ranges = spans.map((pts) => M.bounds(pts, lo, hi)).filter(Boolean);
      if (!ranges.length) return;
      let low = Math.min(...ranges.map((r) => r[0])),
        high = Math.max(...ranges.map((r) => r[1]));
      const gap = high === low ? Math.max(0.01, Math.abs(high) * 0.06) : (high - low) * 0.09;
      low -= gap;
      high += gap;
      if (
        !Number.isFinite(high - low) ||
        !Number.isFinite(hi - lo) ||
        !(high > low) ||
        !(hi > lo)
      ) {
        canvas.replaceChildren(
          svg("text", { x: 8, y: 40, fill: "white" }, "Scale exceeds display range"),
        );
        return;
      }
      const x = (v) => left + ((v - lo) / (hi - lo)) * (right - left);
      const y = (v) => bottom - ((v - low) / (high - low)) * (bottom - top);
      geometry = { x, y, left, right, top, bottom };
      canvas.replaceChildren();
      const defs = svg("defs", {});
      const clip = svg("clipPath", { id: uid });
      clip.append(
        svg("rect", { x: left - 1, y: top - 1, width: right - left + 2, height: bottom - top + 2 }),
      );
      const grad = svg("linearGradient", { id: uid + "shade", x1: 0, y1: 0, x2: 0, y2: 1 });
      grad.append(
        svg("stop", { offset: 0, "stop-color": palette[0], "stop-opacity": 0.23 }),
        svg("stop", { offset: 1, "stop-color": palette[0], "stop-opacity": 0.01 }),
      );
      defs.append(clip, grad);
      canvas.append(defs);
      const grid = svg("g", {
        fill: "#adc0ca",
        "font-size": 11,
        "font-family": "ui-monospace, Menlo, monospace",
      });
      grid.append(svg("text", { x: left, y: 14 }, options.axis || unit));
      for (let a of tickValues(lo, hi, Math.max(2, (right - left) / 80))) {
        grid.append(
          svg("line", {
            x1: x(a),
            x2: x(a),
            y1: top,
            y2: bottom,
            stroke: "#29414c",
            "stroke-dasharray": "3 5",
          }),
        );
        grid.append(svg("text", { x: x(a), y: bottom + 21, "text-anchor": "middle" }, display(a)));
      }
      for (let v of tickValues(low, high, Math.max(3, (bottom - top) / 44))) {
        grid.append(
          svg("line", {
            x1: left,
            x2: right,
            y1: y(v),
            y2: y(v),
            stroke: v === 0 ? "#69858d" : "#29414c",
          }),
        );
        grid.append(svg("text", { x: left - 10, y: y(v) + 4, "text-anchor": "end" }, display(v)));
      }
      grid.append(svg("text", { x: right, y: 14, "text-anchor": "end" }, "Wavelength (nm)"));
      canvas.append(grid);
      const layer = svg("g", { "clip-path": "url(#" + uid + ")" });
      for (const [i, pts] of spans.entries()) {
        if (!pts.length) continue;
        let line = "";
        for (let j = 0; j < pts.length; j++) {
          const point = pts[j];
          line += (j ? "L" : "M") + coordinate(x(point[0])) + " " + coordinate(y(point[1]));
        }
        if (i === 0 && pts.length > 1) {
          layer.append(
            svg("path", {
              d:
                line +
                "L" +
                x(pts[pts.length - 1][0]) +
                " " +
                bottom +
                "L" +
                x(pts[0][0]) +
                " " +
                bottom +
                "Z",
              fill: `url(#${uid}shade)`,
            }),
          );
        }
        if (pts.length === 1)
          layer.append(
            svg("circle", { cx: x(pts[0][0]), cy: y(pts[0][1]), r: 4, fill: palette[i] }),
          );
        else
          layer.append(
            svg("path", {
              d: line,
              stroke: palette[i],
              fill: "none",
              "stroke-width": i === 0 ? 2.25 : 1.75,
              "stroke-linejoin": "round",
              "stroke-dasharray": i === 1 ? "6 4" : "none",
            }),
          );
      }
      marker = svg("g", {});
      layer.append(marker);
      canvas.append(layer);
      rectangle = svg("rect", {
        x: 0,
        y: top,
        width: 0,
        height: bottom - top,
        fill: "#f3bd67",
        "fill-opacity": 0.23,
      });
      canvas.append(rectangle);
      reset.hidden = lo === minX && hi === maxX;
      if (reset.hidden)
        overview = { key, geometry, marker, rectangle, children: [...canvas.children] };
      inspect(clamp(active, lo, hi));
    }
    function eventX(e) {
      return clamp(e.clientX - canvas.getBoundingClientRect().left, geometry.left, geometry.right);
    }
    function nmAt(px) {
      return lo + ((px - geometry.left) / (geometry.right - geometry.left)) * (hi - lo);
    }
    canvas.onpointerdown = (e) => {
      if (!geometry || e.button !== 0) return;
      drag = eventX(e);
      canvas.setPointerCapture(e.pointerId);
      inspect(nmAt(drag));
    };
    canvas.onpointermove = (e) => {
      if (!geometry) return;
      let px = eventX(e);
      inspect(nmAt(px));
      if (drag !== null) {
        rectangle.setAttribute("x", Math.min(px, drag));
        rectangle.setAttribute("width", Math.abs(px - drag));
      }
    };
    canvas.onpointerup = (e) => {
      if (drag === null) return;
      const px = eventX(e),
        a = nmAt(Math.min(px, drag)),
        b = nmAt(Math.max(px, drag));
      if (Math.abs(px - drag) > 12 && b > a && series.some((s) => M.bounds(s.points, a, b))) {
        lo = a;
        hi = b;
        draw();
      }
      drag = null;
      rectangle.setAttribute("width", 0);
    };
    canvas.onpointercancel = () => {
      drag = null;
      rectangle?.setAttribute("width", 0);
    };
    reset.onclick = () => {
      lo = minX;
      hi = maxX;
      draw();
    };
    canvas.ondblclick = reset.onclick;
    canvas.onkeydown = (e) => {
      if (e.key === "Escape") {
        reset.onclick();
        return;
      }
      if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) return;
      const pts = series[0].points,
        step = e.shiftKey ? 10 : 1,
        idx = M.nearest(pts, active);
      const next =
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? pts.length - 1
            : idx + (e.key === "ArrowRight" ? step : -step);
      e.preventDefault();
      inspect(clamp(pts[clamp(next, 0, pts.length - 1)][0], lo, hi));
    };
    const pts = series[0].points;
    active = pts[Math.floor(pts.length * (options.initial ?? 0.43))][0];
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(stage);
    const media = matchMedia("print");
    media.addEventListener("change", draw);
    return () => {
      observer.disconnect();
      media.removeEventListener("change", draw);
    };
  }
  globalThis.RoverCharts = { plot };
})();

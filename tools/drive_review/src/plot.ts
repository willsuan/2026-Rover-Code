import { atContact, clamp, el, events, num, sampleMs, tick } from "./model";
import type { Run } from "./model";
export type Plot = "motion" | "demand" | "force" | "rest" | "effort";
type Series = { label: string; v: number[]; color: string; step?: boolean };
const mint = "#81d8cf",
  amber = "#f4bd62",
  coral = "#ff8465";
const stepTicks = 10;

function describe(r: Run, mode: Plot) {
  const lines: Series[] = [];
  let units = "m/s",
    dp = 2,
    top = 1,
    base = -0.25,
    d = sampleMs;
  const has = (v: number[]) => v.filter((x) => Number.isFinite(x));
  switch (mode) {
    case "motion":
      lines.push(
        {
          label: "Requested",
          v: r.requests.map((q) => (q[0] + q[1]) / 2),
          color: amber,
          step: true,
        },
        { label: "Forward", v: r.motion.map((q) => q[0]), color: mint },
      );
      break;
    case "demand":
      lines.push(
        {
          label: "Left",
          v: r.requests.map((q) => q[2]),
          color: amber,
          step: true,
        },
        {
          label: "Right",
          v: r.requests.map((q) => q[3]),
          color: mint,
          step: true,
        },
      );
      base = -1;
      break;
    case "force": {
      units = "N";
      dp = 1;
      base = 0;
      top = Math.max(20, Math.ceil(r.contact.peak_n / 20) * 20);
      d = 2;
      const force = Array(r.duration / 2 + 1).fill(0);
      for (const item of r.impacts) force[item.ms / 2] = item.n;
      lines.push({ label: "Non-tire", v: force, step: true, color: coral });
      break;
    }
    case "effort": {
      units = "N·m";
      dp = 1;
      top = Math.max(1, Math.ceil(Math.max(...r.torque.flat().map(Math.abs))));
      base = -top;
      for (let i = 0; i < 2; i++) {
        lines.push({
          label: i === 0 ? "Left peak" : "Right peak",
          color: i === 0 ? amber : mint,
          v: r.torque.map((a) =>
            a
              .slice(i * 3, i * 3 + 3)
              .reduce((x, y) => (Math.abs(y) > Math.abs(x) ? y : x)),
          ),
        });
      }
      break;
    }
    case "rest": {
      units = "mm/s";
      dp = 1;
      top = 100;
      base = 0;
      lines.push(
        {
          label: "Body",
          v: r.motion.map((q) => Math.hypot(q[0], q[1]) * 1000),
          color: mint,
        },
        { label: "Limit", v: r.motion.map(() => 25), color: amber },
      );
      break;
    }
  }
  for (const line of lines) {
    if (has(line.v).length !== line.v.length) throw Error("Non-finite series");
    if (mode !== "rest" && Math.min(...line.v) < base)
      base = Math.floor(Math.min(...line.v) * 4) / 4;
  }
  return { lines, units, dp, d, top, base };
}
export class Plotter {
  private canvas = el<HTMLCanvasElement>("curves");
  private scrub = el<HTMLInputElement>("scrub");
  private cursor = el("cursor");
  private key = el("chart-key");
  private labels: HTMLElement[] = [];
  private mode: Plot = "motion";
  private spec!: ReturnType<typeof describe>;
  private run!: Run;
  private time = 0;
  private width = 1;
  private start = 0;
  private end = 8200;

  refresh(run: Run, mode: Plot) {
    this.mode = mode;
    this.run = run;
    this.start = mode === "rest" ? run.duration - 1000 : 0;
    this.end = run.duration;
    this.scrub.min = String(this.start);
    this.scrub.max = String(this.end);
    this.spec = describe(run, mode);
    this.key.replaceChildren();
    this.labels = this.spec.lines.map((s) => {
      const label = document.createElement("span"),
        color = document.createElement("i"),
        value = document.createElement("b");
      color.style.backgroundColor = s.color;
      label.append(color, document.createTextNode(s.label), value);
      this.key.append(label);
      return value;
    });
    this.canvas.setAttribute(
      "aria-label",
      mode === "rest"
        ? "Final second of body speed, clipped at 100 millimetres per second"
        : mode === "force"
          ? "Non-tire impacts above 1 newton, 2 millisecond solves"
          : mode === "effort"
            ? "Signed torque of the largest absolute wheel effort on each side"
            : mode === "demand"
              ? "Filtered side speeds after motor lag"
              : "Mean requested speed and measured forward speed",
    );
    this.redraw();
  }
  draw(ms: number) {
    this.time = ms;
    const x = clamp((ms - this.start) / (this.end - this.start), 0, 1);
    this.cursor.style.transform = `translateX(${(x * this.width).toFixed(2)}px)`;
    this.cursor.hidden = ms < this.start;
    this.scrub.value = String(ms);
    this.scrub.setAttribute(
      "aria-valuetext",
      (ms / 1000).toFixed(3) + " seconds",
    );
    const { d, dp } = this.spec;
    const i = Math.floor(ms / d);
    for (const [j, s] of this.spec.lines.entries()) {
      const b = this.labels[j];
      const v = s.v[i];
      const n = this.mode === "force" ? (atContact(this.run, ms)?.n ?? 0) : v;
      b.textContent = n === undefined ? "—" : num(n, dp);
    }
  }
  redraw() {
    if (!this.run) return;
    const c = this.canvas;
    const scale = Math.min(devicePixelRatio || 1, 2);
    const h = c.clientHeight,
      w = c.clientWidth;
    if (w < 100 || h < 40) return;
    c.width = Math.round(w * scale);
    c.height = Math.round(h * scale);
    const k = c.getContext("2d")!;
    k.scale(scale, scale);
    const { top, base, d, lines, units } = this.spec;
    const bottom = h - 21;
    const height = bottom - 11;
    const left = w < 540 ? 44 : 55;
    const right = w < 540 ? 8 : 15;
    const box = el("chart");
    box.style.setProperty("--left", left + "px");
    box.style.setProperty("--right", right + "px");
    this.cursor.style.left = left + "px";
    const width = (this.width = w - left - right);
    const px = (ms: number) =>
      left + ((ms - this.start) / (this.end - this.start)) * width;
    const py = (v: number) => 11 + ((top - v) / (top - base)) * height;
    k.font = '10.5px "SF Mono", Menlo, Consolas, monospace';
    k.textBaseline = "middle";
    function segment(
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      style: string,
    ) {
      k.beginPath();
      k.moveTo(x0, y0);
      k.lineTo(x1, y1);
      k.lineWidth = 1;
      k.strokeStyle = style;
      k.stroke();
    }
    k.textAlign = "right";
    k.fillStyle = "#a0afb6";
    let ticks = [base, base + (top - base) * 0.5, top];
    if (this.mode === "motion" && base === -0.25) ticks = [-0.25, 0, 0.5, 1];
    if (this.mode === "rest") ticks = [0, 25, 50, 100];
    if (height < 80 && ticks.length > 3) ticks.splice(0, 1);
    for (const v of ticks) {
      segment(left, py(v), w - right, py(v), v === 0 ? "#4b5961" : "#303940");
      k.fillText(String(+v.toFixed(2)), left - 11, py(v));
    }
    k.font = '10px "SF Mono", Menlo, Consolas, monospace';
    k.fillText(units, left - 18, h - 6);
    if (this.mode === "rest") {
      k.fillStyle = "#85d5cb13";
      const x = px(this.run.endpoint.startLastWindowMs);
      k.fillRect(x, 11, w - right - x, height);
    }
    const step =
      this.mode === "rest"
        ? 1000 / (w < 600 ? 5 : stepTicks)
        : w < 650
          ? 2000
          : 1000;
    for (let t = this.start; t <= this.end; t += step) {
      const x = px(t);
      segment(x, 10, x, bottom, "#313a41");
      k.textAlign = "center";
      k.fillStyle = "#a5b0b8";
      k.fillText(`${+(t / 1000).toFixed(1)}s`, x, h - 6);
    }
    for (const tag of events(this.run)) {
      if (tag.ms < this.start) continue;
      const x = px(tag.ms);
      const color =
        tag.kind === "contact" ? coral : tag.kind === "goal" ? mint : "#929da6";
      k.setLineDash([3, 4]);
      segment(x, 10, x, bottom, color + "98");
      k.setLineDash([]);
      k.save();
      k.translate(x, 10);
      k.rotate(Math.PI / 4);
      k.fillStyle = color;
      k.fillRect(-3, -3, 6, 6);
      k.restore();
    }
    k.save();
    k.beginPath();
    k.rect(left, 9, width, height + 4);
    k.clip();
    for (const line of lines) {
      k.beginPath();
      for (let i = this.start / d; i < line.v.length; i++) {
        const x = px(i * d),
          y = py(line.v[i]);
        if (i === this.start / d) k.moveTo(x, y);
        else {
          if (line.step) k.lineTo(x, py(line.v[i - 1]));
          k.lineTo(x, y);
        }
      }
      k.strokeStyle = line.color;
      k.lineWidth = 1.8;
      k.lineJoin = "round";
      k.stroke();
    }
    k.restore();
    this.draw(this.time);
  }
}
export function nextTick(ms: number, sign: number, duration: number) {
  return clamp(
    (sign > 0 ? tick(ms) + 1 : Math.ceil(ms / sampleMs) - 1) * sampleMs,
    0,
    duration,
  );
}

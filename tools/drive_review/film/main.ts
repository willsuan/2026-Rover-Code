import { clamp, Media, read } from "./data";
import type { Reel } from "./data";
import { badge, Lens, W, H } from "./frame";
import { ValleyView } from "./valley";
import { Manipulation } from "./arm";
import { RangeView } from "./road";
import { Forecast } from "./forecast";

const select = <T extends HTMLElement = HTMLElement>(q: string) =>
  document.querySelector<T>(q)!;
const canvas = select<HTMLCanvasElement>("canvas");
const status = select("#load");
const bar = select("#bar");
const time = select("#time");
const seek = select<HTMLInputElement>("#scrub");
const play = select<HTMLButtonElement>("#play");
const start = select("#start");
const nav = select("nav");
const dialog = select<HTMLDialogElement>("dialog");
const query = new URLSearchParams(location.search);
const width =
  Number(query.get("width")) ||
  Math.min(
    1920,
    Math.max(960, Math.ceil((innerWidth * devicePixelRatio) / 16) * 16),
  );
const high = query.has("export");
const fps = 30;

export interface Shot {
  name: string;
  subject: string;
  length: number;
  rate: (t: number) => string;
  draw: (t: number, u: number) => void;
}
function scenes(
  d: Reel,
  media: Media,
  lens: Lens,
  c: CanvasRenderingContext2D,
): Shot[] {
  const field = new RangeView(lens, media, d);
  const arm = new Manipulation(lens, media, d);
  const map = d.map ? new ValleyView(lens, media, d.map) : null;
  const mapping: Shot[] = map
    ? [
        {
          name: "Terrain",
          subject: "01   /   Mapping",
          length: map.duration + 3000,
          rate: (t) => (t < map.duration ? "2×" : "Paused"),
          draw: (t) => map.reconstruct(c, t),
        },
        {
          name: "Prediction",
          subject: "01   /   Mapping",
          length: 8200,
          rate: () => "Still",
          draw: (t) => map.withhold(c, t),
        },
      ]
    : [];
  const clearance = map ? "02   /   Clearance" : "01   /   Clearance";
  const handling = map ? "03   /   Manipulation" : "02   /   Manipulation";
  const move = arm.rig.end - arm.rig.start;
  const forecast = d.arrival.survey.envelope
    ? new Forecast(lens, d.arrival)
    : null;
  const search: Shot[] = d.arrival.survey.pool?.searched
    ? [
        {
          name: "Search",
          subject: clearance,
          length: 6100,
          rate: () => "Still",
          draw: (t) => field.search(c, t),
        },
      ]
    : [];
  if (forecast)
    search.push({
      name: "Straddle",
      subject: clearance,
      length: 6600,
      rate: () => "Forecast",
      draw: (t) => forecast.draw(c, t),
    });
  return [
    {
      name: "Introduction",
      subject: "Autonomy",
      length: 4400,
      rate: () => "Still",
      draw: (_, u) => field.opening(c, u),
    },
    ...mapping,
    {
      name: "Contact",
      subject: clearance,
      length: 5700,
      rate: (t) => (t < 2700 ? "1×" : "Paused"),
      draw: (t) => field.contact(c, t),
    },
    {
      name: "Hold",
      subject: clearance,
      length: 4700,
      rate: () => "Still",
      draw: (_, u) => field.survey(c, u),
    },
    ...search,
    {
      name: "Detour",
      subject: clearance,
      length: 10800,
      rate: (t) => (t < 8200 ? "1×" : "Paused"),
      draw: (t) => field.arrival(c, t),
    },
    {
      name: "Grip points",
      subject: handling,
      length: 5000,
      rate: () => "Still",
      draw: (_, u) => arm.identify(c, u),
    },
    {
      name: "Stability",
      subject: handling,
      length: 7700,
      rate: () => "Still",
      draw: (t) => arm.stability(c, t),
    },
    {
      name: "Lift",
      subject: handling,
      length: Math.ceil(move / 100) * 100 + 2600,
      rate: (t) => (t < move ? "1×" : "Paused"),
      draw: (t) => arm.transfer(c, t),
    },
    {
      name: "Refusal",
      subject: handling,
      length: 3900,
      rate: () => "Still",
      draw: () => arm.hold(c),
    },
  ];
}

function format(t: number) {
  const min = Math.floor(t / 60000),
    sec = Math.floor(t / 1000) % 60;
  return min + ":" + sec.toString().padStart(2, "0");
}
async function main() {
  if (
    ![640, 960, 1280, 1600, 1920, 2560, 3840].includes(width) &&
    (width % 16 || width < 640 || width > 1920)
  )
    throw Error("Unsupported output resolution");
  const packed = select("#bundle");
  const data = await read(packed.textContent!.trim());
  packed.remove();
  const media = new Media();
  await media.prepare(data);
  canvas.width = width;
  canvas.height = (width * 9) / 16;
  const lens = new Lens(width, high);
  const c = canvas.getContext("2d", { alpha: false })!;
  c.scale(width / W, width / W);
  const shots = scenes(data, media, lens, c);
  let duration = 0;
  const timeline = shots.map((s, i) => {
    const b = document.createElement("button");
    const t = duration;
    duration += s.length;
    const n = document.createElement("span");
    n.textContent = String(i + 1).padStart(2, "0");
    b.append(n, s.name);
    nav.append(b);
    b.onclick = () => {
      pause();
      show(t);
    };
    return { button: b, shot: s, at: t };
  });
  const manifest = timeline.map(({ shot, at }) => ({
    name: shot.name,
    at,
    length: shot.length,
  }));
  let cursor = 0,
    playing = false,
    startedAt = 0,
    previous = -1,
    request = 0;
  seek.max = String(duration);
  function show(ms: number) {
    if (!Number.isFinite(ms)) throw Error("Expected a timestamp");
    cursor = clamp(ms, 0, duration);
    let i = timeline.length - 1;
    while (i > 0 && timeline[i].at > cursor) i--;
    const s = timeline[i],
      t = cursor - s.at;
    if (i !== previous) {
      for (const [k, u] of timeline.entries())
        if (i === k) u.button.setAttribute("aria-current", "true");
        else u.button.removeAttribute("aria-current");
      previous = i;
      canvas.setAttribute(
        "aria-label",
        "Simulated rover. " + s.shot.name + ". Space plays or pauses.",
      );
      if (!high)
        nav.scrollLeft = clamp(
          s.button.offsetLeft - nav.offsetLeft - nav.clientWidth * 0.4,
          0,
          nav.scrollWidth,
        );
    }
    c.save();
    c.fillStyle = "#0c1318";
    c.fillRect(0, 0, W, H);
    s.shot.draw(t, t / s.shot.length);
    badge(c, s.shot.subject, data.month, s.shot.rate(t));
    c.restore();
    time.textContent = format(cursor) + " / " + format(duration);
    seek.value = String(Math.round(cursor));
    seek.setAttribute("aria-valuetext", s.shot.name + " " + format(cursor));
    if (cursor !== 0) start.hidden = true;
    return {
      name: s.shot.name,
      source: s.shot.rate(t),
      time: cursor,
      local: t,
    };
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(request);
    play.setAttribute("aria-label", "Play");
    select("#playicon").setAttribute("d", "M7 5 19 12 7 19z");
  }
  function loop() {
    if (!playing) return;
    show(performance.now() - startedAt);
    if (cursor >= duration) pause();
    else request = requestAnimationFrame(loop);
  }
  function toggle() {
    if (playing) {
      pause();
      return;
    }
    if (cursor >= duration) show(0);
    start.hidden = true;
    playing = true;
    play.setAttribute("aria-label", "Pause");
    select("#playicon").setAttribute("d", "M7 5h3v14H7zm7 0h3v14h-3z");
    startedAt = performance.now() - cursor;
    request = requestAnimationFrame(loop);
  }
  function step(n: number) {
    pause();
    show(((Math.round((cursor * fps) / 1000) + n) * 1000) / fps);
  }
  async function full() {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await select("main").requestFullscreen();
  }
  canvas.onclick = play.onclick = start.onclick = toggle;
  seek.oninput = () => {
    pause();
    show(Number(seek.value));
  };
  select("#back").onclick = () => step(-1);
  select("#forward").onclick = () => step(1);
  select("#full").hidden = !document.fullscreenEnabled;
  select("#full").onclick = full;
  select("#about").onclick = () => {
    pause();
    dialog.showModal();
  };
  select("#scope").textContent =
    "These clips show selected development cases from simulations in " +
    data.month +
    ". They do not establish performance on the physical rover.";
  select("#mapping").hidden = !data.map;
  select("#sources").textContent = Object.entries(data.sources)
    .map(([k, v]) => k + "  " + v)
    .join("\n");
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  document.addEventListener("keydown", (e) => {
    if (dialog.open || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === " ") {
      if (
        e.target instanceof HTMLButtonElement &&
        e.target !== play &&
        e.target !== start
      )
        return;
      if (!e.repeat) toggle();
    } else if (e.key === "ArrowRight" || e.key === "ArrowLeft")
      step((e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? fps : 1));
    else if (e.key === "Home") {
      pause();
      show(0);
    } else if (e.key === "End") {
      pause();
      show(duration);
    } else if (e.key.toLowerCase() === "f" && document.fullscreenEnabled)
      void full();
    else return;
    e.preventDefault();
  });
  show(0);
  Object.assign(window, {
    reel: {
      duration,
      timeline: manifest,
      fps,
      inputs: data.sources,
      show(t: number) {
        pause();
        return show(t);
      },
    },
  });
  status.hidden = true;
  bar.hidden = high;
  start.hidden = high;
}
main().catch((e) => {
  status.textContent =
    "Cannot open this 3D replay. Enable WebGL 2 in a current browser. " +
    String(e);
  console.error(e);
});

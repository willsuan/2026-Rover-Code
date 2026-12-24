import {
  cards,
  check,
  clamp,
  el,
  events,
  label,
  linkName,
  num,
  sec,
  tick,
  verdict,
} from "./model";
import type { Panel, Run, Course, View } from "./model";
import { Studio } from "./stage";
import type { Renderer } from "./stage";
import { Plan } from "./plan";
import { nextTick, Plotter } from "./plot";
import type { Plot } from "./plot";
import { alternative, delta } from "./compare";
import { about, evidence } from "./evidence";

function icon(id: string, ref: string) {
  el(id)
    .querySelector("use")!
    .setAttribute("href", "#" + ref);
}
function press(node: HTMLElement, state: boolean) {
  node.setAttribute("aria-pressed", String(state));
}
function button(title: string, handler: () => void) {
  const node = document.createElement("button");
  node.textContent = title;
  node.onclick = handler;
  return node;
}
function number(k: number) {
  return String(k + 1).padStart(2, "0");
}
function select(id: string) {
  return el<HTMLSelectElement>(id);
}
function wheelBars() {
  const numbers: HTMLElement[] = [],
    bars: HTMLElement[] = [];
  for (const [i, name] of ["Front", "Middle", "Rear"].entries()) {
    const line = document.createElement("div");
    line.className = "wheel-row";
    function create(k: number) {
      const value = (numbers[k] = document.createElement("span"));
      const track = document.createElement("div"),
        bar = (bars[k] = document.createElement("div"));
      value.setAttribute(
        "aria-label",
        name + (k >= 3 ? " right" : " left") + " normal force",
      );
      track.className = "track";
      bar.className = "bar";
      track.append(bar);
      return { value, track };
    }
    const left = create(i),
      right = create(i + 3);
    const text = document.createElement("span");
    text.className = "position";
    text.textContent = name;
    line.append(left.value, left.track, text, right.track, right.value);
    el("wheels").append(line);
  }
  return (row: number[], limit: number) => {
    for (let i = 0; i < 6; i++) {
      numbers[i].textContent = row[i].toFixed(0);
      bars[i].style.transform = "scaleX(" + clamp(row[i] / limit, 0, 1) + ")";
      bars[i].dataset.low = String(row[i] < 1);
    }
  };
}

async function unpack() {
  const raw = el("recording").textContent!.trim();
  const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
  const reader = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  return check(await new Response(reader).json());
}

function mount(data: Panel) {
  const plot = new Plotter(),
    bars = wheelBars();
  let course: Course, run: Run;
  let currentCase = 0,
    selected = 0,
    time = 0,
    playing = false,
    raf = 0,
    last = 0;
  let maxForce = 140,
    displayed = -1,
    mode: Plot = "motion";
  const desk = el("desk");
  const tags = el("tabs"),
    display = el("caption"),
    play = el<HTMLButtonElement>("play-toggle");
  const views = [
    ...document.querySelectorAll<HTMLButtonElement>("#views button"),
  ];
  const scrub = el<HTMLInputElement>("scrub");
  const canvas = el<HTMLCanvasElement>("world");
  const chooser = select("run");
  const panel = el<HTMLDialogElement>("dialog");
  const updateView = (name: View) => {
    el("floor-note").textContent =
      name === "link"
        ? "Near tire faded"
        : el("exact").getAttribute("aria-pressed") === "true"
          ? "Solver geometry"
          : "0.25 m grid";
    for (const b of views) press(b, b.dataset.view === name);
  };
  let stage: Renderer;
  let plan = false,
    compare = false;
  const fallback = (node: HTMLCanvasElement) => {
    plan = true;
    el("views").hidden = true;
    el("fallback").hidden = false;
    el("reset-view").hidden = true;
    el("exact").hidden = true;
    el("floor-note").textContent = "0.25 m grid";
    return new Plan(node);
  };
  const gl = canvas.getContext("webgl2", {
    antialias: true,
    alpha: false,
    powerPreference: "high-performance",
  });
  if (gl) {
    stage = new Studio(canvas, gl, () => updateView("orbit"));
  } else stage = fallback(canvas);
  let scheduled = 0;
  function resize() {
    if (scheduled) return;
    scheduled = requestAnimationFrame(() => {
      scheduled = 0;
      stage.resize();
      plot.redraw();
    });
  }
  canvas.addEventListener(
    "webglcontextlost",
    (e) => {
      e.preventDefault();
      stop();
      const other = canvas.cloneNode(false) as HTMLCanvasElement;
      canvas.replaceWith(other);
      stage.destroy();
      stage = fallback(other);
      stage.load(course, run);
      stage.layers(el("paths").getAttribute("aria-pressed") === "true");
      if (compare) stage.compare(alternative(course, run));
      stage.frame(time);
      resize();
    },
    { once: true },
  );
  function camera(v: View) {
    updateView(v);
    stage.preset(v);
  }
  for (const b of views) b.onclick = () => camera(b.dataset.view as View);
  el("reset-view").onclick = () => camera("orbit");
  function toggle(id: string, fn: (active: boolean) => void) {
    const b = el(id);
    b.onclick = () => {
      const on = b.getAttribute("aria-pressed") !== "true";
      press(b, on);
      fn(on);
    };
  }
  function applyCompare() {
    const rival = alternative(course, run);
    stage.compare(compare ? rival : null);
    el("alternative").hidden = !compare;
    el("other").textContent = label[rival.id];
    updateDelta(tick(time));
  }
  function updateDelta(i: number) {
    if (!compare) return;
    const { mm, degrees } = delta(run, alternative(course, run), i);
    el("delta").textContent =
      num(mm, 1) + " mm apart · " + num(degrees, 1) + "°";
  }
  toggle("compare", (on) => {
    compare = on;
    applyCompare();
  });
  toggle("paths", (on) => {
    stage.layers(on);
    el("route-key").hidden = !on;
  });
  toggle("exact", (on) => {
    stage.exact(on);
    if (el("floor-note").textContent !== "Near tire faded")
      el("floor-note").textContent = on ? "Solver geometry" : "0.25 m grid";
  });
  toggle("focus", (on) => {
    desk.classList.toggle("wide", on);
    resize();
  });

  function paint(ms: number) {
    time = clamp(Math.round(ms * 0.5) * 2, 0, run.duration);
    stage.frame(time);
    plot.draw(time);
    el("clock").textContent = sec(time);
    el<HTMLButtonElement>("prev").disabled = time === 0;
    el<HTMLButtonElement>("next").disabled = time === run.duration;
    const i = tick(time),
      contact = run.impacts[0];
    display.hidden = !contact || time < contact.ms;
    if (i === displayed) return;
    displayed = i;
    updateDelta(i);
    const [v, dy, , angle, travel] = run.motion[i];
    el("sample").textContent = sec(i * 20) + " s";
    el("speed").textContent = num(v, 3);
    el("lateral").textContent = num(dy, 3);
    el("travel").textContent = num(travel, 2) + " m";
    el("tilt").textContent = num((angle * 180) / Math.PI, 1) + "°";
    bars(run.loads[i], maxForce);
  }
  function changeMode(next: Plot) {
    mode = next;
    select("plot").value = next;
    plot.refresh(run, next);
  }
  function seek(ms: number) {
    if (mode === "rest" && ms < run.duration - 1000) changeMode("motion");
    paint(ms);
  }
  function stop() {
    playing = false;
    cancelAnimationFrame(raf);
    raf = 0;
    icon("play-toggle", "play");
    play.setAttribute("aria-label", "Play");
  }
  function go(ms: number) {
    stop();
    seek(ms);
  }
  function togglePlay() {
    if (playing) {
      stop();
      return;
    }
    if (time === run.duration) seek(mode === "rest" ? run.duration - 1000 : 0);
    let elapsed = time;
    playing = true;
    last = performance.now();
    icon("play-toggle", "pause");
    play.setAttribute("aria-label", "Pause");
    function animate(now: number) {
      if (!playing) return;
      elapsed += Math.max(0, now - last) * Number(select("rate").value);
      last = now;
      paint(elapsed);
      if (time >= run.duration) stop();
      else raf = requestAnimationFrame(animate);
    }
    raf = requestAnimationFrame(animate);
  }
  function branch(which: number) {
    stop();
    selected = which;
    run = course.runs[which];
    displayed = -1;
    chooser.selectedIndex = selected;
    for (const [j, b] of [...el("two").children].entries())
      press(b as HTMLElement, j === selected);
    const outcome = verdict(run);
    el("verdict").dataset.tone = outcome.tone;
    el("result").textContent = outcome.name;
    icon(
      "verdict",
      outcome.tone === "good"
        ? "ok"
        : outcome.tone === "warn"
          ? "aim"
          : "alert",
    );
    el("explanation").textContent = cards[course.index].notes[run.id]!;
    const first = run.impacts[0];
    display.textContent = first
      ? "First contact · " + linkName(first.part) + " · " + sec(first.ms) + " s"
      : "";
    const jumps = events(run).map((e) => {
      const b = button(e.title, () => go(e.ms));
      b.title = e.title + " at " + sec(e.ms) + " s";
      b.dataset.kind = e.kind;
      return b;
    });
    el("jumps").replaceChildren(...jumps);
    stage.load(course, run);
    applyCompare();
    changeMode(mode);
    paint(time);
    resize();
  }
  function choose(i: number) {
    currentCase = i;
    course = data.courses[i];
    select("case").selectedIndex = i;
    for (const [j, b] of [...tags.children].entries())
      press(b as HTMLElement, i === j);
    const c = cards[course.index];
    el("course").textContent =
      course.part +
      " / " +
      String(course.index).padStart(3, "0") +
      (course.post
        ? "   ·   Post " + course.post.marker_id
        : "   ·   Approach");
    el("title").textContent = c.title;
    const two = course.runs.length === 2;
    el("many").hidden = two;
    el("two").hidden = !two;
    el("two").replaceChildren(
      ...(two
        ? course.runs.map((r, j) => button(label[r.id], () => branch(j)))
        : []),
    );
    chooser.replaceChildren(
      ...course.runs.map((r) => new Option(label[r.id], r.id)),
    );
    maxForce =
      Math.ceil(
        Math.max(...course.runs.map((r) => Math.max(...r.loads.flat()))) / 20,
      ) * 20;
    const sphere = course.fixture.parts.some((g) => g.kind === "sphere");
    el("load-note").textContent =
      "0–" +
      maxForce +
      " N per wheel · " +
      (sphere ? "Sphere" : "Cylinder") +
      " model";
    time = c.at;
    mode =
      course.index === 134 ? "rest" : course.index === 43 ? "force" : "motion";
    branch(0);
    if (!plan) {
      camera(course.index === 43 ? "link" : "orbit");
    }
  }
  for (const [i, c] of data.courses.entries()) {
    const title = cards[c.index].title;
    const b = button(title, () => choose(i));
    const count = document.createElement("span");
    count.textContent = number(i);
    b.prepend(count);
    tags.append(b);
    select("case").add(new Option(number(i) + "  " + title, String(i)));
  }
  select("case").onchange = () => choose(select("case").selectedIndex);
  chooser.onchange = () => branch(chooser.selectedIndex);
  select("plot").onchange = () => {
    stop();
    const k = select("plot").value as Plot;
    changeMode(k);
    if (k === "rest" && time < run.duration - 1000) paint(run.duration - 1000);
  };
  el("inspect").onclick = () => {
    stop();
    evidence(course, run, go);
  };
  el("about").onclick = () => {
    stop();
    about(data, course);
  };
  play.onclick = togglePlay;
  el("prev").onclick = () => go(nextTick(time, -1, run.duration));
  el("next").onclick = () => go(nextTick(time, 1, run.duration));
  scrub.oninput = () => go(Number(scrub.value));
  scrub.onpointerdown = stop;
  document.addEventListener("keydown", (e) => {
    if (
      panel.open ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.target instanceof HTMLSelectElement
    )
      return;
    if (e.code === "Space" && !(e.target instanceof HTMLButtonElement))
      togglePlay();
    else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      const sign = e.key === "ArrowLeft" ? -1 : 1;
      go(e.shiftKey ? time + 2 * sign : nextTick(time, sign, run.duration));
    } else if (e.key === "Home") go(0);
    else if (e.key === "End") go(run.duration);
    else if (e.key === "Escape" && desk.classList.contains("wide"))
      el("focus").click();
    else if (e.key.toLowerCase() === "e") el("inspect").click();
    else if (/^[1-4]$/.test(e.key) && Number(e.key) !== currentCase + 1)
      choose(Number(e.key) - 1);
    else return;
    e.preventDefault();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  window.addEventListener("pagehide", stop);
  const observer = new ResizeObserver(resize);
  observer.observe(el("chart"));
  observer.observe(el("stage"));
  desk.hidden = false;
  stage.resize();
  choose(0);
  el("startup").hidden = true;
}
unpack()
  .then(mount)
  .catch((e) => {
    el("desk").hidden = true;
    el("startup").hidden = false;
    el("startup").textContent =
      "Unable to open this replay. Verify the local bundle and use a current browser.";
    console.error(e);
  });

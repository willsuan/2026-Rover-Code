import {
  load,
  keys,
  names,
  policies,
  run,
  distance,
  stamp,
  time,
  event,
  turn,
} from "./model";
import type { Policy, Angle, Task } from "./model";
import { Stage } from "./bench";
import { beneath, evidence } from "./plots";
import { film } from "./cut";
import { Lens, W, H, tag, badge, paper, text, gold } from "../frame";
import { clamp } from "../data";

const get = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id)! as T;
const button = (id: string) => get<HTMLButtonElement>(id);
const select = (id: string) => get<HTMLSelectElement>(id);
function press(el: HTMLElement, v: boolean) {
  el.setAttribute("aria-pressed", String(v));
}
function set(el: HTMLElement, v: string) {
  if (el.textContent !== v) el.textContent = v;
}
function action(where: string, name: string, go: () => void) {
  const b = document.createElement("button");
  b.textContent = name;
  b.onclick = go;
  get(where).append(b);
  return b;
}
async function init() {
  const { library, images, sum } = await load();
  const params = new URLSearchParams(location.search);
  const high = params.has("export");
  const canvas = get<HTMLCanvasElement>("stage");
  const width =
    Number(params.get("width")) ||
    clamp(Math.ceil((innerWidth * devicePixelRatio) / 16) * 16, 960, 1920);
  if (width % 16 || width < 640 || width > 3840)
    throw Error("Invalid output size");
  canvas.width = width;
  canvas.height = (width * H) / W;
  const c = canvas.getContext("2d", { alpha: false })!;
  c.scale(width / W, width / W);
  const demo = new Stage(new Lens(width, high));
  const movie = film(c, demo, library);
  const seek = get<HTMLInputElement>("seek"),
    play = button("play"),
    rate = select("rate"),
    choose = select("scene");
  const caption = get("blurb").textContent!;
  const items = [...library.catalog, library.held];
  let a: Task = library.catalog[0],
    k: Policy = "guarded",
    angle: Angle = "compare",
    ms = 0,
    orbit = 0;
  let filmMode = false,
    held = false,
    ticket = 0,
    playing = false,
    then = 0,
    at = 0,
    prior = 0;
  const views = Array.from(
    document.querySelectorAll<HTMLButtonElement>("[data-view]"),
  );
  const duration = () =>
    filmMode
      ? movie.duration
      : held
        ? 0
        : angle === "compare"
          ? Math.max(run(a, "fixed").r.duration, run(a, k).r.duration)
          : run(a, k).r.duration;
  function pause() {
    cancelAnimationFrame(ticket);
    playing = false;
    set(play, "Play");
  }
  function inspect(i: number) {
    const h = a.sweep[i];
    const labels: Record<string, string> = {
      fixed: "Base release",
      blocked: "Blocked by exclusions",
      outside: "Outside target",
      out_of_reach: "Beyond travel",
      boundary: "Boundary candidate",
      inside: "Inside both limits",
      screen: "Rejected by final screen",
    };
    set(
      get("probe"),
      turn(h.turn) +
        " rad  ·  " +
        labels[h.status] +
        (h.error !== null ? "  ·  " + distance(h.error) + " predicted" : ""),
    );
  }
  const bars = Array.from({ length: 41 }, (_, i) => {
    const b = action("sweep", "", () => inspect(i));
    b.onmouseenter = () => inspect(i);
    b.onfocus = () => {
      inspect(i);
      bars.forEach((v, j) => (v.tabIndex = j === i ? 0 : -1));
    };
    b.onkeydown = (e) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
      e.preventDefault();
      const j =
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? 40
            : clamp(i + (e.key === "ArrowLeft" ? -1 : 1), 0, 40);
      bars[j].focus();
    };
    return b;
  });
  function draw(timeMs: number) {
    ms = clamp(timeMs, filmMode || held ? 0 : a.start, duration());
    set(get("clock"), time(ms));
    seek.value = String(Math.round(ms));
    if (filmMode) {
      const state = movie.show(ms);
      chapters.forEach((b, i) => press(b, i === state.scene));
      return state;
    }
    if (held) {
      beneath(c);
      const id = library.held.index;
      c.imageSmoothingEnabled = false;
      images.get(id)!.forEach((pic, i) => {
        c.drawImage(pic, 305 + i * 690, 170, 610, 610);
        tag(
          c,
          "Fused view 0" + (i + 1),
          610 + i * 690,
          840,
          paper,
          "center",
          28,
        );
      });
      c.imageSmoothingEnabled = true;
      text(c, "Pickup withheld", 960, 960, 73, {
        align: "center",
        color: gold,
      });
      badge(c, "Wrist   /   " + stamp(library.held), "Held", "No motion");
      set(get("clock"), "—");
      return;
    }
    if (angle === "search") evidence(c, a, k);
    else if (angle === "compare") demo.split(c, a, k, ms, ms >= duration());
    else demo.guide(c, a, k, ms, angle, orbit);
    badge(
      c,
      "Wrist   /   " + stamp(a),
      angle === "search" ? "Offsets" : time(ms),
      angle === "search"
        ? "5 mm grid"
        : (angle === "compare" && ms >= duration()) || angle === "overhead"
          ? "Arm hidden"
          : angle === "compare"
            ? "Shared clock"
            : "Playback",
    );
  }
  function settings() {
    const blocked = !filmMode && (held || angle === "search");
    play.disabled = seek.disabled = rate.disabled = blocked;
    seek.min = String(filmMode || held ? 0 : a.start);
    seek.max = String(duration());
    get("chapters").hidden = !filmMode;
    get("angles").hidden =
      get("chooser").hidden =
      get("evidence").hidden =
        held;
    get("declined").hidden = !held;
    get("points").hidden = blocked;
    canvas.classList.toggle(
      "orbit",
      !filmMode && !held && angle !== "compare" && angle !== "search",
    );
    views.forEach((b) => press(b, b.dataset.view === angle));
    if (filmMode || held) return;
    const { r, p } = run(a, k);
    get("points").replaceChildren();
    for (const [title, where] of [
      ["Start", a.start],
      ["Grip", event(r, "close")],
      ["Lift", event(r, "lift")],
      ["Branch", a.depart],
      ["Arrive", event(r, "arrive")],
      ["Release", event(r, "release")],
      ["Settled", duration()],
    ] as const) {
      const b = action("points", title, () => {
        pause();
        draw(where);
      });
      b.title = title + " · " + time(where);
    }
    get("policy").replaceChildren();
    for (const m of keys) {
      const row = run(a, m);
      const b = action("policy", "", () => {
        const end = ms === duration();
        pause();
        k = m;
        settings();
        draw(end ? duration() : ms);
        get("policy")
          .querySelector<HTMLButtonElement>('[aria-pressed="true"]')
          ?.focus({ preventScroll: true });
      });
      for (const [value, cls] of [
        [names[m], ""],
        [turn(row.p.turn), ""],
        [row.r.error.toFixed(2), row.r.error <= 5 ? "ice" : "warn"],
      ]) {
        const s = document.createElement("span");
        s.textContent = value;
        s.className = cls;
        b.append(s);
      }
      press(b, m === k);
    }
    set(get("why"), policies[k]);
    const same = run(a, "fixed").p.id === p.id;
    set(
      get("look"),
      k === "guarded" && a.veto
        ? "The guarded veto would withhold this release. The non-veto run is shown."
        : k === "fixed" && angle === "compare"
          ? "Both panes now show the same baseline. Choose another method for a comparison."
          : same && k !== "fixed"
            ? "This search kept the fixed command. Both traces are identical."
            : angle === "search"
              ? "The map shows requested and selected offsets in each wrist frame."
              : angle === "compare"
                ? "The left side keeps the original angle. Both arms use the same clock and disappear for the final measurement."
                : "Drag sideways to orbit the replay.",
    );
    const ix = Math.round(20 + 20 * p.turn);
    bars.forEach((b, i) => {
      const v = a.sweep[i];
      b.tabIndex = i === ix ? 0 : -1;
      b.className = [
        v.error === null ? "" : v.error <= 5 ? "hit" : "miss",
        i === ix ? "current" : "",
      ].join(" ");
      b.setAttribute(
        "aria-label",
        turn(v.turn) +
          " rad · " +
          (v.error === null ? v.status : distance(v.error)),
      );
    });
    inspect(ix);
    set(get("prior"), distance(p.forecast));
    set(
      get("range"),
      "Estimated radius " +
        distance(p.spread) +
        ". " +
        (p.forecast + p.spread <= 5
          ? "The entire predicted circle fits."
          : "The predicted circle extends outside the target."),
    );
    set(get("result"), distance(r.error));
    get("result").className = "numeral " + (r.error <= 5 ? "ice" : "warn");
    const delta = r.duration - run(a, "fixed").r.duration;
    set(
      get("elapsed"),
      time(r.duration) +
        " total. " +
        (delta === 0
          ? "Same duration as fixed."
          : Math.abs(delta) +
            " ms " +
            (delta > 0 ? "longer" : "shorter") +
            " than fixed."),
    );
  }
  function mode(on: boolean) {
    pause();
    if (on && !filmMode) prior = ms;
    filmMode = on;
    document.body.classList.toggle("film", on);
    set(button("cinema"), on ? "Explore cases" : "Watch film");
    set(
      get("blurb"),
      on
        ? "Follow the same grip through two different landings. Then compare every placement request."
        : caption,
    );
    settings();
    draw(on ? 0 : prior);
  }
  function tick(ts: number) {
    if (!playing) return;
    draw(at + (ts - then) * Number(rate.value));
    if (ms >= duration()) {
      pause();
      return;
    }
    ticket = requestAnimationFrame(tick);
  }
  function start() {
    if (playing || play.disabled) return;
    if (ms >= duration()) draw(0);
    at = ms;
    then = performance.now();
    playing = true;
    set(play, "Pause");
    ticket = requestAnimationFrame(tick);
  }
  const chapters = movie.timeline.map((e) =>
    action("chapters", e.name, () => {
      pause();
      draw(e.at);
    }),
  );
  play.onclick = () => (playing ? pause() : start());
  button("cinema").onclick = () => {
    mode(!filmMode);
    if (filmMode) {
      rate.value = "1";
      start();
    }
  };
  seek.oninput = () => {
    pause();
    draw(Number(seek.value));
  };
  rate.onchange = () => {
    if (playing) {
      pause();
      start();
    }
  };
  for (const b of views)
    b.onclick = () => {
      const end = ms === duration();
      pause();
      angle = b.dataset.view as Angle;
      orbit = 0;
      settings();
      draw(end ? duration() : ms);
    };
  let drag: number | null = null,
    origin = 0;
  canvas.onpointerdown = (e) => {
    if (!canvas.classList.contains("orbit")) return;
    pause();
    canvas.setPointerCapture(e.pointerId);
    drag = e.clientX;
    origin = orbit;
  };
  canvas.onpointermove = (e) => {
    if (drag !== null) {
      orbit = origin + ((e.clientX - drag) * 5) / canvas.clientWidth;
      draw(ms);
    }
  };
  canvas.onlostpointercapture = () => {
    drag = null;
  };
  const titles = [
    "A smaller turn",
    "More travel",
    "Short search",
    "A guarded veto",
    "No angle fits",
    "Pickup withheld",
  ];
  items.forEach((item, i) =>
    choose.add(new Option(stamp(item) + " · " + titles[i], String(i))),
  );
  choose.onchange = () => {
    pause();
    const selected = items[Number(choose.value)];
    held = selected.held;
    if (!selected.held) a = selected;
    orbit = 0;
    angle = "compare";
    k = a.index === 133 ? "coarse" : "guarded";
    settings();
    draw(duration());
  };
  for (const part of ["matched", "appearance"] as const) {
    const d = library.totals[part],
      box = document.createElement("div"),
      table = document.createElement("table");
    table.className = "gridtable";
    box.className = "panel";
    box.append(table);
    get("tables").append(box);
    table.createCaption().textContent =
      (part === "matched" ? "Matched" : "Changed appearance") +
      " · " +
      d.n +
      " requests";
    const head = table.createTHead().insertRow();
    for (const h of ["Approach", "Held", "≤5 mm", "≤1 mm"]) {
      const th = document.createElement("th");
      th.textContent = h;
      head.append(th);
    }
    const body = table.createTBody();
    for (const method of [...keys, "guarded_veto"] as const) {
      const z = d.rows[method],
        row = body.insertRow();
      for (const item of [
        method === "guarded_veto" ? "Guarded + veto" : names[method],
        z.held,
        z.at5,
        z.at1,
      ])
        row.insertCell().textContent = String(item);
    }
  }
  get("preview").append(...images.get(library.held.index)!);
  images
    .get(library.held.index)!
    .forEach(
      (img, i) => (img.alt = "Fused simulated tool evidence " + (i + 1)),
    );
  set(get("sha"), sum);
  set(get("study"), library.report);
  set(
    get("negative"),
    "Another " +
      library.totals.negative.n +
      " non-target requests were all withheld. They are separate from the 384 placement requests.",
  );
  if (high) {
    document.body.classList.add("export");
    mode(true);
  } else {
    angle = "bench";
    settings();
    draw(a.start);
  }
  get("load").hidden = true;
  Object.assign(window, {
    reel: {
      fps: 30,
      duration: movie.duration,
      timeline: movie.timeline,
      inputs: {
        scope: "synthetic",
        arm: sum,
        report: library.report,
        index: library.index,
      },
      show: (time: number) => {
        if (!filmMode) mode(true);
        pause();
        return draw(time);
      },
    },
  });
}
init().catch((err) => {
  get("load").hidden = false;
  set(get("load"), "Cannot load simulation. " + String(err));
});

import { Lens, W, H, tag, text, wash, gold, ice, paper, warn } from "../frame";
import type { Point } from "../frame";
import { clamp } from "../data";
import { load, topic, label, describe, mm, verdict, ratio } from "./model";
import type { Case, Mode } from "./model";
import { Rig } from "./rig";
import {
  decision,
  photographs,
  compareExtra,
  scatter,
  panel,
  top,
  inkPanel,
  focusLine,
} from "./plots";
import { film } from "./cut";

const get = <T extends HTMLElement = HTMLElement>(key: string) =>
  document.getElementById(key)! as T;
const input = (s: string) => get<HTMLInputElement>(s);
const button = (s: string) => get<HTMLButtonElement>(s);
const toggle = (el: HTMLElement, state: boolean) =>
  el.setAttribute("aria-pressed", String(state));
const list = (key: string) => Array.from(get(key).querySelectorAll("button"));
const set = (key: string, v: string) => {
  const e = get(key);
  if (e.textContent !== v) e.textContent = v;
};
const clock = (t: number) => (t / 1000).toFixed(1) + " s";
const d2r = Math.PI / 180;
function action(where: string, title: string, fn: () => void) {
  const b = document.createElement("button");
  b.textContent = title;
  b.onclick = fn;
  get(where).append(b);
  return b;
}
function row(table: string, values: string[], header = false) {
  const tr = document.createElement("tr");
  for (const val of values) {
    const cell = document.createElement(header ? "th" : "td");
    cell.textContent = val;
    tr.append(cell);
  }
  get(table).append(tr);
}

async function init() {
  const { book, album, sum } = await load();
  const query = new URLSearchParams(location.search);
  const high = query.has("export");
  const canvas = get<HTMLCanvasElement>("stage");
  const width =
    Number(query.get("width")) ||
    clamp(Math.ceil((innerWidth * devicePixelRatio) / 16) * 16, 960, 1920);
  if (width % 16 || width < 640 || width > 3840)
    throw Error("Invalid canvas size");
  canvas.width = width;
  canvas.height = (width * H) / W;
  const c = canvas.getContext("2d", { alpha: false })!;
  c.scale(width / W, width / W);
  const rig = new Rig(new Lens(width, high), book),
    movie = film(c, rig, book, album);
  const modes = Array.from(
    document.querySelectorAll<HTMLButtonElement>("[data-view]"),
  );
  let a = book.episodes[0],
    v = a.views[0],
    code = 49,
    eye = 0,
    mode: Mode = "rig";
  let part: Case["part"] = "matched",
    filmMode = false,
    ms = 0,
    playing = false,
    then = 0,
    id = 0;
  let exact: Point | null = null;
  const orbit = input("orbit"),
    zoom = input("zoom"),
    radius = input("radius"),
    angle = input("angle"),
    cut = input("cut"),
    overlay = input("overlay");
  const seek = input("seek"),
    rate = get<HTMLSelectElement>("rate");
  const votes = get("votes");
  const bound = () =>
    v.name === "native"
      ? a.bounds.find((o) => o.eye === eye && o.tag === code)
      : undefined;
  function displacement(): Point {
    const r = radius.valueAsNumber,
      t = angle.valueAsNumber * d2r;
    return exact || [r * Math.cos(t), r * Math.sin(t)];
  }
  const trials = book.episodes.map((s, i) => {
    const b = action("trials", topic[s.index][0], () => choose(i));
    const k = document.createElement("span");
    k.className = "cue";
    k.textContent = label(s);
    b.prepend(k);
    return b;
  });
  const jumps = movie.timeline.map((t, i) =>
    action("jumps", String(i + 1).padStart(2, "0") + "  " + t.name, () => {
      pause();
      drawMovie(t.start);
    }),
  );
  function population() {
    toggle(button("normal"), part === "matched");
    toggle(button("appearance"), part === "appearance");
    get("stats").replaceChildren();
    get("columns").replaceChildren();
    if (mode === "travel" || mode === "extra") {
      const t = book.travel[part],
        dec = book.decode[part];
      set("studyName", "Does a longer reach help?");
      set(
        "comparison",
        "The same " +
          t[0].n +
          " missed observations at three travel limits. Counts show how many would still have more than the stated fraction of ink covered from the best geometric viewpoint.",
      );
      set(
        "studyOutput",
        "One extra read per eligible release. The depth rule recovered " +
          dec.readable.translated.length +
          " of " +
          dec.n +
          " marks. The area search recovered " +
          dec.readable.least_ink_hidden.length +
          ".",
      );
      row(
        "columns",
        ["Travel", "Any", "Over 10%", "Over 50%", "Over 90%"],
        true,
      );
      for (const s of t)
        row("stats", [s.radius + " mm", ...s.lower.map(String)]);
      return;
    }
    const isLog = !!v.tracking;
    const study = (isLog ? book.servo : book.placement)[part];
    set("studyName", isLog ? "When a log can veto" : "Moving two references");
    set(
      "comparison",
      (isLog
        ? "Check the final turret reading against the stored command."
        : "The same cameras review two layouts.") +
        " Results below include holds across all " +
        study.starts +
        " requested transfers. Each row reuses the same physical trials.",
    );
    const n = study.table[isLog ? "coupled" : "both"];
    set(
      "studyOutput",
      isLog
        ? "The log withheld all " +
            n[0].accepted +
            " accepted readings under the shared yaw error. It failed when the request was also biased."
        : "An 8 mm camera error left " +
            n[0].true +
            " correct confirmations on the original layout and " +
            n[1].true +
            " after relocation.",
    );
    row(
      "columns",
      [
        "Condition",
        "Measure",
        ...(isLog ? ["Arm", "+ log"] : ["Original", "Moved"]),
      ],
      true,
    );
    const labels: Record<string, string> = {
      both: "8 mm bias",
      coupled: "Yaw fault",
      shared: "Marks shift",
      common: "Biased log",
      moved: "Lens move",
    };
    for (const key of isLog
      ? ["moved", "coupled", "common"]
      : ["both", "shared", "coupled"]) {
      for (const metric of ["true", "false"] as const)
        row("stats", [
          labels[key],
          metric === "true" ? "Correct" : "False",
          ...study.table[key].map((q) => String(q[metric])),
        ]);
    }
  }
  function choose(i: number) {
    a = book.episodes[i];
    part = a.part;
    v = a.views[a.index === 143 ? 2 : 0];
    if (mode === "extra" && (!a.extra || v.name !== "native")) mode = "rig";
    eye = 0;
    code = a.index === 118 || a.index === 83 ? 48 : 49;
    cut.checked = false;
    overlay.checked = true;
    orbit.value = "29";
    zoom.value = "1";
    radius.value = "50";
    angle.value = "10";
    exact = null;
    get("conditions").replaceChildren();
    for (const scene of a.views) {
      action("conditions", describe[scene.name], () => {
        v = scene;
        exact = null;
        cut.checked = false;
        if (mode === "extra" && v.name !== "native") mode = "rig";
        refresh();
      });
    }
    refresh();
  }
  function refresh() {
    if (filmMode) return;
    const press = (slot: string, i: number) =>
      list(slot).forEach((b, k) => toggle(b, k === i));
    trials.forEach((b, i) => toggle(b, a === book.episodes[i]));
    press("conditions", a.views.indexOf(v));
    press("lenses", eye);
    press("marks", code - 48);
    const travel = mode === "travel",
      drag = travel || mode === "rig",
      extra = mode === "extra";
    modes.forEach((b) => {
      toggle(b, b.dataset.view === mode);
      b.hidden =
        b.dataset.view === "extra" && (!a.extra || v.name !== "native");
    });
    canvas.classList.toggle("drag", drag);
    get("o").hidden = get("cc").hidden = !drag;
    get("z").hidden = get("ol").hidden = travel;
    get("extras").hidden = mode === "goal";
    get("travel").hidden = !travel;
    get("eyes").hidden = mode === "goal" || extra;
    get("lenses").hidden = mode === "sensors";
    button("r50").disabled = button("r200").disabled = !bound();
    set(
      "meta",
      label(a) +
        "  /  " +
        (a.part === "matched" ? "Matched" : "Changed appearance"),
    );
    set("name", topic[a.index][0]);
    set("context", topic[a.index][1]);
    const m = v.methods.history ?? v.methods.independent;
    const p = v.poses[m.frame ?? v.poses.length - 1];
    set("result", verdict(m, a.truth.hit));
    get("result").style.color = decision(m, a.truth.hit);
    set(
      "check",
      travel || extra
        ? "Original release check"
        : v.tracking
          ? "Arm + request check"
          : "Marks + arm check",
    );
    set("mname", m.state === "withheld" ? "Unchecked fit" : "Camera estimate");
    set("measurement", mm(p.distance, 3));
    set("actual", mm(a.truth.distance, 3));
    get("actual").style.color = a.truth.hit ? ice : warn;
    get("discrepancy").hidden = !v.tracking;
    votes.replaceChildren();
    if (v.tracking) {
      for (const n of v.tracking.discrepancy) {
        const s = document.createElement("span"),
          bar = document.createElement("b");
        s.textContent = n.toFixed(2);
        s.style.color = n > 3.5 ? warn : n > 1.5 ? gold : ice;
        bar.style.height = Math.max(2, n * 5) + "px";
        s.append(bar);
        votes.append(s);
      }
      set(
        "tally",
        "Discrepancy in mm over 80 ms. " +
          v.tracking.votes +
          " of 5 within 1.5 mm. A last sample over 3.5 mm blocks confirmation.",
      );
    }
    const hint: Record<Mode, string> = {
      rig: "Drag to orbit. Gold brackets on the sensor image show the real position of the simulated mark. A cutaway hides the solid blocking its center.",
      sensors:
        "Both original 640 × 640 images. Select a mark and increase the zoom to inspect it. Guides use the simulated truth. Colored outlines trace decoded corners.",
      goal: "The cyan ring is the target. The gold circle is the last optical fit, even when the reviewer withholds. The diamond gives the true settled center.",
      travel:
        "Slide the optical center over the frozen scene. The geometry uses the tool and barrier only. This view neither generates new pixels nor changes the release decision.",
      extra:
        "A repeated image and a separate exposure after a hypothetical move. They share a noise draw. Mark guides locate the print independently of whether the decoder found it.",
    };
    set("hint", hint[mode]);
    paint();
    population();
  }
  function paint() {
    if (filmMode) return;
    const z = zoom.valueAsNumber,
      show = overlay.checked;
    set("deg", orbit.value + "°");
    set("factor", z.toFixed(1) + "×");
    let alt =
      label(a) + ", " + topic[a.index][0] + ", " + describe[v.name] + ". ";
    if (mode === "sensors") {
      photographs(c, album, a, v, code, z, show);
      alt += v.detected
        ? v.detected
            .map(
              (m, i) =>
                "Lens " +
                (i + 1) +
                (m.some((item) => item.code === code) ? " read " : " missed ") +
                code,
            )
            .join(". ")
        : "Two original exposures.";
    } else if (mode === "goal") {
      scatter(c, a, v);
      alt +=
        "Settled center " +
        mm(a.truth.distance, 3) +
        ". " +
        get("result").textContent;
    } else if (mode === "extra") {
      compareExtra(c, album, a, show, z);
      alt +=
        "Read on repeat " +
        a.extra!.views[0].read +
        ". Read after movement " +
        a.extra!.views[1].read +
        ".";
    } else {
      const travel = mode === "travel",
        move: Point = travel ? displacement() : [0, 0];
      const scene = rig.display(c, a, v, eye, code, move, {
        angle: orbit.valueAsNumber * d2r,
        cut: cut.checked,
        showBoth: !travel,
        zoom: travel ? 0.78 : 0.875,
        fade: -0.013,
      });
      const hidden = !!scene.blocker,
        cutAway = hidden && cut.checked;
      const which = hidden
        ? scene.blocker === "head"
          ? "Hammer head"
          : scene.blocker === "handle"
            ? "Handle"
            : scene.blocker === "stem"
              ? "Tool stem"
              : "Barrier"
        : "Mark " + code;
      if (travel) {
        const r = Math.hypot(...move),
          dir = r ? Math.atan2(move[1], move[0]) / d2r : angle.valueAsNumber;
        set("distance", mm(r, 0));
        set("heading", Math.round(dir) + "°");
        const z = inkPanel(c, book, a, v, eye, code, move);
        set(
          "probe",
          ratio(z.fraction) +
            " of the black print is hidden at this pose. " +
            (bound()
              ? "Best uses the lowest overlap found within each travel limit."
              : "Preset searches are available for missed marks on the original layout."),
        );
        alt += get("probe").textContent;
      } else panel(c, album, a, v, eye, code, z, show);
      if (
        scene.end[0] > 45 &&
        scene.end[0] < 1170 &&
        scene.end[1] > 100 &&
        scene.end[1] < 980
      ) {
        focusLine(
          c,
          scene.end,
          cutAway ? "Blocker hidden" : which,
          cutAway
            ? "Geometry cutaway"
            : hidden
              ? "Center line blocked"
              : "Center line clear",
          cutAway ? gold : scene.color,
          scene.end[0] > 550 ? -1 : 1,
          -1,
        );
      }
      wash(c, [0, H], [0, 855], "#030b13d9", "#030b1300");
      tag(
        c,
        "Lens 0" + (eye + 1) + "   /   Mark " + code,
        80,
        960,
        travel ? gold : ice,
        "left",
        23,
      );
      text(
        c,
        travel
          ? "Hypothetical camera pose"
          : cutAway
            ? "Explanatory cutaway"
            : "Recorded geometry",
        79,
        1013,
        42,
        { color: paper },
      );
      top(c, a, v, travel ? "Travel study" : undefined);
      alt +=
        "Lens " +
        (eye + 1) +
        " to mark " +
        code +
        (hidden ? " blocked by " + which : " clear at the center.");
      input("cut").disabled = !hidden;
    }
    canvas.setAttribute("aria-label", alt);
  }
  for (const b of modes)
    b.onclick = () => {
      mode = b.dataset.view as Mode;
      if (mode === "extra") zoom.value = "4";
      refresh();
    };
  for (const [i, b] of list("marks").entries())
    b.onclick = () => {
      code = i + 48;
      exact = null;
      refresh();
    };
  for (const [i, b] of list("lenses").entries())
    b.onclick = () => {
      eye = i;
      exact = null;
      refresh();
    };
  button("normal").onclick = () => {
    part = "matched";
    population();
  };
  button("appearance").onclick = () => {
    part = "appearance";
    population();
  };
  for (const el of [cut, overlay, zoom, orbit]) el.oninput = paint;
  for (const el of [radius, angle])
    el.oninput = () => {
      exact = null;
      paint();
    };
  button("zero").onclick = () => {
    radius.value = "0";
    exact = null;
    paint();
  };
  for (const [index, key] of ["r50", "r200"].entries())
    button(key).onclick = () => {
      const entry = bound()?.disk[index + 1];
      if (!entry) return;
      exact = entry.shift;
      radius.value = String(Math.hypot(...exact));
      angle.value = String(Math.atan2(exact[1], exact[0]) / d2r);
      paint();
    };
  let drag: { id: number; x: number; start: number } | undefined,
    frame = 0;
  canvas.onpointerdown = (e) => {
    if (!filmMode && canvas.classList.contains("drag")) {
      canvas.setPointerCapture(e.pointerId);
      drag = { id: e.pointerId, x: e.clientX, start: orbit.valueAsNumber };
    }
  };
  canvas.onpointermove = (e) => {
    if (!drag || drag.id !== e.pointerId) return;
    const angle = drag.start + (e.clientX - drag.x) * 0.45;
    orbit.value = String(((((angle + 540) % 360) + 360) % 360) - 180);
    if (!frame)
      frame = requestAnimationFrame(() => {
        frame = 0;
        paint();
      });
  };
  canvas.onlostpointercapture = () => {
    drag = undefined;
  };
  function pause() {
    playing = false;
    cancelAnimationFrame(id);
    set("play", "Play");
  }
  function drawMovie(t: number) {
    ms = clamp(t, 0, movie.duration);
    const state = movie.show(ms);
    seek.value = String(Math.round(ms));
    set("timer", clock(ms) + " / " + clock(movie.duration));
    jumps.forEach((b, i) => toggle(b, i === state.scene));
    set(
      "hint",
      state.name +
        "  ·  Captioned simulation. Film time differs from the recorded trial clock.",
    );
    canvas.setAttribute("aria-label", "Simulated film. " + state.name);
    return state;
  }
  function tick(t: number) {
    if (!playing) return;
    if (!then || t < then) then = t;
    drawMovie(ms + (t - then) * parseFloat(rate.value));
    then = t;
    if (ms >= movie.duration) pause();
    else id = requestAnimationFrame(tick);
  }
  function start() {
    if (ms >= movie.duration) ms = 0;
    pause();
    then = 0;
    playing = true;
    set("play", "Pause");
    id = requestAnimationFrame(tick);
  }
  function showFilm(on: boolean) {
    pause();
    filmMode = on;
    get("inspection").hidden =
      get("trials").hidden =
      get("modes").hidden =
      get("population").hidden =
        on;
    get("field").classList.toggle("playing", on);
    get("player").hidden = !on;
    get("runtime").hidden = on;
    canvas.classList.remove("drag");
    set("switch", on ? "Explore cases" : "Watch film");
    if (on) {
      get("extras").hidden = get("travel").hidden = true;
      drawMovie(ms);
    } else refresh();
  }
  seek.max = String(movie.duration);
  seek.oninput = () => {
    pause();
    drawMovie(seek.valueAsNumber);
  };
  button("watch").onclick = () => {
    showFilm(!filmMode);
    if (filmMode) start();
  };
  button("play").onclick = () => {
    if (playing) pause();
    else start();
  };
  canvas.onkeydown = (e) => {
    if (e.key === " " && filmMode) {
      button("play").click();
      e.preventDefault();
    }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      const sign = e.key === "ArrowRight" ? 1 : -1;
      if (filmMode) {
        pause();
        drawMovie(ms + sign * 1000);
      } else if (canvas.classList.contains("drag")) {
        orbit.value = String(orbit.valueAsNumber + sign * 5);
        paint();
      }
      e.preventDefault();
    }
  };
  canvas.onclick = () => {
    if (filmMode) button("play").click();
  };
  for (const key of ["large", "expand"]) {
    button(key).hidden = !document.fullscreenEnabled;
    button(key).onclick = async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await get("canvaswrap").requestFullscreen();
      } catch {
        set(
          "hint",
          "Full screen is unavailable here. The viewer still works in the page.",
        );
      }
    };
  }
  document.onfullscreenchange = () => {
    for (const k of ["large", "expand"])
      set(k, document.fullscreenElement ? "Exit full screen" : "Full screen");
  };
  for (const h of [sum, ...book.reports]) {
    const el = document.createElement("code");
    el.textContent = h;
    get("hashes").append(el);
  }
  set("runtime", clock(movie.duration));
  choose(0);
  if (high) {
    document.body.classList.add("export");
    showFilm(true);
  }
  get("load").hidden = true;
  Object.assign(window, {
    reel: {
      fps: 30,
      timeline: movie.timeline,
      duration: movie.duration,
      inputs: {
        scope: "synthetic",
        sightlines: sum,
        reports: book.reports,
        indices: book.indices,
      },
      show(t: number) {
        if (!filmMode) showFilm(true);
        pause();
        return drawMovie(t);
      },
    },
  });
}
init().catch((e) => {
  get("load").hidden = false;
  set("load", "Cannot open simulation. " + String(e));
});

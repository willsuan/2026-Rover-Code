import { clamp } from "../data";
import { Lens, W, H } from "../frame";
import { Stage } from "./stage";
import type { Look } from "./stage";
import {
  unpack,
  chosen,
  models,
  stories,
  slots,
  delta,
  mm,
  ms,
  risk,
  names,
  frame,
} from "./book";
import type { Selection, Ranking, View, Model } from "./book";
import { cut } from "./cut";

const element = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id)! as T;
const menu = (id: string) => element<HTMLSelectElement>(id);
const key = (id: string) => element<HTMLButtonElement>(id);
const field = (id: string) => element<HTMLInputElement>(id);
function button(label: string) {
  const b = document.createElement("button");
  b.textContent = label;
  return b;
}
const pressed = (b: HTMLButtonElement, on: boolean) =>
  b.setAttribute("aria-pressed", String(on));
const set = (id: string, value: string) => {
  if (element(id).textContent !== value) element(id).textContent = value;
};

async function open() {
  const { book, sum } = await unpack();
  const params = new URLSearchParams(location.search);
  const high = params.has("export");
  const width =
    Number(params.get("width")) ||
    Math.max(
      960,
      Math.min(1920, Math.ceil((innerWidth * devicePixelRatio) / 16) * 16),
    );
  if (width % 16 || width < 640 || width > 3840)
    throw Error("Invalid image dimensions");
  const canvas = element<HTMLCanvasElement>("stage");
  const play = key("play"),
    bar = field("seek"),
    dialog = document.querySelector("dialog")!;
  const screen = field("guard"),
    sealed = book.evidence.calibration !== null;
  const ctx = canvas.getContext("2d", { alpha: false })!;
  canvas.width = width;
  canvas.height = (width * 9) / 16;
  ctx.scale(width / W, width / W);
  const board = new Stage(new Lens(width, high), book);
  const movie = cut(board, ctx);
  const s: Selection = {
    model: "sadl",
    rank: "endpoint",
    goal: 0,
    slot: 2,
    view: "plan",
    guarded: sealed,
  };
  let index = 0,
    card = book.cards[index],
    clock = 0,
    playing = false,
    request = 0,
    start = 0,
    cutMode = high;
  let orbit: Look = {};
  let saved = { clock: 0, speed: "0.25" };
  const max = () => (cutMode ? movie.duration : 2000);
  const rankButtons = (Object.keys(names) as Ranking[]).map((type) => {
    const b = button(names[type]);
    b.onclick = () => {
      s.rank = type;
      selectDrive();
    };
    element("menu").parentElement!.previousElementSibling!.append(b);
    return { b, type };
  });
  const tabs = Array.from(
    document.querySelectorAll<HTMLButtonElement>("[data-view]"),
  );
  const options = slots.map((letter, slot) => {
    const b = button("");
    b.className = "slot";
    b.innerHTML = "<strong>" + letter + "</strong><i></i><b></b><em></em>";
    b.onclick = () => inspect(slot);
    // Keep the list in the same left-to-right steering order as the plan labels.
    element("menu").prepend(b);
    return b;
  });
  for (const [i, d] of book.cards.entries())
    menu("case").add(
      new Option(
        stories[i] + "  ·  " + String(d.index).padStart(3, "0"),
        String(i),
      ),
    );
  for (const name of Object.keys(models) as Model[])
    menu("model").add(new Option(models[name], name));
  book.goals.forEach((g, j) =>
    menu("goal").add(
      new Option(
        j === 0
          ? "Straight ahead"
          : Math.abs(Math.round(100 * g[1])) +
            " cm " +
            (g[1] > 0 ? "left" : "right"),
        String(j),
      ),
    ),
  );
  screen.checked = sealed;
  screen.disabled = !sealed;
  if (!sealed)
    element("safety").replaceChildren(
      document.createTextNode("Stereo support only  ·  Uncalibrated"),
    );
  set(
    "scope",
    sealed
      ? "The guarded view uses the thresholds frozen before the independent evaluation. These examples still come from development. The guard can be turned off to isolate the effect of stereo support alone."
      : "This preview shows support-only ranking. It has no calibrated height, strike or positional uncertainty test. A picked option is an offline comparison only.",
  );
  set(
    "hashes",
    [
      "book  " + sum,
      ...Object.entries(book.evidence).map(
        ([k, v]) => k + "  " + (v ?? "absent"),
      ),
    ].join("\n\n"),
  );
  function clips() {
    const target = element("clips");
    const choice = card.options[s.slot];
    target.replaceChildren();
    set("which", "Start " + card.index + "   /   Drive " + slots[s.slot]);
    set(
      "description",
      card.generated
        ? "One fixed model draw and the simulated measurements for this drive. Select a future frame to jump to its timestamp."
        : "The first row is the shared history. The second row shows the measured simulation for this drive.",
    );
    function strip(
      label: string,
      detail: string,
      source: string,
      offset = 0,
      past = false,
    ) {
      const row = document.createElement("div");
      row.className = "filmstrip";
      const head = document.createElement("div");
      head.className = "type";
      const h = document.createElement("h3"),
        sub = document.createElement("small");
      h.textContent = label;
      sub.textContent = detail;
      head.append(h, sub);
      row.append(head);
      for (let i = 0; i < 4; i++) {
        const tile = button(""),
          t = (i + (past ? -3 : 1)) * 500;
        const image = frame(source, i + offset, past ? 96 : 24, past ? 60 : 15);
        const when = document.createElement("span");
        when.textContent = (t / 1000).toFixed(1) + " s";
        tile.setAttribute("aria-label", label + " at " + when.textContent);
        tile.append(image, when);
        tile.disabled = past;
        if (!past) {
          tile.dataset.time = String(t);
          tile.onclick = () => {
            pause();
            paint(t);
          };
        }
        row.append(tile);
      }
      target.append(row);
    }
    strip("Simulated history", "96 × 60  /  Input", card.camera, 0, true);
    if (card.generated) {
      strip(
        "Generated sample",
        "24 × 15  /  Flow",
        card.generated.flow,
        s.slot * 4,
      );
      strip(
        "Predicted mean",
        "24 × 15  /  Model",
        card.generated.mean,
        s.slot * 4,
      );
    }
    strip("Simulated future", "24 × 15  /  Target", choice.measured);
  }

  function refresh() {
    const p = card.predictions[s.model],
      idx = chosen(card, s);
    const guard = s.guarded ? p.guard : undefined;
    const hit = card.options[s.slot].contact;
    for (const { b, type } of rankButtons) {
      b.disabled = p.raw[type] === undefined;
      pressed(b, s.rank === type);
    }
    for (const b of tabs) {
      b.disabled = b.dataset.view === "contact" && !hit;
      pressed(b, b.dataset.view === s.view);
    }
    const status = idx < 0 ? "Hold" : "Pick " + slots[idx];
    set("state", status);
    for (const [j, b] of options.entries()) {
      pressed(b, s.slot === j);
      b.dataset.picked = String(j === idx);
      const valid = guard ? guard.options[j] : card.support[j];
      b.dataset.open = String(valid);
      const gate = !card.support[j]
        ? "Depth"
        : !guard
          ? "Seen"
          : !guard.geometry[j]
            ? "Height"
            : !guard.individual[j]
              ? "Risk"
              : "Pass";
      const score = risk(p.score[j]);
      b.querySelector("b")!.textContent = score;
      b.querySelector("em")!.textContent = gate;
      b.style.setProperty("--probability", 100 * p.score[j] + "%");
      b.style.setProperty(
        "--fill",
        p.score[j] > 0.5 ? "#ff8966" : p.score[j] > 0.1 ? "#ffcb53" : "#77ece0",
      );
      b.setAttribute(
        "aria-label",
        "Drive " +
          slots[j] +
          ", predicted strike score " +
          score +
          ", " +
          gate +
          (j === idx ? ", selected by predictor" : ""),
      );
    }
    const inspect = slots[s.slot],
      isPick = s.slot === idx;
    const reason = !card.support[s.slot]
      ? "Depth measurements do not support this drive."
      : guard && !guard.geometry[s.slot]
        ? "The forecast crosses the height limit."
        : guard && !guard.individual[s.slot]
          ? "Its strike score reaches the risk limit."
          : isPick
            ? "This drive ranks first among the available paths."
            : "You can play this alternative independently.";
    set(
      "why",
      idx < 0
        ? "No drive survives the checks. Inspecting " +
            inspect +
            " shows what would have happened."
        : (isPick ? "" : "Inspecting " + inspect + ". ") + reason,
    );
    key("chosen").disabled = idx < 0;
    set(
      "chosen",
      idx < 0
        ? "Holding at start"
        : isPick
          ? "◆  Replay pick " + inspect
          : "◆  Return to pick " + slots[idx],
    );
    set("risk", risk(p.score[s.slot]));
    set("spread", mm(card.disagreement[s.slot][3]));
    key("jump").hidden = !hit;
    if (hit) {
      key("jump").textContent = "Jump to strike ";
      const span = document.createElement("span");
      span.textContent = ms(hit.ms);
      key("jump").append(span);
    }
    clips();
  }
  function paint(t: number) {
    if (!Number.isFinite(t)) throw Error("Bad time");
    clock = clamp(t, 0, max());
    bar.value = String(Math.round(clock));
    set("clock", cutMode ? (clock / 1000).toFixed(1) + " s" : ms(clock));
    if (cutMode) return movie.show(clock);
    const o = card.options[s.slot],
      impact = o.contact && clock >= o.contact.ms;
    ctx.save();
    ctx.fillStyle = "#111519";
    ctx.fillRect(0, 0, W, H);
    board.draw(ctx, card, s, clock, orbit);
    ctx.restore();
    set(
      "result",
      impact
        ? "Strike"
        : clock === 2000
          ? "No strike"
          : clock === 0
            ? "At start"
            : "Rolling",
    );
    element("result").classList.toggle("hit", !!impact);
    set("error", clock === 2000 ? mm(delta(card, s.model, s.slot)) : "—");
    for (const b of document.querySelectorAll<HTMLButtonElement>("[data-time]"))
      b.setAttribute(
        "aria-current",
        String(Number(b.dataset.time) === Math.floor(clock / 500) * 500),
      );
    canvas.setAttribute(
      "aria-label",
      "Simulated start " +
        card.index +
        ", inspecting drive " +
        slots[s.slot] +
        " at " +
        ms(clock) +
        (impact ? ", non-tire contact" : ""),
    );
  }
  function updateButton() {
    play.innerHTML =
      '<svg width="20" height="20" viewBox="0 0 20 20" fill="currentColor">' +
      (playing
        ? '<path d="M5 4h3v12H5zM12 4h3v12h-3z"/>'
        : '<path d="M6 3v14l11-7z"/>') +
      "</svg>";
    play.setAttribute("aria-label", playing ? "Pause" : "Play");
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(request);
    updateButton();
  }
  function loop(t: number) {
    if (!playing) return;
    paint((t - start) * Number(menu("rate").value));
    if (clock === max()) pause();
    else request = requestAnimationFrame(loop);
  }
  function toggle() {
    if (playing) {
      pause();
      return;
    }
    if (clock >= max()) paint(0);
    playing = true;
    start = performance.now() - clock / Number(menu("rate").value);
    updateButton();
    request = requestAnimationFrame(loop);
  }
  function selectDrive() {
    if (s.model === "paired") s.rank = "endpoint";
    const pick = chosen(card, s);
    inspect(pick < 0 ? 3 : pick);
  }
  function inspect(slot: number) {
    pause();
    s.slot = slot;
    if (s.view === "contact" && !card.options[slot].contact) s.view = "plan";
    refresh();
    paint(0);
  }
  function change(indexNext: number) {
    index = (indexNext + book.cards.length) % book.cards.length;
    card = book.cards[index];
    menu("case").value = String(index);
    s.view = "plan";
    orbit = {};
    selectDrive();
  }
  function movieMode(on: boolean) {
    pause();
    if (on) saved = { clock, speed: menu("rate").value };
    cutMode = on;
    bar.max = String(max());
    document.body.classList.toggle("movie", on);
    menu("rate").value = on ? "1" : saved.speed;
    set("cinema", on ? "Exit cut" : "Watch cut");
    if (!on) refresh();
    paint(on ? 0 : saved.clock);
    if (on && !high) toggle();
  }
  for (const b of tabs)
    b.onclick = () => {
      s.view = b.dataset.view as View;
      orbit = {};
      refresh();
      paint(clock);
    };
  play.onclick = toggle;
  key("reset").onclick = () => {
    pause();
    paint(0);
  };
  key("about").onclick = () => {
    pause();
    dialog.showModal();
  };
  dialog.querySelector("button")!.onclick = () => dialog.close();
  key("home").onclick = () => {
    orbit = {};
    paint(clock);
  };
  key("cinema").onclick = () => movieMode(!cutMode);
  key("next").onclick = () => change(index + 1);
  key("back").onclick = () => change(index - 1);
  key("chosen").onclick = () => {
    selectDrive();
    toggle();
  };
  key("jump").onclick = () => {
    pause();
    s.view = "contact";
    orbit = {};
    refresh();
    paint(card.options[s.slot].contact!.ms);
  };
  menu("case").onchange = () => change(Number(menu("case").value));
  menu("model").onchange = () => {
    s.model = menu("model").value as Model;
    selectDrive();
  };
  menu("goal").onchange = () => {
    s.goal = Number(menu("goal").value);
    selectDrive();
  };
  screen.onchange = () => {
    s.guarded = screen.checked;
    selectDrive();
  };
  bar.oninput = () => {
    pause();
    paint(Number(bar.value));
  };
  menu("rate").onchange = () => {
    if (playing) start = performance.now() - clock / Number(menu("rate").value);
  };
  let drag: {
    x: number;
    y: number;
    yaw: number;
    pitch: number;
    moved: boolean;
  } | null = null;
  canvas.onpointerdown = (e) => {
    if (e.button !== 0 || cutMode) return;
    canvas.setPointerCapture(e.pointerId);
    drag = {
      x: e.clientX,
      y: e.clientY,
      yaw: orbit.yaw ?? 0,
      pitch: orbit.pitch ?? 0,
      moved: false,
    };
  };
  canvas.onpointermove = (e) => {
    if (!drag || cutMode) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (!drag.moved && Math.abs(dx) + Math.abs(dy) < 4) return;
    drag.moved = true;
    orbit = {
      ...orbit,
      yaw: drag.yaw - dx * 0.007,
      pitch: clamp(drag.pitch + dy * 0.005, -1.2, 1.2),
      labels: false,
    };
    paint(clock);
  };
  canvas.onpointerup = (e) => {
    if (cutMode) {
      if (!high) toggle();
      return;
    }
    if (drag && !drag.moved) {
      const rect = canvas.getBoundingClientRect(),
        x = ((e.clientX - rect.x) * W) / rect.width,
        y = ((e.clientY - rect.y) * H) / rect.height;
      const picked = board.marks.findIndex(
        ([u, v]) => Math.hypot(x - u, y - v) < 32,
      );
      if (picked !== -1) inspect(picked);
    }
    drag = null;
  };
  canvas.onpointercancel = canvas.onlostpointercapture = () => {
    drag = null;
  };
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!e.shiftKey || cutMode) return;
      e.preventDefault();
      orbit = {
        ...orbit,
        zoom: clamp(
          (orbit.zoom ?? 1) * Math.exp((e.deltaY || e.deltaX) * 0.001),
          0.58,
          1.58,
        ),
        labels: false,
      };
      paint(clock);
    },
    { passive: false },
  );
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  document.addEventListener("keydown", (e) => {
    if (
      dialog.open ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.target instanceof HTMLSelectElement
    )
      return;
    if (e.key === "Escape" && cutMode && !high) movieMode(false);
    else if (e.key === " " && !(e.target instanceof HTMLButtonElement)) {
      if (!e.repeat) toggle();
    } else if (!cutMode && /^[1-7]$/.test(e.key)) inspect(Number(e.key) - 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      pause();
      paint(
        clock +
          (e.key === "ArrowRight" ? 1 : -1) *
            (e.shiftKey ? 500 : cutMode ? 1000 / 30 : 20),
      );
    } else if (e.key === "End" || e.key === "Home") {
      pause();
      paint(e.key === "End" ? max() : 0);
    } else return;
    e.preventDefault();
  });
  if (high) {
    document.body.classList.add("export");
    movieMode(true);
  } else change(0);
  element("load").hidden = true;
  Object.assign(window, {
    reel: {
      fps: 30,
      inputs: { ...book.evidence, book: sum },
      duration: movie.duration,
      timeline: movie.timeline,
      show: (t: number) => {
        if (!cutMode) movieMode(true);
        pause();
        return paint(t);
      },
    },
  });
}
open().catch((e) => {
  set(
    "load",
    "Cannot open this simulation. Use a current browser with WebGL 2. " +
      String(e),
  );
  console.error(e);
});

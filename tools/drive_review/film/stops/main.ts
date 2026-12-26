import { unpack, at, seconds, changes, profile } from "./model";
import type { Angle } from "./model";
import { Board } from "./stage";
import { Lens, W, H } from "../frame";
import { clamp } from "../data";
import { film } from "./cut";

const get = <T extends HTMLElement = HTMLElement>(name: string) =>
  document.getElementById(name)! as T;
const button = (id: string) => get<HTMLButtonElement>(id);
const select = (id: string) => get<HTMLSelectElement>(id);
function set(el: HTMLElement, value: string) {
  if (el.textContent !== value) el.textContent = value;
}
function chosen(node: HTMLElement, b: boolean) {
  node.setAttribute("aria-pressed", String(b));
}
async function open() {
  const { archive, sum } = await unpack();
  const params = new URLSearchParams(location.search),
    high = params.has("export");
  const width =
    Number(params.get("width")) ||
    clamp(Math.ceil((innerWidth * devicePixelRatio) / 16) * 16, 960, 1920);
  if (width % 16 || width < 640 || width > 3840)
    throw Error("Invalid output dimensions");
  const canvas = get<HTMLCanvasElement>("stage");
  canvas.width = width;
  canvas.height = (width * H) / W;
  const c = canvas.getContext("2d", { alpha: false })!;
  c.scale(width / W, width / W);
  const board = new Board(new Lens(width, high), archive);
  const reel = film(board, c);
  const seek = get<HTMLInputElement>("seek"),
    rate = select("rate"),
    play = button("play");
  const shell = get<HTMLInputElement>("shells");
  let index = 0,
    road = archive.cases[0],
    run = 1,
    angle: Angle = "track",
    ms = 0,
    prev = 0,
    speed = "0.25";
  let movie = false,
    playing = false,
    ticket = 0,
    offset = 0,
    scanIndex = 0;
  const max = () => (movie ? reel.duration : 8200);
  const controls = Array.from(
    document.querySelectorAll<HTMLButtonElement>("[data-angle]"),
  );
  const labels = [
    "Request L / R",
    "Filtered L / R",
    "Forward speed",
    "Turn rate",
    "First strike",
  ].map((k) => {
    const row = document.createElement("tr");
    get("stats").append(row);
    row.insertCell().textContent = k;
    return [row.insertCell(), row.insertCell()];
  });
  const delays = archive.delay.map((d, j) => {
    const b = document.createElement("button");
    get("delays").append(b);
    b.textContent = (d ? "+" + d : "0") + " ms";
    b.onclick = () => {
      pause();
      run = j + 1;
      scanIndex = d / 20;
      settings();
      draw(ms);
    };
    return b;
  });
  function jump(key: string, t: number | null, kind: Angle) {
    const b = button(key);
    b.disabled = t === null;
    set(b.querySelector("b")!, t === null ? "None" : seconds(t));
    b.onclick =
      t === null
        ? null
        : () => {
            pause();
            angle = kind;
            draw(t);
          };
  }
  for (const [name, label] of Object.entries(changes))
    select("change").add(new Option(label, name));
  const cells = Array.from({ length: 31 }, (_, j) => {
    const b = document.createElement("button");
    b.onclick = () => {
      scanIndex = j;
      scan();
    };
    document.querySelector(".marks")!.append(b);
    return b;
  });
  function scan() {
    const row = profile(
      archive,
      road,
      select("change").value,
      Number(select("step").value),
    );
    const outcome = (n: number | null) =>
      n === null ? "No strike" : "Strike at " + seconds(n);
    button("earlier").disabled = scanIndex === 0;
    button("later").disabled = scanIndex === 30;
    row.delays.forEach((t, i) => {
      const cell = cells[i];
      cell.classList.toggle("hit", t !== null);
      set(cell, t === null ? "○" : "×");
      cell.title = "+" + 20 * i + " ms · " + outcome(t);
      cell.setAttribute("aria-label", cell.title);
      chosen(cell, i === scanIndex);
      cell.tabIndex = i === scanIndex ? 0 : -1;
    });
    set(
      get("cell"),
      "+" + scanIndex * 20 + " ms   /   " + outcome(row.delays[scanIndex]),
    );
    set(
      get("scan"),
      changes[row.change] +
        " · " +
        row.step +
        " ms solver step. " +
        row.delays.filter((t) => t !== null).length +
        " of 31 cut times produced a strike. " +
        (row.original === null
          ? "The uncut drive cleared."
          : "The uncut drive struck at " + seconds(row.original) + "."),
    );
  }
  function stepScan(delta: number) {
    scanIndex = clamp(scanIndex + delta, 0, 30);
    scan();
  }
  button("earlier").onclick = () => stepScan(-1);
  button("later").onclick = () => stepScan(1);
  cells.forEach(
    (cell) =>
      (cell.onkeydown = (e) => {
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
        e.preventDefault();
        e.stopPropagation();
        stepScan(e.key === "ArrowLeft" ? -1 : 1);
        cells[scanIndex].focus();
      }),
  );
  for (const id of ["step", "change"]) select(id).onchange = scan;
  function settings() {
    const branch = road.runs[run],
      ref = road.runs[0],
      z = branch.cut!;
    delays.forEach((b, j) => chosen(b, j + 1 === run));
    jump("alarm", road.signal.ms, "track");
    jump("zero", z, "track");
    jump("leftHit", ref.contact.first_ms, "link");
    jump("rightHit", branch.contact.first_ms, "link");
    const gap = Math.round(-1000 * road.signal.gap);
    set(
      get("scenario"),
      "The monitor forecasts a " +
        gap +
        " mm overlap. " +
        (!index
          ? branch.impacts.length
            ? "At this delay, both drives strike the step."
            : "This cut avoids a rear strike but leaves the trip unfinished."
          : "The original turns clear. Cutting the request brings a front link into contact."),
    );
    const [a, b] = branch.servo.map((v) => v! - z);
    set(
      get("servo"),
      "The filtered targets first differ from the original " +
        a +
        " ms (L) and " +
        b +
        " ms (R) after zero is requested. All speeds use m/s. Turn rates use rad/s.",
    );
    scan();
  }
  function draw(time: number) {
    if (!Number.isFinite(time)) throw Error("Invalid clock");
    ms = clamp(time, 0, max());
    seek.value = String(ms);
    set(get("time"), movie ? (ms * 0.001).toFixed(1) + " s" : seconds(ms));
    if (movie) return reel.show(ms);
    controls.forEach((b) => chosen(b, b.dataset.angle === angle));
    board.draw(c, { index, run, angle, ms, exact: shell.checked });
    set(get("sample"), seconds(Math.floor(ms / 20) * 20));
    for (const [i, r] of [road.runs[0], road.runs[run]].entries()) {
      const x = at(r, ms);
      const pair = (k: number) =>
        x.demand
          ? x.demand
              .slice(k, k + 2)
              .map((q) => (Math.abs(q) < 0.0001 ? "0.00" : q.toFixed(2)))
              .join(" / ")
          : "—";
      const data = [
        pair(0),
        pair(2),
        x.v.toFixed(3),
        x.yaw.toFixed(3),
        x.hit ? seconds(x.hit.ms) : "—",
      ];
      labels.forEach((cells, j) => set(cells[i], data[j]));
      labels[4][i].classList.toggle("hit", !!x.hit);
    }
    canvas.setAttribute(
      "aria-label",
      "Simulated " +
        road.name +
        " at " +
        seconds(ms) +
        ", " +
        archive.delay[run - 1] +
        " ms cut delay, " +
        angle +
        " view",
    );
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(ticket);
    set(play, "Play");
  }
  function onFrame(now: number) {
    if (!playing) return;
    draw((now - offset) * Number(rate.value));
    if (ms >= max()) pause();
    else ticket = requestAnimationFrame(onFrame);
  }
  function start() {
    if (ms >= max()) draw(0);
    playing = true;
    offset = performance.now() - ms / Number(rate.value);
    set(play, "Pause");
    ticket = requestAnimationFrame(onFrame);
  }
  function mode(value: boolean, auto = true) {
    pause();
    if (value) {
      prev = ms;
      speed = rate.value;
    }
    movie = value;
    rate.value = value ? "1" : speed;
    seek.max = String(max());
    document.body.classList.toggle("movie", movie);
    set(button("watch"), movie ? "Exit cut" : "Watch cut");
    draw(value ? 0 : prev);
    if (value && auto) start();
  }
  function switchRoad() {
    pause();
    index = Number(select("road").value);
    road = archive.cases[index];
    run = 1;
    angle = "track";
    scanIndex = 0;
    settings();
    draw(road.signal.ms);
  }
  select("road").onchange = switchRoad;
  controls.forEach((b) => {
    b.onclick = () => {
      angle = b.dataset.angle as Angle;
      draw(ms);
    };
  });
  shell.onchange = () => draw(ms);
  button("watch").onclick = () => mode(!movie);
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
  play.onclick = () => (playing ? pause() : start());
  addEventListener("keydown", (e) => {
    const active = document.activeElement;
    if (e.key === "Escape" && movie && !high) {
      mode(false);
      return;
    }
    if (
      e.ctrlKey ||
      e.metaKey ||
      e.altKey ||
      active?.matches("select,input,summary") ||
      (active?.matches("button") && e.code === "Space")
    )
      return;
    if (e.code === "Space") play.click();
    else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      pause();
      draw(
        ms +
          (e.key === "ArrowLeft" ? -1 : 1) *
            (e.shiftKey ? 200 : movie ? 1000 / 30 : 20),
      );
    } else if (e.key === "End" || e.key === "Home") {
      pause();
      draw(e.key === "End" ? max() : 0);
    } else return;
    e.preventDefault();
  });
  const inputs = {
    book: sum,
    grid: archive.grid.source,
    ...Object.fromEntries(archive.cases.map((v) => [v.name, v.source])),
  };
  set(
    get("ids"),
    Object.entries(inputs)
      .map(([k, v]) => k + "  " + v)
      .join("\n"),
  );
  if (high) {
    document.body.classList.add("export");
    mode(true, false);
  } else switchRoad();
  get("load").hidden = true;
  Object.assign(window, {
    reel: {
      fps: 30,
      inputs,
      duration: reel.duration,
      timeline: reel.timeline,
      show: (t: number) => {
        if (!movie) mode(true, false);
        pause();
        return draw(t);
      },
    },
  });
}
open().catch((reason) => {
  get("load").hidden = false;
  set(get("load"), "Cannot load simulation. " + String(reason));
});

import { cards, el, events, label, linkName, num, sec, verdict } from "./model";
import type { Panel, Course, Run } from "./model";

function node<K extends keyof HTMLElementTagNameMap>(tag: K, text: string) {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
}
const panel = el<HTMLDialogElement>("dialog");
const body = el("details");
function line(title: string, description: string) {
  const b = document.createElement("div");
  b.className = "line";
  b.append(node("span", title), node("b", description));
  body.append(b);
}
function p(text: string) {
  body.append(node("p", text));
}
function h(text: string) {
  body.append(node("h3", text));
}
function open(title: string) {
  el("dialog-heading").textContent = title;
  body.replaceChildren();
}
function show() {
  panel.showModal();
  panel.scrollTop = 0;
}
el("hide-dialog").onclick = () => panel.close();
panel.addEventListener("click", (e) => {
  if (e.target !== panel) return;
  const r = panel.getBoundingClientRect();
  if (
    e.clientX < r.left ||
    e.clientX > r.right ||
    e.clientY < r.top ||
    e.clientY > r.bottom
  )
    panel.close();
});
export function evidence(c: Course, r: Run, jump: (ms: number) => void) {
  open(label[r.id] + " · " + verdict(r).name);
  p(cards[c.index].detail);
  h("Trip checks");
  const hit = r.contact;
  const final = r.endpoint;
  function time(t: number | null) {
    return t === null ? "None" : sec(t) + " s";
  }
  line("First contact above 1 N", time(hit.first_ms));
  line(
    "First 20 ms indication",
    hit.first_ms !== null && hit.observed_ms === null
      ? "Missed"
      : time(hit.observed_ms),
  );
  if (hit.first_ms !== null) {
    line(
      "Peak contact",
      num(hit.peak_n, 1) + " N · " + linkName(hit.geometry!) + " link",
    );
    line(
      "Contact ticks",
      "" +
        hit.fine_ticks +
        " with fine checks · " +
        hit.sampled_ticks +
        " at endpoints",
    );
  }
  if (r.hold !== null) line("Hold", time(r.hold));
  if (r.alarm !== null) line("First warning", time(r.alarm));
  if (r.cut !== null) line("Zero request", time(r.cut));
  line("Distance traveled", num(final.travel, 3) + " m");
  line(
    "Highest final speed",
    num(final.maxSpeed * 1000, 2) + " mm/s · limit 25",
  );
  line("Highest final yaw rate", num(final.maxYaw, 4) + " rad/s · limit 0.04");
  for (const e of events(r)) {
    const btn = node("button", e.title + " · " + sec(e.ms) + " s ↗");
    btn.className = "text-btn";
    btn.onclick = () => {
      panel.close();
      jump(e.ms);
    };
    body.append(btn);
  }
  if (r.camera) {
    const { gap, verdict: decision, views } = r.camera;
    h("Terminal camera · post " + c.post!.marker_id);
    const gallery = document.createElement("div");
    gallery.className = "photos";
    for (const [j, v] of views.entries()) {
      const f = document.createElement("figure");
      const img = new Image();
      img.src = "data:image/png;base64," + v.png;
      img.alt =
        "Simulated wide camera " +
        (j + 1) +
        ", captured " +
        sec(v.ms) +
        " seconds into this trip";
      f.append(img, node("figcaption", sec(v.ms) + " s"));
      gallery.append(f);
    }
    body.append(gallery);
    p(
      "The three original synthetic camera frames show marker projection and sensor noise. The gray background omits the terrain and chassis.",
    );
    line(
      "Camera decision",
      decision.indicated ? "Accepted" : decision.reason || "Withheld",
    );
    if (decision.near_m !== null && decision.far_m !== null)
      line(
        "Estimated clearance",
        num(decision.near_m, 3) + " to " + num(decision.far_m, 3) + " m",
      );
    if (decision.error_m !== null)
      line("Marker position error", num(decision.error_m * 1000, 1) + " mm");
    line("Minimum gap on trip", num(gap.minimum.lo_m, 3) + " m · minimum 0.40");
    line("Final gap", num(gap.final.hi_m, 3) + " m · maximum 1.00");
    line("Physical checks", decision.physical ? "Passed" : "Failed");
    line("Full confirmation", decision.success ? "Verified" : "Withheld");
    h("What the result means");
    p(
      "The camera uses the projected vehicle envelope without measured suspension angles. A separate evaluator checks post identity, the sampled gap to the post axis, contacts, holds and the final ten motion samples. The virtual post has no collision body.",
    );
  } else {
    line("Distance to goal", num(final.error, 3) + " m");
    h("What the result means");
    p(
      "The speed rule and learned monitor are passive. In the altered drives the remaining demands go to zero at the stated time. The physical simulation continues from the original actuator state. A missed goal remains a failure even when the intervention prevents a strike.",
    );
  }
  h("Trace identity");
  p(c.part + " · course " + c.index + " · seed " + c.seed + " · " + r.id);
  body.append(node("code", r.key));
  show();
}
export function about(data: Panel, c: Course) {
  open("About this review");
  p(
    "Four selected simulation cases expose different failure modes in the CU Rover approach experiments. These examples cannot estimate field success rates. The page works offline and has no robot connection.",
  );
  line("Solver", "MuJoCo " + data.solver + " · 2 ms step");
  line("Vehicle mass", num(c.fixture.mass, 2) + " kg with payload");
  line(
    "Wheel contact",
    c.fixture.parts.some((x) => x.kind === "sphere")
      ? "Sphere approximation"
      : "Cylinder",
  );
  line("State and load sampling", "20 ms");
  h("Reading the display");
  p(
    "The gold trail is the motion of the body center. Dashes show the planned route. In 3D, position and rotation interpolate between solver poses. The displayed numbers hold the last complete 20 ms measurement. A red pin marks a non-tire contact over 1 N and then preserves its first location.",
  );
  p(
    "Use the cube to inspect the solver geometry without hub details, trim or visual axle extensions. The marker is an optical reference. Drag to orbit, use two fingers or right-drag to pan, and scroll to zoom. Link view follows the affected arm, or the right front by default.",
  );
  p(
    "Compare draws a cyan outline of the other drive. The numbers are horizontal distance and absolute heading difference between the two body origins at the displayed 20 ms sample. In the stop experiment, altered drives compare with the original. The original compares with the delayed speed rule.",
  );
  p(
    "Speed compares the mean of left and right commands with motion along the body axis. Side targets are filtered requests upstream of the individual motor gains. Torque plots the signed largest-magnitude wheel torque on each side. Contact plots the largest qualifying non-tire normal force at each solver time.",
  );
  p(
    "Rest check shows only the final second at 0–100 mm/s. The shaded region covers the last ten samples. Each physical rest decision also checks yaw rate. Wheel load is summed contact normal force per tire, including on vertical faces.",
  );
  h("Keyboard controls");
  line("1 – 4", "Select a case");
  line("Space", "Play or pause");
  line("←  →", "Step between 20 ms samples");
  line("Shift + ←  →", "Move 2 ms");
  line("Home / End", "Jump to start / end");
  line("E / Esc", "Evidence / Close");
  h("Source");
  p(
    "The six-wheel fixture uses a placeholder export of the team's simulation. Contact, motor and payload settings are hypotheses. Exact display geometry reflects the synthetic mechanisms. Calibration, hardware testing and approval are still needed before real use.",
  );
  for (const key of data.sources) {
    body.append(node("code", key), document.createElement("br"));
  }
  show();
}

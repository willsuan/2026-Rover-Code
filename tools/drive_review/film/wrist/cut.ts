import type { Ctx } from "../frame";
import {
  W,
  H,
  caption,
  wash,
  tag,
  badge,
  ice,
  gold,
  paper,
  text,
  warn,
  line,
} from "../frame";
import { smooth, mix, clamp } from "../data";
import type { Stage } from "./bench";
import { pane, planName } from "./bench";
import type { Library, Task, Policy } from "./model";
import { stamp, run, distance, time, turn } from "./model";
import { beneath, calm, domain, plot, sweep, totals } from "./plots";

export function film(c: Ctx, stage: Stage, book: Library) {
  const [a, b, , , fail] = book.catalog;
  const fixed = run(a, "fixed"),
    guarded = run(a, "guarded");
  let active: Task | null = null,
    clock: number | null = null,
    speed = "";
  const set = (d: Task, t: number, rate: string) => {
    active = d;
    clock = t;
    speed = rate;
  };
  function board(d: Task, k: Policy, t: number, u: number) {
    set(d, t, "Shared clock");
    const { r } = run(d, k);
    stage.split(c, d, k, t, false, true, 1 - 0.05 * smooth(u));
    caption(
      c,
      t < d.depart + 200
        ? "One pickup. Two releases."
        : "Same grip, different placement.",
      t < r.duration
        ? "Both runs use the same simulated tool, load, obstacles and starting grip."
        : "Each distance is measured from the settled handle center to the marker.",
      "Simulated motion    /    " + stamp(d),
    );
  }
  const shots = [
    {
      name: "A five millimetre radius",
      length: 3800,
      draw(t: number, u: number) {
        const ms = a.depart + Math.min(1750, 0.48 * t);
        set(a, ms, "Close view");
        stage.view(
          c,
          a,
          "guarded",
          ms,
          "lift",
          mix(0.18, -0.33, smooth(u)),
          mix(1.28, 1.04, smooth(u)),
          0.18,
        );
        wash(c, [0, 0], [1220, 0], "#071016f7", "#07101600");
        tag(c, "Manipulation   /   Free final angle", 88, 363, ice);
        text(c, "Five", 84, 530, 152, { weight: 640 });
        text(c, "millimetres.", 84, 677, 152, { weight: 640 });
        text(c, "How close can the handle land?", 91, 780, 40, {
          color: paper,
          weight: 430,
        });
      },
    },
    {
      name: "One grip",
      length: 4800,
      draw(t: number, u: number) {
        const ms = Math.min(a.depart, a.start + t * 0.92);
        set(a, ms, ms === a.depart ? "Hold" : "Pickup");
        stage.view(
          c,
          a,
          "fixed",
          ms,
          "bench",
          mix(-0.15, 0.34, smooth(u)),
          1.07 - 0.16 * smooth(u),
        );
        caption(
          c,
          "The pickup stays the same.",
          "The handle center must finish within 5 mm of the mark. The final angle is free.",
          "One simulated request    /    Five selectors",
        );
      },
    },
    {
      name: "The fixed angle",
      length: 4800,
      draw(_t: number, u: number) {
        set(a, a.depart, "Before travel");
        stage.view(
          c,
          a,
          "fixed",
          a.depart,
          "follow",
          0.28 - 0.21 * u,
          1.15,
          -0.17,
        );
        wash(c, [W, 0], [800, 0], "#071017ff", "#07101700");
        pane(c, 1198, 135, 617, 635);
        tag(c, "Wrist frame    /    Fixed", 1240, 191, paper);
        domain(c, a, "fixed", 1506, 455, 460);
        tag(c, "+ desired", 1240, 737, gold, "left", 19);
        tag(c, "• feasible pick", 1770, 737, paper, "right", 19);
        caption(
          c,
          "The desired offset is blocked.",
          "At this angle the closest selected offset predicts a " +
            distance(fixed.p.forecast) +
            " miss. The hatched region is excluded.",
          "Gold circle    /    5 mm tolerance",
          warn,
        );
      },
    },
    {
      name: "A quarter radian",
      length: 5000,
      draw(_t: number, u: number) {
        set(a, a.depart, "Forecast");
        beneath(c);
        const done = smooth(u * 1.7);
        const lookup = a.sweep[Math.round(40 * done)];
        const p = guarded.p;
        sweep(c, a, 546, 674, 416, done, "guarded");
        text(
          c,
          turn(done === 1 ? p.turn : lookup.turn) + " rad",
          546,
          755,
          57,
          { mono: true, align: "center", color: done === 1 ? ice : paper },
        );
        tag(
          c,
          done === 1 ? "Guarded selection" : "41 headings",
          546,
          161,
          calm,
          "center",
        );
        domain(c, a, "guarded", 1431, 448, 496);
        tag(
          c,
          "Selected release    /    wrist frame",
          1431,
          161,
          ice,
          "center",
          19,
        );
        tag(c, "+ desired", 1190, 743, gold, "left", 19);
        tag(c, "• selected", 1674, 743, paper, "right", 19);
        caption(
          c,
          "A small turn opens a gap.",
          "The guarded choice predicts " +
            distance(p.forecast) +
            " of error. Its " +
            distance(p.spread) +
            " uncertainty radius also fits.",
          "15 endpoint checks    /    No continuous clearance guarantee",
          ice,
        );
      },
    },
    {
      name: "Separate executions",
      length: 6400,
      draw(t: number, u: number) {
        const ms = Math.min(
          guarded.r.duration,
          Math.max(a.depart, a.depart + t - 250),
        );
        board(a, "guarded", ms, u);
      },
    },
    {
      name: "Measure the landing",
      length: 5000,
      draw(_t: number, u: number) {
        set(a, guarded.r.duration, "Arm hidden");
        stage.split(
          c,
          a,
          "guarded",
          guarded.r.duration,
          true,
          true,
          1.12 - 0.17 * smooth(u),
        );
        caption(
          c,
          "Inside by " + distance(5 - guarded.r.error) + ".",
          "The ring marks the 5 mm boundary. Each dot is the actual handle center in simulation.",
          "Guarded motion   /   " +
            (guarded.r.duration - fixed.r.duration) +
            " ms longer",
          ice,
        );
      },
    },
    {
      name: "The forecast and the result",
      length: 4600,
      draw() {
        set(a, guarded.r.duration, "Measured");
        beneath(c);
        for (const [i, k] of (["fixed", "guarded"] as const).entries()) {
          const x = 490 + 940 * i,
            { p, r } = run(a, k);
          tag(c, planName(a, k), x, 166, i ? ice : gold, "center", 23);
          plot(c, a, k, x, 475, 264, 40);
          text(c, "Predicted     " + distance(p.forecast), x, 822, 35, {
            align: "center",
            mono: true,
            color: gold,
          });
          text(c, "Settled       " + distance(r.error), x, 883, 35, {
            align: "center",
            mono: true,
            color: r.error <= 5 ? ice : warn,
          });
        }
        line(c, [86, 937], [1834, 937], "#50616a");
        text(c, "Cyan circle    5 mm radius", 90, 999, 32, { color: ice });
        text(c, "Gold    forecast and uncertainty", 960, 999, 32, {
          color: gold,
          align: "center",
        });
        text(c, "Same scale    /    5 mm grid", 1824, 999, 32, {
          color: paper,
          align: "right",
        });
      },
    },
    {
      name: "A longer turn",
      length: 5600,
      draw(t: number, u: number) {
        const q = run(b, "coarse"),
          ms = Math.min(q.r.duration, b.depart + 2 * t);
        set(b, ms, "2× replay");
        stage.split(c, b, "coarse", ms, false, true, 1 - 0.1 * smooth(u));
        const lag = (q.r.duration - run(b, "fixed").r.duration) / 1000;
        caption(
          c,
          "A wider turn can take longer.",
          "Nine angles found a " +
            distance(q.r.error) +
            " landing. The chosen motion took " +
            lag.toFixed(2) +
            " s longer than fixed.",
          "Different request    /    " + stamp(b),
          gold,
        );
      },
    },
    {
      name: "When none fits",
      length: 5000,
      draw(_t: number, u: number) {
        const { r, p } = run(fail, "guarded");
        set(fail, r.duration, "Arm hidden");
        stage.view(
          c,
          fail,
          "guarded",
          r.duration,
          "overhead",
          0,
          0.6 + 0.18 * smooth(u),
          -0.21,
        );
        wash(c, [W, 0], [905, 0], "#091318ff", "#09131800");
        pane(c, 1195, 165, 598, 563);
        plot(c, fail, "guarded", 1494, 439, 216, 35);
        tag(
          c,
          "Settled   /   " + distance(r.error),
          1494,
          690,
          warn,
          "center",
          23,
        );
        caption(
          c,
          "No tested angle fixed this one.",
          "The forecast already missed by " +
            distance(p.forecast) +
            ". An optional veto would withhold this release.",
          "Different request    /    " + stamp(fail),
          warn,
        );
      },
    },
    {
      name: "All 384 requests",
      length: 5400,
      draw(_t: number, u: number) {
        active = null;
        clock = null;
        speed = "Scored";
        totals(c, book, smooth(u * 2.5));
      },
    },
  ];
  let duration = 0;
  const timeline = shots.map((s) => {
    const at = duration;
    duration += s.length;
    return { name: s.name, at, length: s.length };
  });
  function show(t: number) {
    if (!Number.isFinite(t)) throw Error("Invalid playhead");
    const elapsed = clamp(t, 0, duration);
    let i = shots.length - 1;
    while (i && timeline[i].at > elapsed) i--;
    const s = shots[i],
      z = elapsed - timeline[i].at;
    c.save();
    pane(c, 0, 0, W, H);
    s.draw(z, z / s.length);
    badge(
      c,
      active ? "Wrist    /    " + stamp(active) : "Free heading",
      clock === null ? "All starts" : time(clock),
      speed,
    );
    c.restore();
    return { name: s.name, elapsed, scene: i, measured_ms: clock };
  }
  return { show, timeline, duration };
}

import { badge, caption, ice, gold, warn } from "../frame";
import type { Ctx } from "../frame";
import type { Board, View } from "./stage";
import { clamp, smooth, mix } from "../data";
import { at, mm, seconds } from "./model";
import type { Angle } from "./model";

export function film(board: Board, c: Ctx) {
  const [b, d] = board.data.cases,
    bHit = b.runs[0].impacts[0].ms,
    dHit = d.runs[1].impacts[0].ms;
  type Shot = {
    name: string;
    length: number;
    index: number;
    draw: (t: number, u: number) => void;
  };
  let stamp: number | null = null,
    rate = "";
  function view(
    index: number,
    ms: number,
    angle: Angle,
    speed: number,
    changes: Partial<View> = {},
  ) {
    board.draw(c, { index, run: 1, angle, ms, ...changes }, true);
    stamp = ms;
    rate = speed === 0 ? "Paused" : speed + "×";
  }
  const shots: Shot[] = [
    {
      name: "Same history",
      index: 0,
      length: 4750,
      draw(t, u) {
        const begin = b.signal.ms - 1600;
        const ms = Math.min(b.signal.ms, begin + 0.5 * t);
        view(0, ms, "track", ms < b.signal.ms ? 0.5 : 0, {
          rotate: mix(-0.25, 0.08, smooth(u)),
        });
        caption(
          c,
          ms < b.signal.ms
            ? "One drive. Two possible endings."
            : "The warning arrives.",
          ms < b.signal.ms
            ? "Both simulations begin with the same commands, terrain, suspension and motor response."
            : "At " +
                seconds(b.signal.ms) +
                ", a motion forecast puts a suspension link inside a step. Both requested speeds go to zero on the right.",
          "Selected case 01    /    Rear suspension",
        );
      },
    },
    {
      name: "Motor response",
      index: 0,
      length: 4700,
      draw(t) {
        const cut = b.runs[1];
        const ms = Math.min(bHit, b.signal.ms + t * 0.119);
        view(0, ms, "link", ms === bHit ? 0 : 0.119);
        const lag = cut.servo.map((x) => x! - cut.cut!);
        caption(
          c,
          ms < bHit
            ? "The wheel targets take time to change."
            : "The original rear link strikes.",
          ms < bHit
            ? "The filtered left and right targets first differ from the original after " +
                lag[0] +
                " and " +
                lag[1] +
                " ms."
            : "The first contact above 1 N occurs at " +
                seconds(bHit) +
                ". Both views have a cutaway wheel.",
          "Same obstacle    /    " +
            Math.round(ms - b.signal.ms) +
            " ms after warning",
          ms === bHit ? warn : gold,
        );
      },
    },
    {
      name: "Unfinished drive",
      index: 0,
      length: 4600,
      draw(t) {
        const run = b.runs[1],
          ms = Math.min(8200, bHit + 1.5 * t);
        view(0, ms, "plan", ms === 8200 ? 0 : 1.5);
        caption(
          c,
          "The link clears. Both drives end short.",
          "The right rover travels " +
            mm(run.travel!) +
            " after the cut. It ends " +
            run.endpoint.error.toFixed(2) +
            " m from the goal marked with a ring.",
          "20 ms pose samples    /    Permanent zero request",
        );
      },
    },
    {
      name: "Load sensitivity",
      index: 0,
      length: 4850,
      draw() {
        board.grid(c, b);
      },
    },
    {
      name: "Different road",
      index: 1,
      length: 5150,
      draw(t, u) {
        const ms = Math.min(3000, d.signal.ms - 850 + t * 0.39);
        view(1, ms, "track", ms === 3000 ? 0 : 0.39, {
          rotate: mix(-0.18, 0.02, smooth(u)),
        });
        const yaw = (i: number) => at(d.runs[i], 3000).yaw.toFixed(3);
        caption(
          c,
          ms < d.signal.ms
            ? "Now try a different turn."
            : "Zero also interrupts steering.",
          ms < d.signal.ms
            ? "On this road the original drive steers around the step. Replay the same warning rule."
            : "At 3 s the original still turns at " +
                yaw(0) +
                " rad/s. The cut branch is at " +
                yaw(1) +
                " rad/s.",
          "Selected case 02    /    Front suspension",
          ice,
        );
      },
    },
    {
      name: "A new strike",
      index: 1,
      length: 5350,
      draw(t) {
        const ms = Math.min(dHit, 3000 + t * 0.166);
        view(1, ms, "link", ms === dHit ? 0 : 0.166);
        caption(
          c,
          ms === dHit
            ? "This time the cut causes contact."
            : "Watch the front suspension.",
          ms === dHit
            ? "The first strike is at " +
                seconds(dHit) +
                ", " +
                seconds(dHit - d.signal.ms) +
                " after the warning. The original clears the step."
            : "The right rover still travels " +
                mm(d.runs[1].travel!) +
                " after zero is requested. Its path changes.",
          "Matched solver replay    /    Right wheel cutaway",
          ms === dHit ? warn : gold,
        );
      },
    },
    {
      name: "The finish",
      index: 1,
      length: 4900,
      draw(t) {
        const ms = Math.min(8200, dHit + 1.45 * t);
        view(1, ms, "plan", ms === 8200 ? 0 : 1.45);
        caption(
          c,
          "Only the original reaches the goal.",
          "The original ends " +
            mm(d.runs[0].endpoint.error) +
            " from its target. The zero request ends the run " +
            d.runs[1].endpoint.error.toFixed(2) +
            " m away.",
          "Two selected examples   /   Simulated turning and stopping",
          ice,
        );
      },
    },
    {
      name: "Geometry sensitivity",
      index: 1,
      length: 5800,
      draw() {
        board.grid(c, d);
      },
    },
  ];
  let duration = 0;
  const timeline = shots.map(({ name, length }) => {
    const at = duration;
    duration += length;
    return { name, at, length };
  });
  function show(time: number) {
    if (!Number.isFinite(time)) throw Error("Invalid playback time");
    const elapsed = clamp(time, 0, duration);
    let index = shots.length - 1;
    while (index && timeline[index].at > elapsed) index--;
    const s = shots[index],
      t = elapsed - timeline[index].at;
    c.save();
    stamp = null;
    rate = "Delay scan";
    s.draw(t, t / s.length);
    badge(
      c,
      "Stop study   /   " + board.data.cases[s.index].name,
      stamp === null ? "Diagnostic" : seconds(stamp),
      rate,
    );
    c.restore();
    return { name: s.name, elapsed, scene: index, measured_ms: stamp };
  }
  return { timeline, duration, show };
}

import { smooth, clamp, mix } from "../data";
import {
  W,
  H,
  badge,
  caption,
  dot,
  gold,
  ice,
  ink,
  line,
  paper,
  tag,
  text,
  warn,
  wash,
} from "../frame";
import type { Ctx } from "../frame";
import { chosen, delta, frame, mm, ms, rank, risk, slots } from "./book";
import type { Card, Selection } from "./book";
import type { Stage } from "./stage";

type Segment = {
  name: string;
  length: number;
  draw: (t: number, u: number) => string;
};
function choice(card: Card, slot: number): Selection {
  return {
    model: "sadl",
    rank: "endpoint",
    goal: 0,
    slot,
    view: "plan",
    guarded: !!card.predictions.sadl.guard,
  };
}
function scorecard(c: Ctx, d: Card, s: Selection, n: number) {
  const row = d.predictions[s.model],
    k = s.slot;
  const value = row.score[k],
    hi = value > 0.5 ? warn : gold;
  c.save();
  const x = 1410,
    y = 160;
  c.fillStyle = "rgba(9,15,18,.9)";
  c.fillRect(x, y, 426, 274);
  tag(
    c,
    "Drive " + slots[k] + "  /  predicted",
    x + 26,
    y + 44,
    paper,
    "left",
    21,
  );
  text(c, risk(value), x + 23, y + 120, 67, { color: hi });
  tag(c, "Strike score", x + 26, y + 156, hi);
  line(c, [x + 26, y + 184], [x + 400, y + 184], "#42565b");
  tag(
    c,
    n > 0 ? "Error at " + (n * 0.5).toFixed(1) + " s" : "Model spread",
    x + 26,
    y + 224,
    paper,
    "left",
    18,
  );
  const reading = n > 0 ? delta(d, s.model, k, n - 1) : d.disagreement[k][3];
  text(c, mm(reading), x + 400, y + 228, 31, {
    mono: true,
    align: "right",
    color: ice,
  });
  c.restore();
}
function cameraPair(c: Ctx, d: Card, k: number, t: number) {
  const j = Math.max(0, Math.min(3, Math.floor(t / 1190)));
  const row = d.options[k];
  const data = d.generated!;
  c.fillStyle = ink;
  c.fillRect(0, 0, W, H);
  const width = 747,
    height = (width * 15) / 24;
  tag(c, "Sample 01   /   generated", 163, 220, gold, "left", 26);
  tag(c, "Reference   /   simulator", 1010, 220, ice, "left", 26);
  const col = [frame(data.flow, 4 * k + j), frame(row.measured, j)];
  c.save();
  c.imageSmoothingEnabled = false;
  for (let i = 0; i < 2; i++) {
    const x = i ? 1010 : 163;
    c.drawImage(col[i], x, 246, width, height);
    line(c, [x, 248], [x + width, 248], i ? ice : gold, 4);
  }
  c.restore();
  tag(c, "T + " + ms((j + 1) * 500), 960, 158, paper, "center", 29);
  for (let f = 0; f < 4; f++)
    dot(c, 897 + 42 * f, 762, f === j ? 9 : 6, f === j ? gold : "#556168");
  caption(
    c,
    "Could it predict the view?",
    "One sample beside the simulated camera measurement. Both retain the original 24 × 15 pixels.",
    "Drive " + slots[k] + "    /    Four predicted frames",
  );
}

export function cut(stage: Stage, c: Ctx) {
  const [a, , bad, , hold] = stage.book.cards;
  const selected = choice(a, 2),
    pick = chosen(a, selected);
  const k = pick >= 0 ? pick : 2;
  const event = a.options[3].contact!,
    miss = bad.options[3].contact!;
  if (
    !event ||
    !miss ||
    a.options[k].contact ||
    chosen(hold, choice(hold, 3)) !== -1
  )
    throw Error("Unexpected illustrative drives");
  const selectedLabel =
    pick < 0
      ? "Manual comparison"
      : selected.guarded
        ? "Guarded choice"
        : "Support-only choice";
  const shots: Segment[] = [
    {
      name: "Alternatives",
      length: 5100,
      draw(t, u) {
        const chosen = choice(a, k);
        stage.draw(c, a, chosen, 0, {
          wide: true,
          print: true,
          shown: Math.floor(clamp((t - 450) / 1830) * 7.8),
          pitch: mix(-0.36, 0.03, smooth(u)),
          zoom: mix(0.91, 1.04, smooth(u)),
        });
        caption(
          c,
          "Seven drives from one start",
          "The same camera history feeds seven commands. Each path joins four predicted positions.",
          "Same simulated state    /    2.0 second horizon",
        );
        return "Forecast";
      },
    },
    {
      name: "Straight ahead",
      length: 5000,
      draw(t) {
        const s = choice(a, 3),
          elapsed = clamp((t - 420) * 0.43, 0, event.ms),
          hit = elapsed >= event.ms;
        s.view = hit ? "contact" : "trail";
        stage.draw(c, a, s, elapsed, {
          wide: true,
          yaw: hit ? 0 : 0.2 - 0.2 * clamp(t / 3400),
        });
        scorecard(c, a, s, Math.floor(elapsed / 500));
        caption(
          c,
          hit
            ? "The suspension clips the step."
            : "First, try the straight command.",
          hit
            ? "The cutaway reveals the first non-tire contact at " +
                ms(event.ms) +
                "."
            : "Drive D has a " +
                risk(a.predictions.sadl.score[3]) +
                " predicted strike score. Replay it to check.",
          "Drive D    /    " + ms(elapsed),
          hit ? warn : gold,
        );
        return hit ? "Paused" : "0.43×";
      },
    },
    {
      name: "Turn",
      length: 5700,
      draw(t) {
        const s = choice(a, k),
          elapsed = clamp((t - 720) * 0.49, 0, 2000);
        stage.draw(c, a, s, elapsed, {
          wide: true,
          print: true,
          labels: false,
        });
        scorecard(c, a, s, Math.floor(elapsed / 500));
        const isEnd = elapsed >= 2000;
        caption(
          c,
          isEnd
            ? "The simulation ends " +
                mm(delta(a, s.model, k)) +
                " from the forecast."
            : "Now rewind and steer.",
          "Amber marks the prediction. Cyan traces the same body center during the simulation.",
          selectedLabel +
            "    /    Drive " +
            slots[k] +
            "    /    " +
            ms(elapsed),
          ice,
        );
        return elapsed === 0 || isEnd ? "Paused" : "0.49×";
      },
    },
    {
      name: "Disagreement",
      length: 4900,
      draw(_, u) {
        const d = bad,
          s = choice(d, 3);
        stage.draw(c, d, s, 0, {
          wide: true,
          labels: false,
          pitch: -0.15 + smooth(u) * 0.15,
        });
        scorecard(c, d, s, 0);
        const score = d.predictions.sadl.score[3];
        const pick = rank(d.predictions.sadl, "endpoint", 0, s.guarded);
        caption(
          c,
          "Three models can agree and still miss.",
          "Drive D scores " +
            risk(score) +
            ". Three endpoint estimates differ by only " +
            mm(d.disagreement[3][3]) +
            " RMS.",
          "Another start   /   " +
            (s.guarded
              ? pick < 0
                ? "Hold"
                : pick !== 3
                  ? "Inspecting a different drive"
                  : "Guarded choice"
              : "Support only"),
        );
        return "Forecast";
      },
    },
    {
      name: "Counterexample",
      length: 5100,
      draw(t) {
        const elapsed = clamp(t * 0.455, 0, miss.ms),
          hit = elapsed >= miss.ms;
        const s = choice(bad, 3);
        s.view = hit ? "contact" : "trail";
        stage.draw(c, bad, s, elapsed, { wide: true });
        caption(
          c,
          hit ? "A strike at " + ms(miss.ms) + "." : "Replay that low score.",
          hit
            ? "An apparently confident forecast missed this contact. Independent checks still matter."
            : "The first contact is measured at a 2 ms solver step.",
          "Drive D   /   " + ms(elapsed),
          hit ? warn : paper,
        );
        return hit ? "Paused" : "0.455×";
      },
    },
    {
      name: "Hold",
      length: 4800,
      draw(_, u) {
        const s = choice(hold, 3);
        stage.draw(c, hold, s, 0, {
          wide: true,
          overlay: false,
          pitch: mix(-0.66, -0.4, smooth(u)),
          zoom: 0.92,
        });
        wash(c, [W, 0], [W - 1020, 0], "#081016ef", "#08101600");
        tag(c, "DEPTH SUPPORT", 1430, 367, paper, "left", 27);
        text(c, "0 / 7", 1414, 494, 122, { color: gold });
        tag(c, "DRIVES AVAILABLE", 1430, 551, paper, "left", 27);
        caption(
          c,
          "No supported path. Hold.",
          "Without enough stereo evidence, the software declines all seven drives.",
          "Different start   /   Stationary",
        );
        return "Paused";
      },
    },
  ];
  if (a.generated)
    shots.splice(3, 0, {
      name: "Camera futures",
      length: 5000,
      draw(t) {
        cameraPair(c, a, k, t);
        return "Half-second samples";
      },
    });
  let duration = 0;
  const timeline = shots.map(({ name, length }) => {
    const at = duration;
    duration += length;
    return { name, at, length };
  });
  function show(time: number) {
    if (!Number.isFinite(time)) throw Error("Invalid clock");
    const cursor = clamp(time, 0, duration);
    let i = shots.length - 1;
    while (i > 0 && timeline[i].at > cursor) i--;
    const { name, length, at } = timeline[i],
      t = cursor - at;
    c.save();
    c.fillStyle = ink;
    c.fillRect(0, 0, W, H);
    const source = shots[i].draw(t, t / length);
    badge(
      c,
      "Drive study   /   " + String(i + 1).padStart(2, "0"),
      "Development",
      source,
    );
    c.restore();
    return { name, source, time: cursor, local: t };
  }
  return { duration, timeline, show };
}

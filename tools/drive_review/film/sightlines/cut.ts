import type { Case, Book, Album, Evidence } from "./model";
import { label, mm } from "./model";
import type { Rig } from "./rig";
import {
  back,
  fittedCamera,
  tracking,
  target,
  dim,
  focusLine,
  shade,
} from "./plots";
import {
  W,
  H,
  gold,
  ice,
  paper,
  tag,
  dot,
  warn,
  badge,
  line,
  caption,
  text,
  wash,
} from "../frame";
import type { Ctx, Point } from "../frame";
import { smooth, clamp, mix } from "../data";

export function film(c: Ctx, rig: Rig, book: Book, photos: Album) {
  const [good, miss, , , , shared] = book.episodes;
  const [first, next] = good.views;
  const [, , fault, log] = shared.views;
  let current = good,
    view = first,
    offset: Point = [0, 0],
    clock = "Frozen scene";
  function choose(a: Case, v: Evidence, time = "Frozen scene") {
    current = a;
    view = v;
    clock = time;
  }
  function number(
    name: string,
    value: string,
    color: string,
    x: number,
    y: number,
    sz = 81,
  ) {
    tag(c, name, x, y, dim, "left", 24);
    text(c, value, x - 4, y + sz + 11, sz, { color, max: 690 });
  }
  function captionArea(a: string, b: string, t: string, color = gold) {
    caption(c, a, b, t, color);
  }
  function bull(a: Case, v: Evidence, ok: boolean, u: number) {
    choose(a, v, "5 mm limit");
    back(c);
    const last = v.poses.at(-1)!;
    target(c, a, v, 566, 463, 348, u > 0.28);
    number("Registered estimate", mm(last.distance, 3), gold, 1048, 218);
    c.save();
    c.globalAlpha = smooth((u - 0.2) * 5);
    number(
      "Settled center",
      mm(a.truth.distance, 3),
      ok ? ice : warn,
      1048,
      448,
    );
    c.restore();
    c.save();
    c.globalAlpha = smooth((u - 0.36) * 5);
    shade(c, 1042, 639, 682, 111);
    text(c, ok ? "Confirmed" : "False confirmation", 1075, 712, 55, {
      color: ok ? ice : warn,
    });
    c.restore();
  }
  function reveal(v: Evidence, u: number, wrong: boolean) {
    choose(shared, v, "Last 80 ms");
    back(c);
    fittedCamera(c, photos, v, 0, 49, 153, 152, 598, 1, false);
    tracking(c, v, 821, 152, 918, 318, clamp(u * 1.7));
    number(
      "Terminal offset",
      mm(v.tracking!.discrepancy[4], 3),
      wrong ? ice : warn,
      827,
      554,
      68,
    );
    tag(c, "Within 1.5 mm", 1425, 554, dim, "left", 24);
    text(c, v.tracking!.votes + " / 5", 1422, 634, 68, {
      color: wrong ? ice : warn,
    });
    const alpha = smooth((u - 0.4) * 5);
    c.save();
    c.globalAlpha = alpha;
    text(c, wrong ? "False confirmation" : "Withheld", 824, 738, 54, {
      color: wrong ? warn : gold,
    });
    c.restore();
  }
  function bars(
    t: string,
    x: number,
    y: number,
    before: number,
    after: number,
    count: number,
    u: number,
    loss: boolean,
  ) {
    tag(c, t, x, y, paper, "left", 26);
    const w = 575,
      largest = loss ? 10 : count;
    for (const [i, v] of [before, after].entries()) {
      const yy = y + 63 + i * 126,
        color = i === 0 ? dim : loss ? warn : ice;
      text(c, i === 0 ? "Original" : "Relocated", x, yy + 32, 30, {
        color: dim,
      });
      c.fillStyle = "#4f606e60";
      c.fillRect(x + 190, yy, w, 40);
      c.fillStyle = color;
      c.fillRect(
        x + 190,
        yy,
        w * (v / largest) * (i === 0 ? 1 : smooth(u * 2.2)),
        40,
      );
      text(c, v + " / " + count, x + 192, yy + 82, 31, { mono: true, color });
    }
  }
  const shots = [
    {
      name: "The question",
      length: 4000,
      draw(u: number) {
        choose(good, first);
        rig.display(c, good, first, 0, 49, [0, 0], {
          angle: mix(-0.45, 0.42, smooth(u)),
          focus: 0.84,
          zoom: mix(1.65, 1.94, smooth(u)),
          pan: 0.045,
          fade: -0.08,
        });
        captionArea(
          "Did the hammer land inside?",
          "The handle center has to settle within five millimetres of the target.",
          "Receiving table    /    Two simulated cameras",
        );
        c.save();
        c.globalAlpha = smooth((u - 0.24) * 3);
        const p = rig.lens.project(
          good.goal.map((m) => m * 0.001) as [number, number, number],
        );
        if (p[0] < W && p[1] < H)
          focusLine(c, p, "Target center", "5 mm tolerance", ice, -1, -1);
        c.restore();
      },
    },
    {
      name: "A missing mark",
      length: 4800,
      draw(u: number) {
        choose(good, first, "Simulated exposures");
        back(c);
        const zoom = mix(1, 3.7, smooth((u - 0.08) / 0.7));
        for (let k = 0; k < 2; k++) {
          const x = 223 + k * 861;
          fittedCamera(c, photos, first, k, 49, x, 135, 615, zoom);
          tag(
            c,
            "Lens 0" + (k + 1) + "    /    Mark 49 missing",
            x + 308,
            797,
            gold,
            "center",
            23,
          );
        }
        captionArea(
          "Both lenses lose the same reference.",
          "The gold brackets mark its true position. The hammer head covers the print.",
          "Original images    /    Magnified in place",
        );
      },
    },
    {
      name: "Moving the lens",
      length: 5100,
      draw(u: number) {
        choose(good, first, "Virtual lens");
        const t = smooth(u / 0.79),
          limit = good.bounds[0].disk[2].radius;
        const r = limit * smooth(t * 2.6);
        offset = [Math.cos(t * 4.8) * r, Math.sin(t * 4.8) * r];
        rig.display(c, good, first, 0, 49, offset, {
          angle: mix(-0.56, 0.18, t),
          showBoth: false,
          fade: -0.059,
          pan: -0.162,
          zoom: 0.735,
        });
        number("Lens travel", mm(r, 0), gold, 1260, 249);
        number("Ink hidden", "100%", warn, 1260, 523, 112);
        captionArea(
          "A longer reach cannot uncover it.",
          "Every horizontal lens position within 200 mm of either camera is blocked on this placement.",
          "Geometric bound    /    Frozen tool",
          warn,
        );
      },
    },
    {
      name: "A different survey",
      length: 4900,
      draw(u: number) {
        choose(good, next, "Same release");
        back(c);
        for (const [k, v] of good.views.entries()) {
          const x = 211 + k * 870;
          fittedCamera(c, photos, v, 0, 49, x, 134, 625, 1, true);
          tag(
            c,
            k ? "Relocated   /   Read" : "Original   /   Missing",
            x + 312,
            802,
            k ? ice : warn,
            "center",
            24,
          );
        }
        c.save();
        c.globalAlpha = smooth(u * 3);
        line(c, [904, 440], [1019, 440], gold, 5);
        line(c, [1019, 440], [993, 416], gold, 5);
        line(c, [1019, 440], [993, 464], gold, 5);
        c.restore();
        captionArea(
          "Move two printed marks instead.",
          "Both lenses read the new layout. The depth images and physical placement are unchanged.",
          "Identical camera pose    /    Lens 01",
          ice,
        );
      },
    },
    {
      name: "Inside the ring",
      length: 4900,
      draw(u: number) {
        bull(good, next, true, u);
        captionArea(
          "The check recovers a real hit.",
          "The uncorrected reading was " +
            mm(next.poses[0].distance, 3) +
            ". The registered estimate lands inside the five millimetre ring.",
          "Simulated placement    /    Recovered",
          ice,
        );
      },
    },
    {
      name: "The wrong answer",
      length: 5100,
      draw(u: number) {
        bull(miss, miss.views[1], false, u);
        captionArea(
          "A clear view can still be wrong.",
          "Here the marks and the turret reading share a yaw error. The tool actually missed.",
          "Same test    /    Coupled error",
          warn,
        );
      },
    },
    {
      name: "Two tradeoffs",
      length: 5300,
      draw(u: number) {
        choose(good, next, "144 matched starts");
        back(c);
        const t = book.placement.matched.table;
        text(c, "What changed across all 144 starts?", 110, 242, 74, {
          max: 1660,
        });
        bars(
          "Correct   /   8 mm camera bias",
          118,
          381,
          t.both[0].true,
          t.both[1].true,
          144,
          u,
          false,
        );
        bars(
          "False   /   Shared yaw error",
          1024,
          381,
          t.coupled[0].false,
          t.coupled[1].false,
          144,
          u,
          true,
        );
        tag(c, "Bar scale    0 – 144", 118, 740, dim);
        tag(c, "Bar scale    0 – 10", 1024, 740, dim);
        captionArea(
          "More confirmations need another check.",
          "The same starts were replayed under two separate sensor faults. The physical outcomes never changed.",
          "Placement study    /    Independent arm check",
        );
      },
    },
    {
      name: "Check the request",
      length: 5200,
      draw(u: number) {
        reveal(fault, u, false);
        captionArea(
          "Compare the reading with the held command.",
          "The yaw discrepancy exceeds 3.5 mm. An independent request log blocks a false confirmation.",
          "New study    /    Marks and encoder shifted",
          ice,
        );
      },
    },
    {
      name: "A shared error",
      length: 5300,
      draw(u: number) {
        reveal(log, u, true);
        captionArea(
          "Give the log the same bias and it fails.",
          "Identical pixels and encoder samples now appear consistent. The handle is still " +
            mm(shared.truth.distance, 3) +
            " from the target.",
          "Control    /    Only the request log changed",
          warn,
        );
      },
    },
    {
      name: "Where to build",
      length: 5600,
      draw(u: number) {
        choose(shared, fault, "144 matched starts");
        back(c);
        const x = 110;
        text(c, "The cost of withholding.", x, 224, 75);
        const groups = book.servo.matched.table;
        for (const [i, [title, key, metric]] of (
          [
            ["Lenses moved   /   Correct", "moved", "true"],
            ["Yaw fault   /   False", "coupled", "false"],
            ["Log also biased   /   False", "common", "false"],
          ] as const
        ).entries()) {
          const row = groups[key],
            y = 350 + 146 * i;
          line(c, [x, y], [W - x, y], "#adbfca38", 2);
          text(c, title, x, y + 81, 41, { weight: 500 });
          text(c, String(row[0][metric]), 1260, y + 87, 59, {
            align: "right",
            color: dim,
            mono: true,
          });
          text(c, "→", 1400, y + 84, 46, { align: "center", color: gold });
          c.save();
          c.globalAlpha = smooth((u - i * 0.085) * 4);
          text(c, String(row[1][metric]), 1620, y + 87, 59, {
            align: "right",
            color: i === 2 ? warn : ice,
            mono: true,
          });
          c.restore();
        }
        tag(c, "Arm", 1260, 312, dim, "right", 23);
        tag(c, "+ log", 1620, 312, paper, "right", 23);
        captionArea(
          "Keep the reference independent.",
          "The log caught three false confirmations by withholding all 93 affected readings. Shared errors still passed.",
          "Held request study    /    Simulation only",
          gold,
        );
      },
    },
  ];
  let duration = 0;
  const timeline = shots.map((v) => {
    const t = { name: v.name, start: duration, end: duration + v.length };
    duration += v.length;
    return t;
  });
  function show(time: number) {
    if (!Number.isFinite(time)) throw Error("Invalid film time");
    const t = clamp(time, 0, duration);
    const i = timeline.findIndex((v) => t < v.end);
    const scene = i < 0 ? shots.length - 1 : i;
    const cut = shots[scene];
    offset = [0, 0];
    c.save();
    c.fillStyle = "#0c131a";
    c.fillRect(0, 0, W, H);
    cut.draw((t - timeline[scene].start) / cut.length);
    badge(
      c,
      scene === 6 || scene === 9
        ? "Sightlines   /   Study"
        : "Sightlines   /   " + label(current),
      clock,
      "Optics",
    );
    wash(c, [0, H], [0, H - 42], "#07131a69", "#07131a00");
    c.fillStyle = "#ffffff16";
    c.fillRect(82, H - 49, W - 164, 3);
    c.fillStyle = gold;
    c.fillRect(82, H - 49, ((W - 164) * t) / duration, 3);
    dot(c, 82 + ((W - 164) * t) / duration, H - 47.5, 4, gold);
    c.restore();
    return {
      name: cut.name,
      scene,
      time: t,
      index: scene === 6 || scene === 9 ? null : current.index,
      condition: scene === 6 || scene === 9 ? null : view.name,
      shift_mm: offset,
    };
  }
  return { timeline, duration, show };
}

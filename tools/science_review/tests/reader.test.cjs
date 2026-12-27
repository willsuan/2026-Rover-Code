const test = require("node:test");
const assert = require("node:assert/strict");
const { start, validate, seal, unseal, hints, validEstimate } = require("../reader_study/core.js");
const { score, suggestions, compareSessions } = require("../reader_study/score.js");
const { createHash } = require("node:crypto");
function mock() {
  const form = { id: "A", cases: {} };
  for (let i = 0; i < 16; i++)
    form.cases["r" + i] = { lab: i + 1, pls: i - 1, uv: i + 5, stratum: i % 2 };
  return form;
}
function packet(form) {
  const p = start(form, "practice");
  for (const id of p.order) p.first.push({ case: id, value: form.cases[id].lab + 1, hold: true });
  return p;
}
test("New sessions balance advice in both strata and keep one estimate per case", () => {
  const f = mock();
  for (let j = 0; j < 30; j++) {
    const p = start(f, "new");
    for (let group = 0; group <= 1; group++)
      assert.equal(p.advised.filter((id) => f.cases[id].stratum === group).length, 4);
    assert.equal(new Set(p.order).size, 16);
    assert.equal(new Set(p.again).size, 16);
  }
});
test("Hold decisions cannot exclude trials from a fair comparison", () => {
  const f = mock(),
    p = packet(f);
  const s = score(f, p);
  assert.equal(s.all.value.rmse, 1);
  assert.equal(s.all.pls.rmse, 2);
  assert.equal(s.all.pls.negative, 1);
  assert.equal(s.all.floor.negative, 0);
  assert.equal(s.all.uv.bias, 4);
  assert.equal(s.reportOnly.n, 0);
  assert.equal(s.reportOnly.pls, null);
  p.first[0].hold = false;
  assert.equal(score(f, p).reportOnly.n, 1);
  assert.equal(score(f, p).all.value.rmse, 1);
});
test("Shuffled second decisions are paired by case, controls stay separate", () => {
  const f = mock(),
    p = packet(f);
  p.again = p.order.slice().reverse();
  p.second = p.again.map((id) => ({
    case: id,
    value: f.cases[id].lab + (p.advised.includes(id) ? 0 : 2),
    hold: false,
  }));
  const s = score(f, p);
  assert.equal(s.assisted.improvement, 1);
  assert.equal(s.control.improvement, -1);
  assert.equal(s.assisted.better, 8);
  assert.equal(s.control.worse, 8);
  p.second.pop();
  assert.equal(score(f, p).control, null);
  p.first.pop();
  assert.throws(() => score(f, p));
  p.second = [];
  assert.throws(() => score(f, p));
});
test("Missing, duplicate, malformed, mixed and unbalanced records are rejected", () => {
  const f = mock();
  for (const change of [
    (p) => (p.first[0].hold = "yes"),
    (p) => (p.first[1].case = p.first[0].case),
    (p) => (p.first[2].value = -2),
    (p) => p.second.push({ ...p.first[0], case: "not-a-case" }),
    (p) => (p.order[1] = p.order[0]),
    (p) => (p.advised = Object.keys(f.cases).filter((_, i) => i % 2 === 1)),
    (p) => (p.id = "some other token"),
    (p) => (p.study = "different"),
    (p) => (p.form = "B"),
    (p) => (p.extra = "junk"),
  ]) {
    const p = packet(f);
    change(p);
    assert.throws(() => validate(f, p));
  }
  for (const n of [null, Infinity, NaN, -1, 1e12, "2"]) assert.equal(validEstimate(n), false);
});
test("Saved responses verify unchanged content and reject unrelated forms", async () => {
  const f = mock(),
    p = packet(f),
    text = await seal(f, p);
  assert.deepEqual(await unseal({ A: f }, text), p);
  const changed = JSON.parse(text);
  changed.payload.first[0].value += 1;
  await assert.rejects(unseal({ A: f }, JSON.stringify(changed)), /checksum/);
  await assert.rejects(unseal({ B: f }, text));
  await assert.rejects(unseal({ A: f }, "{}"));
});
test("Only assigned suggestions are present, bound to the first pass and verified", async () => {
  const f = mock(),
    p = packet(f);
  const config = {
    expected: Object.fromEntries(
      Object.entries(f.cases).map(([id, r]) => [
        id,
        createHash("sha256")
          .update(id + " " + r.pls.toFixed(6))
          .digest("hex"),
      ]),
    ),
  };
  const text = await suggestions(f, p),
    file = JSON.parse(text);
  assert.deepEqual(Object.keys(file.advice).sort(), p.advised.slice().sort());
  assert.deepEqual(await hints(config, p, text), file.advice);
  await assert.rejects(hints(config, packet(f), text));
  const changed = structuredClone(p);
  changed.first[0].value++;
  await assert.rejects(hints(config, changed, text));
  p.second.push({ case: p.again[0], value: 2, hold: true });
  assert.deepEqual(await hints(config, p, text), file.advice);
  file.advice[p.advised[0]] += 1;
  await assert.rejects(hints(config, p, JSON.stringify(file)));
  file.advice.extra = 1;
  await assert.rejects(hints(config, p, JSON.stringify(file)));
  await assert.rejects(suggestions(f, start(f, "new")));
});

test("Group scores count each session once, keep forms and practice separate and retain the fullest copy", () => {
  const A = mock(),
    B = { ...mock(), id: "B" },
    forms = { A, B };
  const first = packet(A);
  first.profile = "new";
  const finished = structuredClone(first);
  for (const id of finished.again) {
    finished.second.push({
      case: id,
      value: A.cases[id].lab + (finished.advised.includes(id) ? 0 : 1),
      hold: false,
    });
  }
  const partial = structuredClone(finished);
  partial.second = partial.second.slice(0, 4);
  const other = packet(A);
  other.profile = "new";
  for (const r of other.first) {
    r.value += 2;
    r.hold = false;
  }
  const practice = packet(A),
    separate = packet(B);
  separate.profile = "new";
  const snapshots = [first, finished, other, practice, separate, partial, first];
  const result = compareSessions(forms, snapshots);
  assert.deepEqual(result, compareSessions(forms, snapshots.slice().reverse()));
  assert.equal(result.files, 7);
  assert.equal(result.unique, 4);
  assert.deepEqual(
    result.groups.map((g) => [g.profile, g.form, g.sessions.length]),
    [
      ["new", "A", 2],
      ["new", "B", 1],
      ["practice", "A", 1],
    ],
  );
  const g = result.groups[0];
  assert.equal(g.readerMedian, 2);
  assert.equal(g.lower, 1);
  assert.equal(g.tied, 0);
  assert.equal(g.second, 1);
  assert.equal(g.adviceMedian, 1);
  assert.equal(g.sessions.find((r) => r.id === first.id).readerReported, null);
  assert.equal(g.sessions.find((r) => r.id === other.id).readerReported, 3);
  assert.equal(result.groups[1].adviceMedian, null);
  assert.equal(JSON.stringify(result).includes('"lab":'), false);
});

test("Group comparisons fail closed on an incomplete first pass or contradictory versions", () => {
  const f = mock(),
    p = packet(f),
    forms = { A: f };
  assert.throws(() => compareSessions(forms, []), /at least one/);
  const incomplete = structuredClone(p);
  incomplete.first.pop();
  assert.throws(() => compareSessions(forms, [p, incomplete]), /complete first pass/);
  const fork = structuredClone(p);
  fork.first[1].hold = !fork.first[1].hold;
  assert.throws(() => compareSessions(forms, [p, fork]), /Conflicting/);
  p.second.push({ case: p.again[0], value: 5, hold: false });
  const revised = structuredClone(p);
  revised.second[0].value += 1;
  assert.throws(() => compareSessions(forms, [revised, p]), /Conflicting/);
  const partial = compareSessions(forms, [p]);
  assert.equal(partial.groups[0].second, 0);
  assert.equal(partial.groups[0].adviceMedian, null);
});

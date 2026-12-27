// Offline replay of the reviewed HF459 and Gulf of Mexico optical studies.
// The fitted function receives optical coefficients alone when predicting.
(function () {
  "use strict";
  const starts = [250, 280, 300, 350, 420];
  const modes = ["new_brook_2025", "same_brooks_2025", "new_brook_all_years"];
  const brook = (r) => (r.station === "nb" ? "Nelson" : "Arthur");
  function dot(a, b) {
    let out = 0;
    for (let j = 0; j < a.length; j++) out += a[j] * b[j];
    return out;
  }
  function add(dest, v, factor) {
    for (let j = 0; j < dest.length; j++) dest[j] += v[j] * factor;
  }
  function project(x, weights, n) {
    const dest = new Float64Array(n);
    for (let i = 0; i < x.length; i++) add(dest, x[i], weights[i]);
    return dest;
  }
  function fit(train, start, zeroIntercept) {
    const offset = start - 250,
      n = 701 - start;
    const mean = new Float64Array(n);
    let c = 0;
    // Without centering, both score directions and the response pass through zero.
    if (!zeroIntercept) {
      for (const r of train) {
        c += r.lab / train.length;
        for (let j = 0; j < n; j++) mean[j] += r.values[j + offset] / train.length;
      }
    }
    const centered = (values) => {
      const x = new Float64Array(n);
      for (let j = 0; j < n; j++) x[j] = values[j + offset] - mean[j];
      return x;
    };
    const x = train.map((r) => centered(r.values)),
      y = Float64Array.from(train, (r) => r.lab - c);
    const scale = Math.sqrt(dot(y, y) * x.reduce((s, a) => s + dot(a, a), 0));
    const steps = [];
    for (let k = 0; k < 2; k++) {
      const w = project(x, y, n),
        norm = Math.sqrt(dot(w, w));
      if (norm <= Number.EPSILON * Math.max(n, x.length) * scale) break;
      for (let j = 0; j < n; j++) w[j] /= norm;
      const t = Float64Array.from(x, (r) => dot(w, r)),
        denom = dot(t, t);
      const beta = dot(t, y) / denom,
        p = project(x, t, n);
      for (let j = 0; j < n; j++) p[j] /= denom;
      steps.push({ w, beta, p });
      for (let i = 0; i < x.length; i++) add(x[i], p, -t[i]);
      add(y, t, -beta);
    }
    return (values) => {
      const q = centered(values);
      let result = c;
      for (const { w, beta, p } of steps) {
        const t = dot(q, w);
        result += t * beta;
        add(q, p, -t);
      }
      return result;
    };
  }
  function compare(rows, mode, start, zeroIntercept) {
    if (!modes.includes(mode) || !starts.includes(start)) throw Error("Unknown public comparison");
    const later = (r) => r.date >= "2025-01-01";
    const across = mode !== "same_brooks_2025",
      future = mode !== "new_brook_all_years";
    const splits = across ? ["Arthur", "Nelson"] : ["All"];
    return splits.flatMap((name) => {
      const training = rows.filter((r) => (!across || brook(r) !== name) && (!future || !later(r)));
      const testing = rows.filter((r) => (!across || brook(r) === name) && (!future || later(r)));
      if (!training.length || !testing.length) throw Error("Missing training or test group");
      const predict = fit(training, start, zeroIntercept);
      return testing.map((r) => ({
        key: r.station + "-" + r.date,
        row: r,
        brook: brook(r),
        estimate: predict(r.values),
        n: training.length,
      }));
    });
  }
  function replay(rows, mode, start) {
    return compare(rows, mode, start, false);
  }
  function replayZero(rows, mode, start = 250) {
    if (start !== 250 || rows.some((r) => r.values.length !== 451)) {
      throw Error("Zero-intercept comparison requires the complete 250–700 nm range");
    }
    return compare(rows, mode, start, true);
  }
  // Hold out every 2025 record and every coastal result. The prediction
  // function only receives 451 coefficients, never a site, date or lab value.
  function transfer(forest) {
    const train = forest.filter((r) => r.date < "2025-01-01");
    const complete = (x) => {
      if (!Array.isArray(x) || x.length !== 451) return false;
      for (const v of x) if (!Number.isFinite(v)) return false;
      return true;
    };
    if (train.length !== 72 || train.some((r) => !complete(r.values) || !Number.isFinite(r.lab)))
      throw Error("Expected the 72 earlier Harvard Forest observations");
    const uv = train.map((r) => r.values[4]);
    const center = uv.reduce((a, b) => a + b, 0) / train.length;
    const response = train.reduce((a, r) => a + r.lab, 0) / train.length;
    const offset = uv.map((v) => v - center);
    const sumSquares = dot(offset, offset);
    if (!(sumSquares > 0)) throw Error("The 254 nm training channel is constant");
    const slope =
      dot(
        offset,
        train.map((r) => r.lab - response),
      ) / sumSquares;
    const original = fit(train, 250, false);
    const zero = fit(train, 250, true);
    return (values) => {
      if (!complete(values)) throw Error("Coastal comparison requires 451 finite coefficients");
      return {
        uv254: response + slope * (values[4] - center),
        pls2: original(values),
        post_zero: zero(values),
      };
    };
  }
  const api = Object.freeze({
    transfer,
    replay,
    replayZero,
    starts: Object.freeze(starts),
    modes: Object.freeze(modes),
  });
  if (typeof module === "object") module.exports = api;
  else globalThis.RoverStreamFit = api;
})();

// In-browser replay of frozen teaching models. Only named, held-out workbook
// rows are accepted here. Rover files and USGS reflectance have separate views.
(function () {
  "use strict";
  const dot = (a, b) => {
    let sum = 0;
    for (let i = 0; i < a.length; ++i) sum += a[i] * b[i];
    return sum;
  };
  const length = (a) => Math.sqrt(dot(a, a));
  const mean = (a) => a.reduce((sum, x) => sum + x, 0) / a.length;
  const nonnegative = (x) => Math.max(0, x);

  function removeBackground(axis, row) {
    const origin = mean(axis),
      level = mean(row);
    const x = axis.map((a) => a - origin);
    const slope = dot(row, x) / dot(x, x);
    return row.map((value, i) => value - level - slope * x[i]);
  }

  function perturbed(axis, row, scenario) {
    if (scenario === "observed") return row.slice();
    if (scenario === "background") {
      return row.map((a, i) => a + 0.012 + 0.01 * ((2 * i) / (row.length - 1) - 1));
    }
    if (scenario !== "shift") throw Error("Unrecognized comparison");
    let i = 0;
    return axis.map((x) => {
      const right = x + 4;
      while (i < axis.length - 1 && axis[i] < right) ++i;
      if (axis[i] <= right) return row[i];
      const t = (right - axis[i - 1]) / (axis[i] - axis[i - 1]);
      return (1 - t) * row[i - 1] + t * row[i];
    });
  }

  // Partial pivoting on the normal equations for at most four fixed spectra.
  // The independent reference implementation uses SVD-based least squares.
  function solve(system) {
    const n = system.length;
    for (let i = 0; i < n; ++i) {
      let largest = i;
      for (let j = i + 1; j < n; ++j) {
        if (Math.abs(system[j][i]) > Math.abs(system[largest][i])) largest = j;
      }
      [system[largest], system[i]] = [system[i], system[largest]];
      const divisor = system[i][i];
      if (Math.abs(divisor) < 1e-12) return null;
      for (let j = i; j <= n; ++j) system[i][j] /= divisor;
      for (let k = 0; k < n; ++k) {
        if (k === i) continue;
        const numerator = system[k][i];
        for (let j = i; j <= n; ++j) system[k][j] -= numerator * system[i][j];
      }
    }
    return system.map((row) => row[n]);
  }

  function unmix(basis, row, omit = -1) {
    const gram = basis.map((a) => basis.map((b) => dot(a, b)));
    const rhs = basis.map((b) => dot(b, row));
    let best = { estimate: basis.map(() => 0), residual: length(row) };
    for (let mask = 1; mask < 1 << basis.length; ++mask) {
      if (omit >= 0 && mask & (1 << omit)) continue;
      const indices = basis.map((_, i) => i).filter((i) => mask & (1 << i));
      const solution = solve(indices.map((i) => [...indices.map((j) => gram[i][j]), rhs[i]]));
      if (!solution || solution.some((v) => v < 0)) continue;
      const estimate = basis.map(() => 0);
      indices.forEach((k, j) => (estimate[k] = solution[j]));
      let loss = 0;
      for (let j = 0; j < row.length; ++j) {
        let e = row[j];
        for (const i of indices) e -= basis[i][j] * estimate[i];
        loss += e * e;
      }
      const residual = Math.sqrt(loss);
      if (residual < best.residual) best = { estimate, residual };
    }
    return best;
  }

  function estimate(study, id, method, scenario = "observed", omit = -1) {
    const example = study.cases.find((c) => c.id === id);
    if (!example || !Object.hasOwn(study.models, method))
      throw Error("Unknown teaching case or model");
    const source = perturbed(study.axis, example.absorbance, scenario);
    if (omit !== -1) {
      if (
        !Number.isInteger(omit) ||
        omit < 0 ||
        omit > 3 ||
        scenario !== "observed" ||
        method !== "Single standards" ||
        example.actual.filter((v) => v > 0).length !== 3
      )
        throw Error("Hold one channel out only on recorded three-component cases");
      const { estimate, residual } = unmix(study.standards, source, omit);
      const score = residual / length(source);
      const threshold = study.report.missing_component[["Cu", "Co", "Cr", "Ni"][omit]].threshold;
      return { source, estimate, score, threshold, refused: score > threshold };
    }
    const model = study.models[method];
    const row = model.detrend ? removeBackground(study.axis, source) : source;
    if (model.rows) {
      let nearest = -1,
        best = -Infinity;
      model.rows.forEach((r, i) => {
        const candidate = dot(r, row) / length(r);
        if (candidate > best) {
          best = candidate;
          nearest = i;
        }
      });
      const scale = nonnegative(best / length(model.rows[nearest]));
      return { source, estimate: model.labels[nearest].map((v) => scale * v) };
    }
    if (model.basis) {
      return {
        source,
        estimate: unmix(
          model.basis,
          row.map((v, i) => v - model.offset[i]),
        ).estimate,
      };
    }
    const estimate = model.weights.map((w, j) => nonnegative(model.intercept[j] + dot(w, row)));
    return { source, estimate };
  }

  function diagnostics(study, id, method, scenario, omit) {
    const result = estimate(study, id, method, scenario, omit);
    const reconstructed = result.source.map((_, j) =>
      study.standards.reduce((sum, spectrum, i) => sum + spectrum[j] * result.estimate[i], 0),
    );
    return { ...result, reconstructed };
  }

  const api = Object.freeze({ diagnostics, estimate });
  if (typeof module === "object" && module.exports) module.exports = api;
  else globalThis.RoverEstimates = api;
})();

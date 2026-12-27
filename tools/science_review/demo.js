// A conspicuously simulated two-site rehearsal. Arbitrary curves have no material labels.
(function () {
  "use strict";
  async function demo() {
    const P = globalThis.RoverProject;
    const p = P.newProject("rehearsal-07", true);
    const bell = (x, c, s) => Math.exp(-0.5 * ((x - c) / s) ** 2);
    function fixture(type, n, level) {
      const abs = type === "absorbance";
      let out = abs ? "wavelength_nm,absorbance_od\n" : "wavelength_nm,intensity_counts\n";
      for (let i = 0; i < (abs ? 501 : 346); i++) {
        const x = abs ? 360 + i : 396.25 + i * 1.125;
        const ripple =
          Math.cos(i * 1.76 + n) + 1.9 * Math.sin(i * 0.13 + level) + Math.cos(i * 0.38);
        const value = abs
          ? 0.35 * bell(x, 409 + 3 * n, 38) +
            (0.18 + 0.035 * level) * bell(x, 579, 61) +
            0.13 * bell(x, 663, 22) -
            0.027 * bell(x, 761, 68) +
            0.0018 * ripple
          : (3800 + 350 * level) * bell(x, 534 - 4 * n, 23) +
            1100 * bell(x, 563, 50) +
            520 * bell(x, 646 + 8 * level, 14) +
            140 +
            23 * ripple;
        out += x + "," + (abs ? value.toFixed(6) : Math.round(value)) + "\n";
      }
      return out;
    }
    const a = P.sample({
      id: "S-01",
      site: "ridge",
      container: "C-14",
      slot: "03",
      handoff: "ARM-41",
      depthCm: 12,
      depthEvidence: "Illustrative depth log D-01",
      reason: "Compare the exposed ridge with the nearby basin.",
      notes:
        "Synthetic rehearsal. The three optical heights differ. Keep the individual traces for inspection.",
    });
    const b = P.sample({
      id: "S-02",
      site: "basin",
      container: "C-09",
      slot: "03",
      handoff: "ARM-47",
      reason: "Check a sheltered location. This second cuvette reused slot 03.",
      notes:
        "Interrupted rehearsal. Only an absorbance file arrived. Leave the missing trace visible.",
    });
    for (const [n, s] of [a, b].entries()) {
      for (const kind of n ? ["absorbance"] : ["absorbance", "intensity"]) {
        for (const level of n ? [0] : [0, 1, 2]) {
          const id = (kind[0] === "a" ? "A" : "I") + "-0" + (level + 1);
          const seconds = n ? 51 : (kind === "absorbance" ? 4 : 21) + level * 4;
          const info = P.metadata({
            id,
            capturedAt: "2026-01-01T12:00:" + String(seconds).padStart(2, "0") + "Z",
            instrument: "Virtual bench",
            settings: "Synthetic trace for UI tests",
            dark: "SIM-D",
            reference: "SIM-R",
            positionSource: n ? "commanded" : "measured",
            positionMm: 4 + level * 7,
          });
          s.scans.push(
            await P.reading("sim-" + s.id + "-" + id + ".csv", fixture(kind, n, level), info),
          );
        }
      }
    }
    p.samples.push(a, b);
    p.cache = {
      id: "RET-01",
      sampleId: a.id,
      massG: null,
      state: "recorded",
      note: "Simulated return. Weight and handoff not recorded.",
    };
    return P.validateProject(p);
  }
  globalThis.RoverDemo = demo;
})();

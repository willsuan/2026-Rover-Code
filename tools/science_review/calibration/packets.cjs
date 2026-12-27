// Internal bridge. Only the selected trace checksums reach this process.
"use strict";
const fs = require("node:fs");
globalThis.crypto ??= require("node:crypto").webcrypto;
const P = require("../project.js");
const T = require("../traces.js");

async function load(paths, selection) {
  const selected = selection === null ? null : new Set(selection);
  const runs = new Set(),
    hashes = new Set(),
    curves = new Set();
  const result = { packets: [], scans: [], axis: null };
  let instrument = null,
    settings = null;
  for (const path of paths) {
    if (fs.statSync(path).size > P.maxBytes) throw Error("Oversized review packet.");
    const raw = P.decode(fs.readFileSync(path));
    const p = await P.deserialize(raw);
    if (p.origin !== "user") throw Error("Simulation packets are ineligible.");
    if (runs.has(p.run.toLowerCase())) throw Error("Supply only one packet per run.");
    if (!p.samples.length) throw Error("Empty run.");
    runs.add(p.run.toLowerCase());
    result.packets.push({ run: p.run, file_sha256: await P.digest(raw) });
    for (const sample of p.samples) {
      const chosen = sample.scans.filter((s) =>
        selected ? selected.has(s.sha256) : s.kind === "absorbance",
      );
      if (!chosen.length || (selected && chosen.length !== 1)) {
        throw Error("Provide exactly one selected absorbance reading per sample.");
      }
      for (const s of chosen) {
        if (s.kind !== "absorbance" || s.unit !== "OD") throw Error("Expected absorbance in OD.");
        if (hashes.has(s.sha256)) throw Error("Reused trace file across runs.");
        hashes.add(s.sha256);
        const entry = {
          run: p.run,
          site: sample.site,
          sample_id: sample.id,
          scan_id: s.info.id,
          trace_sha256: s.sha256,
        };
        if (selected) {
          for (const k of ["capturedAt", "instrument", "settings", "dark", "reference"]) {
            if (
              !s.info[k].trim() ||
              /^(unknown|none|n\/?a|missing|unset|-+)$/i.test(s.info[k].trim())
            ) {
              throw Error("Incomplete reading context. Check " + k + ".");
            }
          }
          instrument ??= s.info.instrument.trim();
          settings ??= s.info.settings.trim();
          if (s.info.instrument.trim() !== instrument || s.info.settings.trim() !== settings) {
            throw Error("Use one documented instrument and settings profile.");
          }
          const points = T.parse(s.text).points;
          result.axis ??= points.map((p) => p[0]);
          if (
            points.length !== result.axis.length ||
            points.some((p, i) => p[0] !== result.axis[i])
          ) {
            throw Error("Wavelength grid mismatch. No resampling is performed.");
          }
          if ((result.scans.length + 1) * points.length > 2000000)
            throw Error("Study exceeds two million values.");
          entry.values = points.map((p) => p[1]);
          const signature = await P.digest(JSON.stringify(entry.values));
          if (curves.has(signature))
            throw Error("Duplicate numerical trace, including reformatted copies.");
          curves.add(signature);
        }
        result.scans.push(entry);
      }
    }
  }
  if (selected && selected.size !== hashes.size)
    throw Error("Reference CSV includes unmatched readings.");
  return result;
}

load(process.argv.slice(2), JSON.parse(fs.readFileSync(0, "utf8")))
  .then((result) => process.stdout.write(JSON.stringify(result)))
  .catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });

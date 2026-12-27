// Internal bridge. Only the selected trace checksums reach this process.
"use strict";
const fs = require("node:fs");
globalThis.crypto ??= require("node:crypto").webcrypto;
const P = require("../project.js");
const T = require("../traces.js");

const missing = /^(unknown|none|n\/?a|missing|unset|null|tbd|not (recorded|set|available)|-+)$/i;
function checkContext(info, where) {
  for (const k of ["capturedAt", "instrument", "settings", "dark", "reference"]) {
    const value = info[k].trim();
    if (!value || missing.test(value)) {
      throw Error(where + ": incomplete reading context. Check " + k + ".");
    }
  }
  if (info.dark.trim().toLowerCase() === info.reference.trim().toLowerCase()) {
    throw Error(where + ": dark and reference IDs are indistinguishable.");
  }
}

function position(info) {
  const source = info.positionSource;
  const value = { source, mm: info.positionMm };
  if (source === "unknown") value.warning = "No optical position recorded. Check comparability.";
  if (source === "commanded") value.warning = "Only a command was recorded. Position unverified.";
  return value;
}

function sameGrid(points, axis) {
  return points.length === axis.length && points.every((p, i) => p[0] === axis[i]);
}

async function checkCopies(curves, values, sampleKey, where, selected) {
  // All calls use the exact selected wavelength grid.
  const signature = await P.digest(JSON.stringify(values));
  const prior = curves.get(signature);
  if (prior && prior.sampleKey !== sampleKey && (prior.selected || selected)) {
    throw Error("Duplicate numerical trace at " + where + " and " + prior.where + ".");
  }
  if (!prior || selected) curves.set(signature, { sampleKey, where, selected });
}

async function load(paths, selection) {
  const selected = selection === null ? null : new Set(selection);
  const runs = new Set(),
    hashes = new Set(),
    curves = new Map();
  const result = { packets: [], scans: [], axis: null };
  let instrument = null,
    settings = null,
    first = null;
  for (const path of paths) {
    if (fs.statSync(path).size > P.maxBytes) throw Error("Oversized review packet.");
    const raw = P.decode(fs.readFileSync(path));
    const p = await P.deserialize(raw);
    if (p.origin !== "user") throw Error("Simulation packets are ineligible.");
    if (runs.has(p.run.toLowerCase())) throw Error("Supply only one packet per run.");
    if (!p.samples.length) throw Error("Empty run.");
    runs.add(p.run.toLowerCase());
    result.packets.push({ run: p.run, file_sha256: await P.digest(raw) });
    const sampleIds = new Set();
    for (const sample of p.samples) {
      const sampleKey = p.run + "/" + sample.id;
      if (selected && sampleIds.has(sample.id.toLowerCase())) {
        throw Error(sampleKey + ": ambiguous sample IDs differ only by case.");
      }
      sampleIds.add(sample.id.toLowerCase());
      const chosen = sample.scans.filter((s) =>
        selected ? selected.has(s.sha256) : s.kind === "absorbance",
      );
      if (!chosen.length || (selected && chosen.length !== 1)) {
        throw Error(sampleKey + ": provide exactly one selected absorbance reading per sample.");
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
          const where = sampleKey + "/" + s.info.id;
          const id = s.info.id.toLowerCase();
          if (sample.scans.some((r) => r !== s && r.info.id.toLowerCase() === id)) {
            throw Error(where + ": ambiguous reading IDs differ only by case.");
          }
          checkContext(s.info, where);
          first ??= where;
          instrument ??= s.info.instrument.trim();
          settings ??= s.info.settings.trim();
          if (s.info.instrument.trim() !== instrument || s.info.settings.trim() !== settings) {
            throw Error(where + " and " + first + ": instrument or settings mismatch.");
          }
          const current = position(s.info);
          result.position ??= current;
          const start = result.position;
          if (current.source !== start.source || current.mm !== start.mm) {
            const describe = (v) => v.source + (v.mm === null ? "" : " " + v.mm + " mm");
            throw Error(
              `Optical position mismatch at ${where} (${describe(current)}) and ${first} (${describe(start)}).`,
            );
          }
          const points = T.parse(s.text).points;
          result.axis ??= points.map((p) => p[0]);
          if (!sameGrid(points, result.axis)) {
            throw Error(where + " and " + first + ": wavelength grid mismatch. No resampling.");
          }
          if ((result.scans.length + 1) * points.length > 2000000)
            throw Error("Study exceeds two million values.");
          entry.values = points.map((p) => p[1]);
          await checkCopies(curves, entry.values, sampleKey, where, true);
          for (const other of sample.scans) {
            if (other === s || other.kind !== "absorbance" || other.rows !== s.rows) continue;
            const repeat = T.parse(other.text).points;
            if (!sameGrid(repeat, result.axis)) continue;
            await checkCopies(
              curves,
              repeat.map((p) => p[1]),
              sampleKey,
              sampleKey + "/" + other.info.id,
              false,
            );
          }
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

// Local evidence containers. A checksum catches changes to saved bytes.
// An intact file is still an operator's assertion, not a signed attestation.
(function () {
  "use strict";
  const T =
    typeof module === "object" && module.exports ? require("./traces.js") : globalThis.RoverTraces;
  const fields = (o, names, what) => {
    if (
      !o ||
      typeof o !== "object" ||
      Array.isArray(o) ||
      Object.keys(o).sort().join(" ") !== names.split(" ").sort().join(" ") ||
      names.split(" ").some((k) => !Object.hasOwn(o, k))
    )
      throw Error("Invalid " + what + " fields.");
  };
  const check = (value, message) => {
    if (!value) throw Error(message);
  };
  const utf8 = new TextEncoder();
  const MB = 1024 * 1024;
  const maxBytes = 24 * MB;
  const idPattern = /^[a-zA-Z0-9][A-Za-z0-9_.-]{0,62}$/;
  const archiveName = /^[a-z0-9][a-z0-9_.-]{0,62}$/;
  const isDigest = (value) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
  const validName = (s) => typeof s === "string" && idPattern.test(s) && !s.endsWith(".");
  function label(v, max = 160) {
    return (
      typeof v === "string" &&
      v.length <= max &&
      !/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]/.test(v)
    );
  }
  function checkLabel(value, name, max = 160) {
    check(
      label(value, max),
      `Check the ${name}. Use at most ${max} characters and avoid control characters.`,
    );
  }
  function validateReceipt(o) {
    fields(o, "schema run site revision epoch subject fingerprint flags", "site receipt");
    check(o.schema === "rover-site-receipt-v1", "Unsupported site receipt.");
    for (let k of ["run", "site", "subject"])
      check(validName(o[k]) && archiveName.test(o[k]), "Invalid archive " + k + ".");
    for (let k of ["revision", "epoch"])
      check(Number.isSafeInteger(o[k]) && o[k] >= 1, "Invalid " + k + ".");
    check(isDigest(o.fingerprint), "Invalid visit fingerprint.");
    check(
      Array.isArray(o.flags) &&
        o.flags.length <= 128 &&
        o.flags.every((v) => typeof v === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(v)),
      "Invalid visit flags.",
    );
    return o;
  }
  async function digest(text) {
    if (!globalThis.crypto?.subtle)
      throw Error("Use a current browser with local SHA-256 support.");
    const bytes = utf8.encode(text);
    return Array.from(
      new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes)),
      (v) => v.toString(16).padStart(2, "0"),
    ).join("");
  }
  function decode(bytes) {
    return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
  }
  function newProject(run, simulation = false) {
    check(
      validName(run),
      "Give the run an ID using only letters, digits, dots, underscores or dashes.",
    );
    return {
      schema: "cu-science-review-v1",
      run,
      origin: simulation ? "simulation" : "user",
      samples: [],
      cache: null,
    };
  }
  function sample(values = {}) {
    return {
      id: "",
      site: "",
      container: "",
      slot: "",
      handoff: "",
      depthCm: null,
      depthEvidence: "",
      reason: "",
      notes: "",
      receipt: null,
      scans: [],
      ...values,
    };
  }
  function metadata(raw = {}) {
    return {
      id: "",
      capturedAt: "",
      instrument: "",
      positionSource: "unknown",
      positionMm: null,
      settings: "",
      dark: "",
      reference: "",
      ...raw,
    };
  }
  function validateSample(s, run) {
    fields(
      s,
      "id site container slot handoff depthCm depthEvidence reason notes receipt scans",
      "sample",
    );
    check(
      validName(s.id) && validName(s.site),
      "Sample and site need short IDs. Start with a letter or digit, then use letters, digits, dots, underscores or dashes.",
    );
    checkLabel(s.container, "cuvette ID");
    checkLabel(s.slot, "handoff slot");
    checkLabel(s.handoff, "arm handoff record");
    checkLabel(s.depthEvidence, "depth evidence");
    checkLabel(s.reason, "site rationale", 600);
    checkLabel(s.notes, "science notes", 3000);
    check(
      s.depthCm === null || (Number.isFinite(s.depthCm) && s.depthCm >= 0),
      "Depth must be nonnegative or unknown.",
    );
    if (s.receipt !== null) {
      validateReceipt(s.receipt);
      check(
        s.receipt.run === run && s.receipt.site === s.site,
        "Receipt run or site does not match this sample.",
      );
    }
    check(Array.isArray(s.scans) && s.scans.length <= 100, "A sample supports up to 100 readings.");
  }
  function validateMetadata(info) {
    fields(
      info,
      "id capturedAt instrument positionSource positionMm settings dark reference",
      "reading",
    );
    check(validName(info.id), "Use a short reading ID.");
    checkLabel(info.capturedAt, "capture time");
    checkLabel(info.instrument, "instrument ID");
    checkLabel(info.dark, "dark record ID");
    checkLabel(info.reference, "reference record ID");
    checkLabel(info.settings, "settings note", 600);
    check(
      ["unknown", "commanded", "measured"].includes(info.positionSource),
      "Unknown position source.",
    );
    check(
      info.positionSource === "unknown"
        ? info.positionMm === null
        : Number.isFinite(info.positionMm),
      "Record a position in mm only with its source.",
    );
    if (info.capturedAt) {
      check(
        /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(info.capturedAt) &&
          Number.isFinite(Date.parse(info.capturedAt)) &&
          new Date(info.capturedAt).toISOString().replace(".000Z", "Z") === info.capturedAt,
        "Use a UTC time like 2026-01-01T00:00:00Z or leave it blank.",
      );
    }
  }
  // Cache only immutable, previously verified file contents on a live scan.
  // Every reopened packet, replaced string and cloned record is checked anew.
  // Metadata stays editable and is validated on every pass.
  const verified = new WeakMap();
  function validateScanInfo(name, info) {
    validateMetadata(info);
    check(
      label(name, 255) && name.trim() && !/[\/\\\r\n\t]/.test(name),
      "Use an ordinary filename without path separators.",
    );
  }
  async function reading(name, text, info) {
    validateScanInfo(name, info);
    const attrs = T.inspect(text);
    const sha256 = await digest(text);
    const scan = { name, text, info, ...attrs, sha256 };
    verified.set(scan, { text, attrs, sha256 });
    return scan;
  }
  async function validateProject(p) {
    fields(p, "schema run origin samples cache", "project");
    check(
      p.schema === "cu-science-review-v1" &&
        validName(p.run) &&
        ["simulation", "user"].includes(p.origin),
      "Unsupported project type or run ID.",
    );
    check(
      Array.isArray(p.samples) && p.samples.length <= 48,
      "A project supports up to 48 samples.",
    );
    const sampleIds = new Set(),
      seen = new Set();
    let bytes = 0,
      rows = 0;
    for (let s of p.samples) {
      validateSample(s, p.run);
      check(!sampleIds.has(s.id), "Duplicate sample ID.");
      sampleIds.add(s.id);
      const scanIds = new Set();
      for (let scan of s.scans) {
        fields(scan, "name text info kind unit rows bytes sha256", "reading file");
        validateScanInfo(scan.name, scan.info);
        const text = scan.text;
        const stored = verified.get(scan);
        const cached = stored && stored.text === text;
        const attrs = cached ? stored.attrs : T.inspect(text);
        for (let key in attrs)
          check(attrs[key] === scan[key], "Trace metadata disagrees with the file.");
        bytes += attrs.bytes;
        rows += attrs.rows;
        check(
          bytes <= 16 * MB && rows <= 500000,
          "Start another project after 16 MiB or 500,000 total data rows.",
        );
        check(!scanIds.has(scan.info.id), "Duplicate reading ID for this sample.");
        scanIds.add(scan.info.id);
        const sha256 = cached ? stored.sha256 : await digest(text);
        check(
          scan.text === text && sha256 === scan.sha256,
          "Reading bytes do not match the recorded checksum.",
        );
        if (!cached) verified.set(scan, { text, attrs, sha256 });
        check(
          !seen.has(scan.sha256),
          "This exact trace file is already linked. Keep one record for identical bytes.",
        );
        seen.add(scan.sha256);
      }
    }
    if (p.cache !== null) {
      const c = p.cache;
      fields(c, "id sampleId massG state note", "return record");
      check(
        validName(c.id) && (c.sampleId === "" || sampleIds.has(c.sampleId)),
        "Check the return ID and linked sample.",
      );
      check(
        c.massG === null || (Number.isFinite(c.massG) && c.massG >= 0),
        "Mass must be nonnegative or unknown.",
      );
      check(
        ["unknown", "recorded", "sealed", "returned", "handed over"].includes(c.state),
        "Check the return status.",
      );
      checkLabel(c.note, "return note", 900);
    }
    return p;
  }

  // Stable with respect to object key order. Arrays preserve capture order.
  // Sort metadata objects only. One stringify traversal avoids building and
  // joining a second copy of every spectrum at each nested array/object.
  function canonical(project) {
    return JSON.stringify(project, (_, value) => {
      if (!value || typeof value !== "object" || Array.isArray(value)) return value;
      const sorted = {};
      for (const key of Object.keys(value).sort()) sorted[key] = value[key];
      return sorted;
    });
  }

  function fitsPacket(text) {
    if (text.length > maxBytes) return false;
    // TextEncoder needs at most three bytes per UTF-16 code unit. In the
    // uncertain range, only non-ASCII content can require an exact count.
    return (
      text.length * 3 <= maxBytes ||
      !/[^\x00-\x7f]/.test(text) ||
      utf8.encode(text).length <= maxBytes
    );
  }
  function packetText(project, sha256) {
    const text =
      JSON.stringify({ format: "rover-science-packet-1", sha256, project }, null, 2) + "\n";
    check(fitsPacket(text), "Project exceeds 24 MiB after JSON encoding.");
    return text;
  }
  async function checkSave(p) {
    await validateProject(p);
    // Check the exact eventual packet size without hashing the whole project
    // just to discard the result of a metadata edit.
    packetText(p, "0".repeat(64));
  }
  async function serialize(p) {
    await validateProject(p);
    return packetText(p, await digest(canonical(p)));
  }
  async function deserialize(text) {
    check(typeof text === "string" && fitsPacket(text), "Expected a project under 24 MiB.");
    const packet = JSON.parse(text);
    fields(packet, "format sha256 project", "review file");
    check(
      packet.format === "rover-science-packet-1" && isDigest(packet.sha256),
      "Use a saved review JSON.",
    );
    const p = await validateProject(packet.project);
    check(
      (await digest(canonical(p))) === packet.sha256,
      "The project checksum differs. Reopen the original review.",
    );
    return p;
  }

  function issues(s) {
    const missing = [];
    for (const kind of ["absorbance", "intensity"])
      if (!s.scans.some((t) => t.kind === kind)) missing.push("Missing " + kind);
    if (!s.container.trim()) missing.push("Cuvette unknown");
    if (!s.slot.trim()) missing.push("Handoff slot unknown");
    if (!s.handoff.trim()) missing.push("No arm handoff");
    if (!s.reason.trim()) missing.push("Site rationale missing");
    if (s.depthCm === null || !s.depthEvidence.trim()) missing.push("Depth evidence incomplete");
    if (!s.receipt) missing.push("No site receipt");
    else for (const flag of s.receipt.flags) missing.push("Site · " + flag);
    if (s.scans.some((t) => !t.info.capturedAt)) missing.push("Missing capture time");
    if (s.scans.some((t) => t.info.positionSource !== "measured"))
      missing.push("Position unconfirmed");
    if (s.scans.some((t) => !t.info.instrument.trim() || !t.info.settings.trim()))
      missing.push("Instrument context incomplete");
    if (
      s.scans.some(
        (t) => t.kind === "absorbance" && (!t.info.reference.trim() || !t.info.dark.trim()),
      )
    )
      missing.push("Absorbance reference incomplete");
    return missing;
  }

  const api = Object.freeze({
    maxBytes,
    decode,
    digest,
    newProject,
    sample,
    metadata,
    reading,
    validateMetadata,
    validateSample,
    validateReceipt,
    validateProject,
    checkSave,
    serialize,
    deserialize,
    issues,
  });
  if (typeof module === "object" && module.exports) module.exports = api;
  else globalThis.RoverProject = api;
})();

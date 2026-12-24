"""Standalone field-review page with archive fingerprints and explicit gaps."""

import base64
from html import escape

import cv2 as cv
import numpy as np

from .quality import VIEWS, ROLES


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#edece7;color:#202e32;font:16px/1.55 system-ui,sans-serif}
main{max-width:1140px;margin:auto;padding:46px 28px}article{margin:32px 0;padding:32px;background:#fff;border-top:5px solid #245a56}
header,section{display:flex;align-items:baseline;justify-content:space-between;gap:16px;flex-wrap:wrap}
h1,h2,h3,p{margin:0 0 14px}h1{font-size:clamp(28px,4vw,50px);letter-spacing:-.04em}h2{font-size:28px}
h3{margin-top:26px}small,th,.tag{font-weight:650;font-size:12px;letter-spacing:.08em;text-transform:uppercase}
small,summary,.ok{color:#156555}.bad{color:#983321}.tag{display:inline-block;padding:5px 11px;background:#e6f1ed}
.bad.tag{background:#ffebdc}.figs,.stats{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(165px,1fr))}
.stats>div{padding:15px;background:#f4f5f3;overflow-wrap:anywhere}b{display:block;font-size:19px}
figure{margin:0}figcaption,p{font-size:14px;color:#42565b}img{width:100%;display:block;border-radius:2px}
figcaption{margin-top:5px}.compass{display:grid;grid-template-columns:repeat(4,1fr);font:12px monospace;color:#42565b}
.compass span{padding:4px;border-left:1px solid #819396}table{border-collapse:collapse;width:100%;text-align:left;font-size:13px}
th,td{padding:9px 7px;border-bottom:1px solid #deded9}code{font:12px monospace;overflow-wrap:anywhere}
td code{font-size:11px}summary{cursor:pointer}details{margin-top:20px}.scroll{overflow-x:auto}
@media(max-width:620px){main{padding:24px 12px}article{padding:16px}.figs{grid-template-columns:repeat(2,1fr)}}
@media print{body,main,article{background:white;margin:0;padding:4px}article+article{break-before:page}details{display:none}h1{font-size:28px}h2{font-size:21px}.stats>div{padding:7px}h3{margin:6px 0}}
"""


def val(x, places=None):
    if x is None or x == "":
        return "Missing"
    if places is not None and type(x) in (float, int):
        return f"{x:.{places}f}"
    return escape(str(x))


def image(record, role):
    if role not in record.assets:
        return '<div class="bad">Missing</div>'
    raw = record.assets[role]
    decoded = cv.imdecode(
        np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
    )
    if decoded is None:
        raise ValueError("invalid_preview")
    limit = 1536 if role == "panorama" else 640
    if decoded.shape[1] > limit:
        decoded = cv.resize(
            decoded,
            (limit, round(decoded.shape[0] * limit / decoded.shape[1])),
            interpolation=cv.INTER_AREA,
        )
    ok, buf = cv.imencode(".jpg", decoded, [cv.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("preview_encode")
    data = base64.b64encode(buf).decode("ascii")
    return f'<img alt="{escape(role)} preview" src="data:image/jpeg;base64,{data}">'


def instrument(record):
    info = record.manifest["quality"].get("ambient", {})
    if "instrument" not in info:
        if "ambient" in record.assets:
            return "<p>Ambient value supplied with the visit. No original logger counts or reference checks provided.</p>"
        return ""
    from .ambient import unpack
    from ..records import parse

    data = info["instrument"]
    model = data["fit"]
    derived = data["derived"]
    rows = parse(unpack(parse(record.assets["ambient"]))[1])["samples"]
    parts = ["<h3>Ambient logger</h3>"]
    if info["flags"]:
        parts.append(
            '<p class="bad">Value withheld. Diagnostic readings below cannot be used as a measurement.</p>'
        )
    else:
        parts.append(
            "<p>The reported value is the median of the last five readings. The ± term is one combined standard uncertainty under the static fixture model.</p>"
        )
    parts.append(
        f"<p>{data['samples']} readings · Peak delivery delay {val(data['peak_delay_ms'])} ms · Boot {val(data['boot'])} · Reference {val(model['reference'])}</p>"
    )
    if "estimators_c" in derived:
        z = derived["estimators_c"]
        parts.append(
            '<div class="stats">'
            + "".join(
                f"<div><small>{title}</small><b>{val(z[k], 3)} °C</b></div>"
                for title, k in (
                    ("Latest", "raw"),
                    ("Median of five", "median5"),
                    ("Smoothed", "ema"),
                )
            )
            + "</div>"
        )
    if "checks" in model:
        parts.append(
            f"<p>Fitted response {val(model['offset_count'], 2)} counts at 0 °C with gain {val(model['counts_per_c'], 3)} counts/°C.</p>"
        )
        parts.append(
            '<div class="scroll"><table><tr><th>Reference °C</th><th>Before error °C</th><th>After error °C</th><th>Change °C</th></tr>'
        )
        for p in model["checks"]:
            parts.append(
                "<tr>"
                + "".join(
                    f"<td>{val(p[k], 3)}</td>"
                    for k in ("reference_c", "before_c", "after_c", "change_c")
                )
                + "</tr>"
            )
        parts.append("</table></div>")
    if "components_c" in derived:
        items = " · ".join(
            f"{escape(k.replace('_', ' '))} {v:.4f}"
            for k, v in sorted(derived["components_c"].items())
        )
        parts.append(f"<p>Standard uncertainty terms in °C<br>{items}</p>")
    parts.append(
        '<details><summary>View logger counts and timing</summary><div class="scroll"><table><tr><th>Sequence</th><th>Time (ms)</th><th>Delay (ms)</th><th>Counts</th><th>Status</th><th>Flags</th></tr>'
    )
    faults = {item["index"]: item["flags"] for item in data["rejected"]}
    for j, r in enumerate(rows):
        values = [
            r["sequence"],
            r["ms"],
            r["received_ms"] - r["ms"],
            r["count"],
            r["status"],
            ", ".join(faults.get(j, [])) or "—",
        ]
        parts.append("<tr>" + "".join(f"<td>{val(v)}</td>" for v in values) + "</tr>")
    parts.append("</table></div></details>")
    return "".join(parts)


def section(record):
    m = record.manifest
    quality = m["quality"]
    flags = m["flags"]
    position = quality.get("fix", {}).get("values", {})
    ambient = quality.get("ambient", {}).get("values", {})
    status = (
        '<span class="tag ok">All checks present</span>'
        if not flags
        else f'<span class="tag bad">{len(flags)} flagged</span>'
    )
    parts = [
        f"""<article><header><h2>{val(m["site"])} &nbsp; {status}</h2><small>{val(m["subject"])} · Revision {m["revision"]}</small></header>
        <p>Run {val(m["run"])} · Epoch {m["epoch"]} · {val(m["profile"])} · Reviewer {val(m["operator"])}</p>"""
    ]
    if flags:
        parts.append('<p class="bad">' + " · ".join(map(val, flags)) + "</p>")
    stats = [
        (
            "Latitude / longitude",
            val(position.get("latitude_deg"), 6)
            + "°<br>"
            + val(position.get("longitude_deg"), 6)
            + "°",
        ),
        (
            "Elevation",
            val(position.get("elevation_m"), 2) + " m<br>" + val(position.get("datum")),
        ),
        (
            "Reported accuracy",
            "H "
            + val(position.get("horizontal_accuracy_m"), 2)
            + " m<br>V "
            + val(position.get("vertical_accuracy_m"), 2)
            + " m",
        ),
        (
            "Ambient",
            val(ambient.get("value"), 2)
            + " ± "
            + val(ambient.get("uncertainty"), 2)
            + " "
            + val(ambient.get("unit"))
            + "<br>"
            + val(ambient.get("quality")),
        ),
    ]
    parts.append(
        '<div class="stats">'
        + "".join(
            f"<div><small>{title}</small><b>{content}</b></div>"
            for title, content in stats
        )
        + "</div>"
    )
    parts.append(instrument(record))
    parts.append("<h3>Directional coverage</h3>")
    if "panorama" in record.assets:
        parts.append(
            '<div class="compass"><span>N 0°</span><span>E 90°</span><span>S 180°</span><span>W 270°</span></div>'
            + image(record, "panorama")
        )
        parts.append(
            "<p>Derived cylindrical preview from the recorded headings. Assumes a level camera and shared optical center. Review the originals for parallax.</p>"
        )
    else:
        parts.append('<p class="bad">Incomplete coverage. Panorama withheld.</p>')
    parts.append('<div class="figs">')
    for role in VIEWS:
        scale = quality.get(role, {}).get("card_m_per_px")
        detail = (
            "Scale missing" if scale is None else f"{1000 * scale:.2f} mm/px at card"
        )
        parts.append(
            f"<figure>{image(record, role)}<figcaption>{role.title()} · {detail}</figcaption></figure>"
        )
    parts.append(
        '</div><h3>Evidence checks</h3><div class="scroll"><table><tr><th>Capture</th><th>Time (ms)</th><th>Source</th><th>Heading / reference</th><th>Checks</th></tr>'
    )
    for role in ROLES:
        meta = m["captures"].get(role, {})
        issues = quality.get(role, {}).get("flags", ["missing"])
        heading = (
            "—"
            if role not in VIEWS[:4]
            else f"{val(meta.get('heading_deg'))}° / {val(meta.get('reference_deg'))}°"
        )
        parts.append(
            f'<tr><td>{role}</td><td>{val(meta.get("ms"))}</td><td>{val(meta.get("source"))}</td><td>{heading}</td><td class="{"bad" if issues else "ok"}">{", ".join(map(val, issues)) if issues else "Present"}</td></tr>'
        )
    parts.append(
        "</table></div><details><summary>Review file digests and calibration</summary>"
    )
    parts.append(
        f"<p>Camera {val(m['camera']['camera'])} · {val(m['camera']['version'])} · {val(m['camera']['hfov_deg'])}° horizontal field of view · Probe {val(ambient.get('sensor'))} · {val(ambient.get('calibration'))}</p>"
    )
    for key, ref in sorted(m["assets"].items()):
        parts.append(
            f"<p>{escape(key)} · {ref['bytes']} bytes<br><code>{ref['sha256']}</code></p>"
        )
    parts.append(
        f"</details><p>Manifest SHA-256 &nbsp; <code>{record.fingerprint}</code></p></article>"
    )
    return "".join(parts)


def html(records):
    if not records or len(
        {
            (r.manifest["run"], r.manifest["site"], r.manifest["revision"])
            for r in records
        }
    ) != len(records):
        raise ValueError("empty_or_duplicate_visits")
    synthetic = all(r.manifest["profile"] == "inert-landscape" for r in records)
    label = "Generated reference exercise" if synthetic else "Offline review"
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
    <title>Rover site log</title><style>{STYLE}</style></head><body><main>
    <small>{label} · {len(records)} visits</small><h1>Rover site log</h1>
    <p>Preview images are compressed. The archive retains original bytes. A complete record indicates that these software checks passed. It does not establish survey accuracy or instrument suitability.</p>
    {"".join(section(r) for r in records)}</main></body></html>"""
    return page.encode("utf8")

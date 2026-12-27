"""The local JavaScript refit must agree with every independent Python prediction."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from tools.science_review import build
from . import archive, study


def test_require_training_split_and_verified_coastal_source(tmp_path):
    with pytest.raises(ValueError, match="requires"):
        build.build(tmp_path / "no.html", coastal=Path(__file__))
    with pytest.raises(ValueError, match="unchanged"):
        build.coastal_data(Path(__file__), {})


def test_external_refit_matches_all_702_predictions_and_ignores_2025_labels(tmp_path):
    env = ("ROVER_STREAM_EXAMPLES", "ROVER_STREAM_SOURCES", "ROVER_COASTAL_CSV")
    if not all(os.getenv(e) for e in env) or not shutil.which("node"):
        pytest.skip("Needs Node.js and the two source archives with the Harvard Forest export")
    streams, source, coastal = [Path(os.environ[e]) for e in env]
    training = json.loads(streams.read_bytes())
    data = archive.read(coastal)
    report, outputs = study.evaluate(study.forest.read(source), data)
    rows = build.coastal_data(coastal, report)
    assert len(rows) == 234 and all(len(r["values"]) == 451 for r in rows)
    assert all(set(r) == {"campaign", "station", "date", "lab", "values"} for r in rows)
    html = tmp_path / "comparison.html"
    build.build(html, streams=streams, coastal=coastal, soil=False)
    assert '"coastal":[' in html.read_text(encoding="utf8")
    script = """
      const lib = require(process.argv[1]);
      const {forest, curves} = JSON.parse(require("node:fs").readFileSync(0,"utf8"));
      const predict = lib.transfer(forest);
      for (const row of forest) if (row.date >= "2025-01-01") {
        row.values.fill(NaN); row.lab = NaN;
      }
      const replay = lib.transfer(forest);
      const results = curves.map(predict);
      require("node:assert/strict").deepEqual(results, curves.map(replay));
      process.stdout.write(JSON.stringify(results));
    """
    actual = json.loads(
        subprocess.run(
            ["node", "-e", script, str(build.HERE / "stream_fit.js")],
            input=json.dumps({"forest": training["rows"], "curves": [r["values"] for r in rows]}),
            text=True,
            check=True,
            capture_output=True,
            timeout=30,
        ).stdout
    )
    expected = list(study.predictions(data, outputs))
    assert len(actual) == len(expected)
    for row, truth in zip(rows, expected):
        assert (row["campaign"], row["station"], row["lab"]) == (
            truth["campaign"],
            truth["station"],
            truth["lab_mg_l"],
        )
    for method in ("uv254", "pls2", "post_zero"):
        diff = np.array([abs(a[method] - b[method]) for a, b in zip(actual, expected)])
        print(method, "maximum browser difference", diff.max())
        assert diff.max() < 1e-9

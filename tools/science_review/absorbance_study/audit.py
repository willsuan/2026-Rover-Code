"""Exploratory label-direction and model sensitivity check on development data."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import models, study
else:
    import models
    import study


def audit(path):
    nm, x, y, _ = study.load(path)
    dev = (y > 0).sum(1) <= 2
    rows = np.flatnonzero(dev) + 2
    x, y = x[dev], y[dev]
    pure = x[[np.argmax(column) for column in y.T]]
    labels = np.asarray(study.CHANNELS)
    folds = list(models.pair_folds(y))
    flagged = np.zeros(len(y), dtype=bool)
    checks = []
    for _, test in folds:
        a, b = np.where((y[test] > 0).any(axis=0))[0]
        contrast = pure[a] - pure[b]
        direction = np.dot(y[test, a] - y[test, a].mean(), x[test])
        cosine = np.dot(direction, contrast) / (
            np.linalg.norm(direction) * np.linalg.norm(contrast)
        )
        if cosine < 0:
            flagged |= test
        checks.append(
            dict(
                rows=rows[test].tolist(),
                contrast=labels[a] + " - " + labels[b],
                cosine=float(cosine),
            )
        )
    # Only an exploratory sensitivity calculation. Never change labels or
    # use these exclusions to present another evaluation on the challenge rows.
    candidate = models.Candidate("Single standards")
    pred = models.predict(candidate, nm, x, y, x)
    binary = (y > 0).sum(1) == 2
    errors = np.abs(pred - y)
    share = float(errors[flagged].sum() / errors[binary].sum())
    scores = {}
    for method in models.candidates():
        diffs = []
        for train, test in folds:
            if flagged[test].any():
                continue
            train = train & ~flagged
            est = models.predict(method, nm, x[train], y[train], x[test])
            diffs.append(np.abs(est - y[test]))
        scores[method] = float(np.concatenate(diffs).mean()) * 100
    winner = min(scores, key=scores.get)
    return dict(
        pairs=checks,
        flagged=rows[flagged].tolist(),
        error_share=share,
        sensitivity_choice=winner._asdict(),
        sensitivity_mae=scores[winner],
        remaining_standards_mae=scores[candidate],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workbook", type=Path)
    print(json.dumps(audit(p.parse_args().workbook), indent=2, allow_nan=False))

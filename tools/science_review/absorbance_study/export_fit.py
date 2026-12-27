"""Export training-only coefficients for the educational browser comparison.

The browser evaluates the selected estimators again on user-chosen held rows.
No arbitrary uploads are interpreted by this closed-world model.
"""

import numpy as np

if __package__:
    from .models import background, pls, single_basis
else:
    from models import background, pls, single_basis


def frozen(nm, x, y, choices):
    """Only single and binary development rows may enter this export."""
    if not np.all(np.isin((y > 0).sum(axis=1), (1, 2))):
        raise ValueError("only development rows are permitted")
    models = {}
    for label, candidate in choices.items():
        data = background(nm, x) if candidate.detrend else x
        x0, y0 = data.mean(0), y.mean(0)
        xc, yc = data - x0, y - y0
        result = {"detrend": candidate.detrend}
        if label == "Nearest angle":
            result.update(rows=data.tolist(), labels=y.tolist())
        elif label == "Single standards":
            result.update(basis=single_basis(data, y).tolist(), offset=np.zeros(len(nm)).tolist())
        elif label == "Forward fit":
            weights = np.linalg.lstsq(np.c_[np.ones(len(y)), y], data, rcond=None)[0]
            result.update(basis=weights[1:].tolist(), offset=weights[0].tolist())
        elif label in ("Ridge", "PLS"):
            if label == "Ridge":
                gram = np.dot(xc, xc.T)
                scale = np.linalg.eigvalsh(gram)[-1] * candidate.setting
                dual = np.linalg.solve(gram + scale * np.eye(len(xc)), yc)
                coef = np.dot(xc.T, dual)
            else:
                # Evaluating a centered linear fit on the canonical basis gives
                # its coefficient matrix, including every deflation step.
                coef = pls(xc, yc, np.eye(len(nm)), candidate.setting)
            result.update(weights=coef.T.tolist(), intercept=(y0 - np.dot(x0, coef)).tolist())
        else:
            raise ValueError("unknown model")
        models[label] = result
    return {"models": models, "standards": single_basis(x, y).tolist()}

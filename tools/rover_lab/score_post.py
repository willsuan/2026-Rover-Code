"""Score saved post observations against an independently measured reference.

This process never runs the observer. It reads the entire run to bind results
to the same bytes. The output describes one stationary setup, not field readiness.
"""

import argparse
from collections import Counter
import json
from math import dist, isfinite
from pathlib import Path
import sys

from post_dataset import dataset, digest, parse


FORMAT = 'post-survey-v1'
TOLERANCE_M = 0.10
IDENTITY = ('run', 'epoch', 'frame', 'calibration', 'marker_id')


def _label(value):
    if type(value) is not str or not value.strip():
        raise ValueError('missing label')
    return value


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError('expected a finite scalar')
    return value


def _point(value):
    if type(value) is not list or len(value) != 3 or _number(value[2]) <= 0:
        raise ValueError('expected an optical point in front of the camera')
    return [_number(v) for v in value]


def _check(actual, expected):
    # Avoid confusing a JSON boolean or a rounded float with an integer stamp.
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError('unmatched identity, timestamp, digest or sample order')


def _open(folder):
    spec, run_sha, samples = dataset(folder)
    if 'fixture' in spec or spec['format'] != 'rectified-axial-metres-v1':
        raise ValueError('expected an observation-only run')
    keys = {k: spec[k] for k in IDENTITY}
    for k in ('run', 'frame', 'calibration'):
        _label(keys[k])
    if (type(keys['epoch']) is not int or keys['epoch'] < 1 or
            type(keys['marker_id']) is not int or not 0 <= keys['marker_id'] < 50):
        raise ValueError('invalid run identity')
    return dict(**keys, run_sha256=run_sha), samples, _label(spec['serial'])


def template(folder):
    identity, samples, serial = _open(folder)
    labels = [dict(sample=row['sample'], frame_sha256=stamp, group='', expect='',
                   optical_m=None, uncertainty_m=None) for row, _, stamp in samples]
    return dict(format=FORMAT, **identity, origin='synthetic' if serial == 'simulated_camera' else '',
                setup='', survey_revision='', labels=labels)


def _score(label, result):
    expected = label['expect']
    if expected == 'point':
        ref = _point(label['optical_m'])
        bound = _number(label['uncertainty_m'])
        if bound < 0:
            raise ValueError('negative survey bound')
    elif expected == 'reject':
        if label['optical_m'] is not None or label['uncertainty_m'] is not None:
            raise ValueError('reject label may not have a survey point')
    else:
        raise ValueError('expected a point or reject label')
    actual = result['status']
    row = dict(sample=result['sample'], group=_label(label['group']), expect=expected,
               status=actual, error_m=None, upper_m=None)
    if actual == 'REFUSED':
        if 'optical_m' in result:
            raise ValueError('refused record contains a position')
        row.update(reason=_label(result['reason']), outcome='miss' if expected == 'point'
                   else 'correct_rejection')
    elif actual == 'OBSERVED':
        if 'reason' in result:
            raise ValueError('observed record contains a refusal reason')
        point = _point(result['optical_m'])
        if expected == 'reject':
            row.update(outcome='false_accept')
        else:
            error = dist(ref, point)
            upper = _number(error + bound)
            row.update(error_m=error, upper_m=upper,
                       outcome='within' if upper <= TOLERANCE_M else 'outside')
    else:
        raise ValueError('unrecognized observation status')
    return row


def _p95(values):
    if not values:
        return None
    s = sorted(values)
    # Linear interpolation, with the same convention as numpy.quantile.
    pos = .95 * (len(s)-1)
    lo = int(pos)
    return s[lo] + (pos-lo) * (s[min(lo+1, len(s)-1)] - s[lo])


def _summary(rows):
    counts = Counter(r['outcome'] for r in rows)
    pos = sum(r['expect'] == 'point' for r in rows)
    accepted = [r for r in rows if r['error_m'] is not None]
    return dict(
        positives=pos, negatives=len(rows)-pos, accepted_positives=len(accepted),
        within=counts['within'], outside=counts['outside'], missed=counts['miss'],
        false_accepted=counts['false_accept'], correct_rejections=counts['correct_rejection'],
        within_fraction=counts['within']/pos if pos else None,
        coverage=len(accepted)/pos if pos else None,
        p95_accepted_error_m=_p95([r['error_m'] for r in accepted]),
        p95_accepted_upper_m=_p95([r['upper_m'] for r in accepted]),
        refusal_reasons=dict(Counter(r['reason'] for r in rows if 'reason' in r)),
    )


def evaluate(folder, receipts, survey):
    identity, samples, serial = _open(folder)
    predictions = [parse(line) for line in receipts.splitlines()]
    reference = parse(survey)
    _check(reference['format'], FORMAT)
    if reference['origin'] not in ('synthetic', 'recording'):
        raise ValueError('state whether the run is synthetic or recorded')
    if serial == 'simulated_camera' and reference['origin'] != 'synthetic':
        raise ValueError('known synthetic input cannot be scored as a recording')
    for key, value in identity.items():
        _check(reference[key], value)
    labels = reference['labels']
    if type(labels) is not list or len(labels) != len(predictions):
        raise ValueError('need one reference per prediction')
    rows = []
    for i, (sample, _, stamp) in enumerate(samples):
        if i >= len(labels):
            raise ValueError('missing observation')
        label, result = labels[i], predictions[i]
        for obj in (result, label):
            _check(obj['sample'], sample['sample'])
            _check(obj['frame_sha256'], stamp)
        for k in ('image_ns', 'depth_ns', 'use_ns'):
            _check(result[k], sample[k])
        for k in ('epoch', 'frame', 'calibration'):
            _check(result['source_' + k], sample[k])
        for k, value in identity.items():
            _check(result[k], value)
        rows.append(_score(label, result))
    if len(rows) != len(labels):
        raise ValueError('unexpected extra samples')
    groups = sorted({r['group'] for r in rows})
    return dict(**identity, setup=_label(reference['setup']), origin=reference['origin'],
                survey_revision=_label(reference['survey_revision']),
                survey_sha256=digest(survey), receipts_sha256=digest(receipts),
                tolerance_m=TOLERANCE_M, all=_summary(rows),
                by_group={g: _summary([r for r in rows if r['group'] == g]) for g in groups},
                rows=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--template', action='store_true')
    p.add_argument('--receipts', type=Path)
    p.add_argument('--survey', type=Path)
    args = p.parse_args(argv)
    if args.template:
        if args.receipts or args.survey:
            p.error('use --template alone')
    elif not (args.receipts and args.survey):
        p.error('provide both --receipts and --survey')
    try:
        result = (template(args.directory) if args.template else
                  evaluate(args.directory, args.receipts.read_bytes(), args.survey.read_bytes()))
        encoded = json.dumps(result, allow_nan=False, indent=2)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        print('Invalid comparison:', exc, file=sys.stderr)
        return 2
    print(encoded)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

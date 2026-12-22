"""Read a complete, trusted, immutable practice run. No image or survey processing."""

import hashlib
import json
from pathlib import Path


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError('duplicate JSON key')
    return obj


def _invalid(text):
    raise ValueError('nonfinite JSON number ' + text)


def parse(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def dataset(folder):
    """Hash the exact bytes decoded. Only keep one image archive at a time."""
    root = Path(folder).resolve()
    raw = (root / 'run.json').read_bytes()
    spec = parse(raw)
    rows = spec['observations']
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected at least one observation')

    def samples():
        seen = set()
        files = set()
        for row in rows:
            sample = row['sample']
            if not isinstance(sample, str) or not sample.strip() or sample in seen:
                raise ValueError('invalid or repeated sample ID')
            seen.add(sample)
            name = row['file']
            path = (root / name).resolve()
            if path.parent != root or path.suffix != '.npz' or name != path.name:
                raise ValueError('expected a local .npz filename')
            if name in files:
                raise ValueError('reused frame file')
            files.add(name)
            payload = path.read_bytes()
            yield row, payload, digest(payload)

    return spec, digest(raw), samples()

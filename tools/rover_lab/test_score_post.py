"""Regression checks for receipt binding, complete accounting and uncertainty."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from make_post_fixture import config, frame, render
from post_replay import replay
from score_post import evaluate, main, template


def encode(value):
    return json.dumps(value).encode()


class ScoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.run = self.root / 'run.json'
        spec = config()
        del spec['fixture']
        for i in range(4):
            row = frame(i)
            gray, z = render(i, marker_id=None if i in (1, 2) else 1)
            np.savez(self.root / row['file'], gray=gray, z_m=z)
            spec['observations'].append(row)
        self.run.write_bytes(encode(spec))
        self.pred = replay(self.root)
        self.ref = template(self.root)
        self.ref.update(setup='synthetic_A', origin='synthetic', survey_revision='v1')
        for i, label in enumerate(self.ref['labels']):
            if i < 2:
                label.update(group='visible', expect='point',
                             optical_m=[0, 0, 1.3125], uncertainty_m=0.005)
            else:
                label.update(group='negative', expect='reject')

    def lines(self):
        return b'\n'.join(map(encode, self.pred)) + b'\n'

    def result(self):
        return evaluate(self.root, self.lines(), encode(self.ref))

    def test_complete_denominators(self):
        stats = self.result()
        self.assertEqual(stats['all']['within_fraction'], .5)
        self.assertEqual(stats['all']['coverage'], .5)
        self.assertEqual(stats['all']['false_accepted'], 1)
        self.assertEqual(stats['all']['correct_rejections'], 1)
        self.assertEqual(stats['all']['missed'], 1)
        self.assertIsNone(stats['by_group']['negative']['p95_accepted_error_m'])
        self.assertIsNone(stats['by_group']['negative']['coverage'])
        self.assertEqual(stats, self.result())

    def test_uncertainty_charges_the_full_bound(self):
        self.ref['labels'][0].update(uncertainty_m=.1, optical_m=self.pred[0]['optical_m'])
        self.assertEqual(self.result()['rows'][0]['outcome'], 'within')
        self.ref['labels'][0]['uncertainty_m'] += .0001
        self.assertEqual(self.result()['rows'][0]['outcome'], 'outside')

    def test_no_results_when_frame_changed(self):
        path = self.root / 'frame_000.npz'
        path.write_bytes(path.read_bytes() + b'new')
        with self.assertRaises(ValueError):
            self.result()
        # Recomputing just the prediction hashes still leaves a stale reference.
        self.pred = replay(self.root)
        with self.assertRaises(ValueError):
            self.result()

    def test_no_results_when_calibration_changed(self):
        spec = json.loads(self.run.read_bytes())
        spec['fx'] += 2
        self.run.write_bytes(encode(spec))
        with self.assertRaises(ValueError):
            self.result()

    def test_no_reclassification_or_cross_run_joins(self):
        saved = deepcopy(self.pred)
        for change in (dict(run='B'), dict(status='FIXTURE_MATCH'), dict(image_ns=False),
                       dict(epoch=True), dict(frame_sha256='0'), dict(source_frame='base'),
                       dict(status='REFUSED', reason='late'), dict(optical_m=[0, 0, -1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.pred = deepcopy(saved)
                self.pred[0].update(change)
                self.result()

    def test_incomplete_and_extra_rows(self):
        saved = deepcopy(self.pred)
        for rows in (saved[:-1], saved+[saved[0]], saved[::-1], [saved[1]]+saved[1:]):
            with self.assertRaises(ValueError):
                self.pred = rows
                self.result()
        self.pred = saved[:-1]
        self.ref['labels'].pop()
        with self.assertRaises(ValueError):
            self.result()

    def test_invalid_or_unfilled_survey(self):
        saved = deepcopy(self.ref)
        for change in (dict(expect=''), dict(uncertainty_m=-1), dict(uncertainty_m=True),
                       dict(uncertainty_m=float('nan')), dict(group='  '),
                       dict(optical_m=[1, 2]), dict(optical_m=[1, 2, 0]),
                       dict(expect='reject')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.ref = deepcopy(saved)
                self.ref['labels'][0].update(change)
                self.result()
        self.ref = template(self.root)
        with self.assertRaises(ValueError):
            self.result()

    def test_known_artificial_input_cannot_be_claimed_as_a_recording(self):
        self.ref['origin'] = 'recording'
        with self.assertRaises(ValueError):
            self.result()

    def test_synthetic_arrival_fixture_is_out_of_scope(self):
        self.run.write_bytes(encode(config() | dict(observations=[frame(0)])))
        with self.assertRaises(ValueError):
            template(self.root)

    def test_cli_failure_is_atomic(self):
        ref = self.root / 'truth.json'
        pred = self.root / 'receipts.jsonl'
        ref.write_bytes(encode(self.ref))
        pred.write_bytes(self.lines() + b'{"bad":1, "bad":2}\n')
        args = [str(self.root), '--receipts', str(pred), '--survey', str(ref)]
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            self.assertEqual(main(args), 2)
            self.assertEqual(out.getvalue(), '')
        pred.write_bytes(self.lines())
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(out.getvalue()), self.result())


if __name__ == '__main__':
    unittest.main()

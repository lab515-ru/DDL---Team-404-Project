"""Synthetic fixtures test diagnostics, not experimental results."""
import json
import tempfile
import unittest
from pathlib import Path
from training_diagnostics import read_history, summarize


def record(step, score):
    return {'step': step, 'macro_f1': {'0.6': score},
            'domains': {'a': {'f1': {'0.6': score}}}}


class HistoryTests(unittest.TestCase):
    def read(self, records):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'eval_hist.jsonl'
            path.write_text('\n'.join(json.dumps(row) for row in records))
            return read_history(path)

    def test_improvement(self):
        summary, domains = summarize(self.read([record(1, .4), record(2, .8)]))
        self.assertAlmostEqual(summary['net_change'], .4)
        self.assertEqual(summary['best_observed_step'], 2)
        self.assertAlmostEqual(domains[0]['change'], .4)

    def test_regression(self):
        summary, _ = summarize(self.read([record(1, .8), record(2, .6)]))
        self.assertAlmostEqual(summary['drop_from_best'], .2)
        self.assertAlmostEqual(summary['largest_adjacent_drop'], .2)

    def test_duplicate_step(self):
        with self.assertRaises(ValueError):
            self.read([record(1, .4), record(1, .5)])

    def test_invalid_score(self):
        for value in [float('nan'), 1.2, -0.1, True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.read([record(1, value)])

    def test_empty(self):
        with self.assertRaises(ValueError):
            self.read([])

    def test_domain_change(self):
        second = record(2, .5)
        second['domains']['b'] = {'f1': {'0.6': .2}}
        summary, domains = summarize(self.read([record(1, .4), second]))
        self.assertTrue(summary['domain_set_changed'])
        self.assertEqual(len(domains), 1)


if __name__ == '__main__':
    unittest.main()

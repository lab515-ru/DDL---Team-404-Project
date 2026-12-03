import json
import tempfile
import unittest
from pathlib import Path
from audit import flatten, validate, discover, ratio, scaling_pairs


def sample(run='example'):
    return {'run': run, 'model': 'vit_base_patch16_224', 'world_size': 4,
            'nodes': 1, 'segment_steps': 100, 'segment_wall_s': 36,
            'node_hours_segment': .01, 'gpu_hours_segment': .04,
            'throughput_samples_per_s': 100, 'gpu_util_pct_mean': 50,
            'memory_GB': {'peak_allocated_max_over_ranks': 8},
            'latency_s': {'step_p50': .1, 'step_p95': .2, 'data_wait_fraction': .3}}


class AuditTests(unittest.TestCase):
    def test_valid(self):
        row = flatten(sample(), 'summary.json')
        self.assertEqual(validate(row), [])
        self.assertEqual(row['throughput_per_gpu'], 25)

    def test_missing(self):
        row = flatten({'run': 'empty'}, 'summary.json')
        self.assertIsNone(row['peak_gb'])
        self.assertTrue(validate(row))

    def test_ratio(self):
        for value in (None, 0, -1, float('nan'), True):
            self.assertIsNone(ratio(1, value))

    def test_hours(self):
        s = sample()
        s['gpu_hours_segment'] = 100
        self.assertTrue(any('gpu_hours' in x for x in validate(flatten(s, 'x'))))

    def test_pairs(self):
        rows = [flatten(sample('atang7_scale_g4_' + mode + '_123'), mode)
                for mode in ('on', 'off')]
        self.assertEqual(scaling_pairs(rows)[0]['memory_ratio'], 1)
        self.assertEqual(scaling_pairs(rows[:1]), [])
        self.assertEqual(scaling_pairs(rows + rows[:1]), [])

    def test_discover(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('a', 'b', 'c'):
                (root / name).mkdir()
                (root / name / 'summary.json').write_text(json.dumps(sample()) if name != 'c' else '{')
            rows, issues = discover(root)
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(issues), 3)


if __name__ == '__main__':
    unittest.main()

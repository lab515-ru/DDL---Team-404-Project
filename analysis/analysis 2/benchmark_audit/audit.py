"""Read-only audit of Team 404 FSDP summaries; no GPU dependencies."""
import argparse
import csv
import json
import math
import re
from pathlib import Path


def number(value):
    """Return a finite numeric value, or None for missing/invalid data."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def ratio(a, b):
    a, b = number(a), number(b)
    return a / b if a is not None and b is not None and b > 0 else None


def nested(record, *keys):
    for key in keys:
        if not isinstance(record, dict):
            return None
        record = record.get(key)
    return record


def flatten(s, source):
    if not isinstance(s, dict) or not isinstance(s.get('run'), str):
        raise ValueError('summary must contain a string run identifier')
    row = {'run': s['run'], 'source': str(source), 'model': s.get('model')}
    fields = {
        'gpus': ('world_size',), 'nodes': ('nodes',),
        'steps': ('segment_steps',), 'seconds': ('segment_wall_s',),
        'node_hours': ('node_hours_segment',), 'gpu_hours': ('gpu_hours_segment',),
        'throughput': ('throughput_samples_per_s',), 'util_pct': ('gpu_util_pct_mean',),
        'mfu': ('mfu',), 'peak_gb': ('memory_GB', 'peak_allocated_max_over_ranks'),
        'p50': ('latency_s', 'step_p50'), 'p95': ('latency_s', 'step_p95'),
        'wait_fraction': ('latency_s', 'data_wait_fraction'),
        'nccl_seconds': ('communication', 'nccl_kernel_s_per_step_profiled'),
    }
    for key, path in fields.items():
        row[key] = number(nested(s, *path))
    row['throughput_per_gpu'] = ratio(row['throughput'], row['gpus'])
    row['tail_latency_ratio'] = ratio(row['p95'], row['p50'])
    return row


def validate(row):
    issues = []
    for key in ('gpus', 'nodes', 'steps', 'seconds', 'throughput'):
        v = row[key]
        if v is None or v <= 0:
            issues.append(f'{key}: missing or nonpositive')
    for key in ('gpus', 'nodes', 'steps'):
        v = row[key]
        if v is not None and v != int(v):
            issues.append(f'{key}: not an integer')
    for key, upper in [('util_pct', 100), ('wait_fraction', 1)]:
        v = row[key]
        if v is not None and not 0 <= v <= upper:
            issues.append(f'{key}: outside expected range')
    for key, count in [('node_hours', 'nodes'), ('gpu_hours', 'gpus')]:
        actual, n, seconds = row[key], row[count], row['seconds']
        if None not in (actual, n, seconds):
            expected = n * seconds / 3600
            if not math.isclose(actual, expected, rel_tol=.01, abs_tol=.0001):
                issues.append(f'{key}: inconsistent with segment duration')
    if row['p50'] is not None and row['p95'] is not None and row['p95'] < row['p50']:
        issues.append('p95 below p50')
    return issues


def discover(root):
    rows, issues = [], []
    for path in sorted(root.rglob('summary.json')):
        try:
            row = flatten(json.loads(path.read_text()), path.relative_to(root))
            rows.append(row)
            issues.extend({'source': row['source'], 'issue': x} for x in validate(row))
        except (OSError, ValueError) as exc:
            issues.append({'source': str(path.relative_to(root)), 'issue': str(exc)})
    counts = {}
    for row in rows:
        counts[row['run']] = counts.get(row['run'], 0) + 1
    for row in rows:
        if counts[row['run']] > 1:
            issues.append({'source': row['source'], 'issue': 'duplicate run identifier'})
    return rows, issues


def scaling_pairs(rows):
    """Match only the explicitly named atang7 scaling experiments.

    Timestamp is part of the pairing key; unmatched runs are not guessed.
    Names encode intended settings, not verified runtime configuration.
    """
    pattern = re.compile(r'atang7_scale_g(4|8|16)_(on|off)_(\d+)$')
    groups = {}
    for row in rows:
        match = pattern.fullmatch(row['run'])
        if match and row['gpus'] == int(match[1]):
            key = (row['model'], int(match[1]), match[3], row['steps'])
            groups.setdefault(key, {}).setdefault(match[2], []).append(row)
    pairs = []
    for key, group in groups.items():
        if len(group.get('on', [])) != 1 or len(group.get('off', [])) != 1:
            continue
        on, off = group['on'][0], group['off'][0]
        pairs.append({'model': key[0], 'gpus': key[1], 'timestamp': key[2],
                      'steps': key[3], 'on_run': on['run'], 'off_run': off['run'],
                      'throughput_ratio': ratio(on['throughput'], off['throughput']),
                      'memory_ratio': ratio(on['peak_gb'], off['peak_gb'])})
    return pairs


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error('root must be an existing directory')
    rows, issues = discover(args.root)
    if not rows:
        parser.error('no readable summaries found')
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'metrics.csv', rows, list(rows[0]))
    write_csv(args.out / 'issues.csv', issues, ['source', 'issue'])
    pairs = scaling_pairs(rows)
    write_csv(args.out / 'checkpoint_pairs.csv', pairs,
              ['model', 'gpus', 'timestamp', 'steps', 'on_run', 'off_run', 'throughput_ratio', 'memory_ratio'])
    report = ['# Benchmark audit', '', f'Summaries: {len(rows)}',
              f'Validation warnings: {len(issues)}', f'Candidate checkpoint pairs: {len(pairs)}', '',
              'Segment hours are not scheduler charges. Missing values remain blank.',
              'Candidate pairs require manual verification of launch settings.',
              'No cross-workload throughput ranking is implied.']
    (args.out / 'report.md').write_text('\n'.join(report) + '\n')
    print('\n'.join(report))


if __name__ == '__main__':
    main()

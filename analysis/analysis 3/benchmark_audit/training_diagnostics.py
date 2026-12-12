"""Read-only diagnostics for Team 404 validation histories. AI-assisted code."""
import argparse
import csv
import json
import math
from pathlib import Path


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_history(path, threshold='0.6'):
    """Reject ambiguous histories rather than silently reorder or deduplicate."""
    rows = []
    previous = -1
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                step = row['step']
                score = row['macro_f1'][threshold]
                if not isinstance(step, int) or isinstance(step, bool) or step <= previous:
                    raise ValueError('steps must increase strictly')
                if not finite(score) or not 0 <= score <= 1:
                    raise ValueError('F1 outside [0, 1]')
                domains = row['domains']
                if not isinstance(domains, dict) or not domains:
                    raise ValueError('missing domains')
                scores = {}
                for name, metrics in domains.items():
                    value = metrics['f1'][threshold]
                    if not finite(value) or not 0 <= value <= 1:
                        raise ValueError(f'invalid F1 for {name}')
                    scores[name] = value
                rows.append((step, score, scores))
                previous = step
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f'{path}:{line_number}: {exc}') from exc
    if not rows:
        raise ValueError(f'{path}: empty history')
    return rows


def summarize(rows):
    """Describe observed validation scores, not a test-set model selection rule."""
    first, last = rows[0], rows[-1]
    best = max(rows, key=lambda row: row[1])
    common = set.intersection(*(set(row[2]) for row in rows))
    result = {
        'evaluations': len(rows), 'first_step': first[0], 'last_step': last[0],
        'initial_f1': first[1], 'final_f1': last[1], 'best_observed_f1': best[1],
        'best_observed_step': best[0], 'net_change': last[1] - first[1],
        'drop_from_best': best[1] - last[1],
        'largest_adjacent_drop': max([0.0] + [a[1]-b[1] for a,b in zip(rows, rows[1:])]),
        'domain_set_changed': any(set(row[2]) != set(first[2]) for row in rows),
        'final_domain_spread': max(last[2].values()) - min(last[2].values()),
        'weakest_final_domain': min(last[2], key=last[2].get),
    }
    domain_rows = [{'domain': name, 'initial_f1': first[2][name],
                    'final_f1': last[2][name], 'change': last[2][name]-first[2][name]}
                   for name in sorted(common)]
    return result, domain_rows


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--threshold', default='0.6')
    args = parser.parse_args()
    summaries, domains, errors = [], [], []
    for path in sorted(args.root.rglob('eval_hist.jsonl')):
        run = str(path.parent.relative_to(args.root))
        try:
            summary, detail = summarize(read_history(path, args.threshold))
            summaries.append({'run': run, **summary})
            domains.extend({'run': run, **row} for row in detail)
        except (ValueError, OSError) as exc:
            errors.append({'run': run, 'error': str(exc)})
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ['run', 'evaluations', 'first_step', 'last_step', 'initial_f1', 'final_f1',
              'best_observed_f1', 'best_observed_step', 'net_change', 'drop_from_best',
              'largest_adjacent_drop', 'domain_set_changed', 'final_domain_spread', 'weakest_final_domain']
    write_csv(args.output/'validation_diagnostics.csv', summaries, fields)
    write_csv(args.output/'domain_diagnostics.csv', domains, ['run','domain','initial_f1','final_f1','change'])
    write_csv(args.output/'history_errors.csv', errors, ['run','error'])
    print(f'Analyzed {len(summaries)} histories; {len(errors)} rejected')
    return int(bool(errors) or not summaries)


if __name__ == '__main__':
    raise SystemExit(main())

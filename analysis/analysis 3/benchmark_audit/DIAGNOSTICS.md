# Validation-history diagnostics

AI-assisted extension for the Team 404 benchmark toolkit.
Review before submitting or using results in the report.

From the repository root, run:

```bash
python analysis/benchmark_audit/training_diagnostics.py run_data /tmp/ddl_diagnostics
python -m unittest discover -s analysis/benchmark_audit -p test_training_diagnostics.py
```

The command reads existing `eval_hist.jsonl` files without changing them.
It writes per-run summaries, per-domain changes and a separate error table.
A nonzero exit code indicates rejected histories or no valid input.
The default threshold is 0.6; use `--threshold` to select another recorded key.

## Interpretation

- Net change compares the first and last observed validation checkpoints.
- Drop from best is descriptive, not a recommendation to select a checkpoint.
- Largest adjacent drop does not normalize for unequal evaluation intervals.
- Domain spread describes the gap between strongest and weakest final domains.
- Changed domain sets make macro-F1 comparisons potentially misleading.
- Domain changes are reported only for domains present at every evaluation.

These metrics do not establish convergence, statistical significance or test-set
performance. Histories may use different validation strides at different steps.
Compare only compatible evaluation configurations. Synthetic unit-test fixtures
are not measurements and must not be included in experimental results.

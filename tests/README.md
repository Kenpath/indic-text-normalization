# Text normalization tests

Run the focused output/API suite with Python's standard library:

```bash
python -m unittest discover -s tests -p test_regressions.py -v
```

It checks mathematical grouping and precision, LaTeX/MathML, units, Kannada entities, rupee hundredths, explicit errors, Unicode digits, concurrent reuse, cache reuse/invalidation, list ordering, and atomic JSONL output. It also verifies that the corpus runner rejects a wrong expected output or missing fixtures.

Run the language corpus separately:

```bash
python tests/run_tests.py --lang all --cache-dir .cache/indic_tn
python tests/run_tests.py --lang kn --category money --verbose
```

Fixtures are under `data/test_cases/<lang>.txt`. Blank lines and comments starting with `#` are ignored.

- `input|||category` is a legacy smoke case: it must complete and return nonempty output.
- `input|||category|||expected` compares the exact spoken output.

The runner reports smoke and asserted cases separately. Exceptions, output mismatches, missing fixtures, malformed rows, and empty selections produce exit status 1. A smoke case completing successfully does not prove its pronunciation is correct.

The Sanskrit ordinal fixtures use Sanskrit suffixes from that locale's grammar. The original fixtures used Hindi `वां`, which was not a supported Sanskrit ordinal. New output assertions cover the grammar's first and second ordinals explicitly.

The ignored `test_kn.py` and other local exploratory scripts can still be run manually. They are print-based probes with stale comments, and are not the automated correctness suite. Only `test_regressions.py` is selected by the unittest command above.

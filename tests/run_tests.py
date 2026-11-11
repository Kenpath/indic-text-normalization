"""Run legacy smoke cases and optional exact spoken-output assertions."""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from indic_text_normalization.normalize import Normalizer, SUPPORTED_LANGUAGES


def load_test_cases(lang, category=None):
    cases = []
    path = project_root / 'data' / 'test_cases' / f'{lang}.txt'
    with path.open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [part.strip() for part in line.split('|||')]
            if len(parts) not in {2, 3} or not parts[0] or not parts[1]:
                raise ValueError(f'{path}:{line_number}: expected input|||category[|||expected]')
            if category and parts[1] != category:
                continue
            cases.append({'input': parts[0], 'category': parts[1], 'line': line_number,
                          'expected': parts[2] if len(parts) == 3 else None})
    if not cases:
        raise ValueError(f'No cases for {lang}' + (f' in category {category}' if category else ''))
    return cases


def run_tests(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lang', required=True, choices=SUPPORTED_LANGUAGES + ['all'])
    parser.add_argument('--category', help='Run one category')
    parser.add_argument('--cache-dir', help='Reuse compiled grammars between runs')
    parser.add_argument('--verbose', action='store_true', help='Print every spoken output')
    args = parser.parse_args(argv)
    languages = SUPPORTED_LANGUAGES if args.lang == 'all' else [args.lang]
    total_failed = 0
    for lang in languages:
        smoke = asserted = failed = 0
        try:
            cases = load_test_cases(lang, args.category)
            normalizer = Normalizer(lang=lang, cache_dir=args.cache_dir)
            for case in cases:
                try:
                    result = normalizer.normalize(case['input'])
                    if not result.strip():
                        raise AssertionError('Empty spoken output')
                    if case['expected'] is not None and result != case['expected']:
                        raise AssertionError(f"Expected {case['expected']!r}, received {result!r}")
                    if case['expected'] is None:
                        smoke += 1
                    else:
                        asserted += 1
                    if args.verbose:
                        print(f"{lang}:{case['line']} [{case['category']}] {case['input']!r} -> {result!r}")
                except Exception as error:
                    failed += 1
                    print(f"{lang}:{case['line']} [{case['category']}] FAILED {case['input']!r}: {error}")
        except Exception as error:
            failed += 1
            print(f'{lang}: FAILED: {error}')
        total_failed += failed
        print(f'{lang}: {smoke} smoke cases completed, {asserted} output assertions passed, {failed} failed', flush=True)
    return 1 if total_failed else 0


if __name__ == '__main__':
    sys.exit(run_tests())

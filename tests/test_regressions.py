"""Output and API regressions for the TTS preprocessing boundary (stdlib unittest)."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indic_text_normalization import NormalizationError, Normalizer
from indic_text_normalization.normalize import _cache_path
from run_tests import load_test_cases, run_tests


class NormalizerRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.cache = str(Path(cls.directory.name) / 'cache')
        cls.en = Normalizer(lang='en', cache_dir=cls.cache)
        cls.kn = Normalizer(lang='kn', cache_dir=cls.cache)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_nested_formula_and_precedence(self):
        examples = {
            '(x+1)/(x-1)': 'open parenthesis x plus one close parenthesis divided by open parenthesis x minus one close parenthesis',
            'E=mc²': 'E equals open parenthesis m times open parenthesis c to the power of two close parenthesis close parenthesis',
            'x₁+x₂=2': 'open parenthesis x subscript one plus x subscript two close parenthesis equals two',
            'x_1+x_2=2': 'open parenthesis x subscript one plus x subscript two close parenthesis equals two',
            '√(x^2+1)': 'square root open parenthesis open parenthesis x to the power of two close parenthesis plus one close parenthesis',
            'x≤2': 'x less than or equal to two',
            'x≈2': 'x approximately equals two',
            'sin(x)': 'sine open parenthesis x close parenthesis',
            '√x': 'square root open parenthesis x close parenthesis',
            '1e3+2e3': 'one times ten to the power of three plus two times ten to the power of three',
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(self.en.normalize_math(text), expected)

    def test_latex_and_mathml(self):
        fraction = 'open parenthesis x plus one close parenthesis divided by two'
        self.assertEqual(self.en.normalize_math(r'\frac{x+1}{2}'), fraction)
        self.assertEqual(self.en.normalize_math(r'\alpha+\Gamma'), 'alpha plus capital gamma')
        mathml = '<math xmlns="http://www.w3.org/1998/Math/MathML"><mfrac><mrow><mi>x</mi><mo>+</mo><mn>1</mn></mrow><mn>2</mn></mfrac></math>'
        self.assertEqual(self.en.normalize_math(mathml), fraction)
        self.assertEqual(self.en.normalize('Use ' + mathml + ' here.'), 'Use ' + fraction + ' here.')
        self.assertEqual(self.en.normalize(r'Use \(x^2+1\) here.'),
                         'Use open parenthesis x to the power of two close parenthesis plus one here.')

    def test_decimal_precision_and_scientific_notation(self):
        value = '3.141592653589793238462643383279'
        digits = {'0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
                  '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'}
        self.assertEqual(self.en.normalize_math(value), 'three point ' + ' '.join(digits[d] for d in value[2:]))
        self.assertEqual(self.en.normalize('The value is 1e-9.'), 'The value is one times ten to the power of minus nine.')
        self.assertEqual(self.en.normalize_math('-1e-3'), 'minus one times ten to the power of minus three')
        self.assertEqual(self.kn.normalize('3.141592653589793'),
                         'ಮೂರು ದಶಮಲವ ಒಂದು ನಾಲ್ಕು ಒಂದು ಐದು ಒಂಬತ್ತು ಎರಡು ಆರು ಐದು ಮೂರು ಐದು ಎಂಟು ಒಂಬತ್ತು ಏಳು ಒಂಬತ್ತು ಮೂರು')

    def test_compound_units(self):
        self.assertEqual(self.en.normalize('9.81 m/s²'), 'nine point eight one meters per second to the power of two')
        self.assertEqual(self.kn.normalize('9.81 m/s²'), 'ಒಂಬತ್ತು ದಶಮಲವ ಎಂಟು ಒಂದು ಮೀಟರ್ ಭಾಗಿಸಿ ಸೆಕೆಂಡ್ ಘಾತ ಎರಡು')
        self.assertEqual(self.en.normalize_math('2 kg*m/s^2'), 'two kilograms times meter per second to the power of two')
        self.assertEqual(self.en.normalize('The dose is 1e-3 kg.'),
                         'The dose is one times ten to the power of minus three kilograms.')
        self.assertEqual(self.en.normalize_math('-1e-3 kg/m²'),
                         'minus one times ten to the power of minus three kilograms per square meter')
        with self.assertRaises(NormalizationError):
            self.en.normalize_math('2 unknown/s')

    def test_kannada_entities(self):
        examples = {
            '೧೨೩': 'ಒಂದು ನೂರು ಇಪ್ಪತ್ತಮೂರು',
            '１２.５０': 'ಹನ್ನೆರಡು ದಶಮಲವ ಐದು ಸೊನ್ನೆ',
            '12:30:45': 'ಹನ್ನೆರಡು ಗಂಟೆಗೆ ಮೂವತ್ತು ನಿಮಿಷ ನಲವತ್ತೈದು ಸೆಕೆಂಡ್',
            '1:40': 'ಒಂದು ಗಂಟೆಗೆ ನಲವತ್ತು ನಿಮಿಷ',
            '2024-01-15': 'ಜನವರಿ ಹದಿನೈದು ಎರಡು ಸಾವಿರ ಇಪ್ಪತ್ತನಾಲ್ಕು',
            '15-06-2024': 'ಹದಿನೈದು ಜೂನ್ ಎರಡು ಸಾವಿರ ಇಪ್ಪತ್ತನಾಲ್ಕು',
            '3/4': 'ಮೂರು ಭಾಗಿಸಿ ನಾಲ್ಕು',
            'x₁': 'x ಕೆಳಸೂಚಿ ಒಂದು',
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(self.kn.normalize(text), expected)

    def test_unit_spellings_case_and_spacing(self):
        examples = {
            '1 kg': 'one kilogram', '12kg': 'twelve kilograms',
            '5 L': 'five liters', '5 mL': 'five milliliters', '5 ml': 'five milliliters',
            '5mA': 'five milliamperes', '5 MW': 'five megawatts', '5 mW': 'five milliwatts',
            '5 Mg': 'five megagrams', '5 mg': 'five milligrams',
            '5 kW': 'five kilowatts', '5 kWh': 'five kilowatt hours',
            '25°C': 'twenty five degrees Celsius', '50%': 'fifty percent',
            '9.81 m / s²': 'nine point eight one meters per second to the power of two',
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(self.en.normalize(text), expected)
        for text in ['5 mL', '5 ml', '5mL']:
            self.assertEqual(self.kn.normalize(text), 'ಐದು ಮಿಲಿಲೀಟರ್')
        self.assertEqual(self.kn.normalize('5 kg / m²'), 'ಐದು ಕಿಲೋಗ್ರಾಂ ಭಾಗಿಸಿ ವರ್ಗ ಮೀಟರ್')
        self.assertEqual(self.kn.normalize('50%'), 'ಐವತ್ತು ಪ್ರತಿಶತ')
        self.assertEqual(self.en.normalize('5 Ms'), 'five Ms')

    def test_units_preserve_quantities_and_text_boundaries(self):
        examples = {
            '1/2 kg': 'one half kilogram', '1 1/2 kg': 'one and a half kilograms',
            '2-3 kg': 'two to three kilograms', '2–3 kg': 'two to three kilograms',
            '1,234 kg': 'one thousand two hundred thirty four kilograms',
            '12 words': 'twelve words', '1 kgfoo': 'one kgfoo', 'kg': 'kg',
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(self.en.normalize(text), expected)
        self.assertEqual(self.kn.normalize('1/2 kg'), 'ಒಂದು ಭಾಗಿಸಿ ಎರಡು ಕಿಲೋಗ್ರಾಂ')
        self.assertEqual(self.kn.normalize('1,234,567 kg'),
                         'ಒಂದು ಮಿಲಿಯನ್ ಎರಡು ನೂರು ಮೂವತ್ತನಾಲ್ಕು ಸಾವಿರ ಐದು ನೂರು ಅರವತ್ತೇಳು ಕಿಲೋಗ್ರಾಂ')
        self.assertEqual(self.kn.normalize('12,34,567 kg'),
                         'ಹನ್ನೆರಡು ಲಕ್ಷ ಮೂವತ್ತನಾಲ್ಕು ಸಾವಿರ ಐದು ನೂರು ಅರವತ್ತೇಳು ಕಿಲೋಗ್ರಾಂ')
        for text in ['https://example.com/5mA', 'https://example.com/5%20kg', 'user5mL@example.com']:
            self.assertEqual(self.en.normalize(text), text)
        for text in ['https://example.com/೧೨', 'user１２@example.com', 'https://example.com/cafe\u0301']:
            self.assertEqual(self.kn.normalize(text), text)
        self.assertEqual(self.kn.normalize('೧/೨ kg'), 'ಒಂದು ಭಾಗಿಸಿ ಎರಡು ಕಿಲೋಗ್ರಾಂ')

    def test_money_hundredths_and_precision(self):
        for normalizer, examples in [
            (self.kn, {'₹0.5': 'ಐವತ್ತು ಪೈಸೆ', '₹0.05': 'ಐದು ಪೈಸೆ',
                       '₹50.50': 'ಐವತ್ತು ರೂಪಾಯಿ ಐವತ್ತು ಪೈಸೆ', '-₹1.05': 'ಮೈನಸ್ ಒಂದು ರೂಪಾಯಿ ಐದು ಪೈಸೆ',
                       '₹1.234': 'ಒಂದು ದಶಮಲವ ಎರಡು ಮೂರು ನಾಲ್ಕು ರೂಪಾಯಿ'}),
            (self.en, {'₹0.5': 'fifty paise', '₹0.05': 'five paise',
                       '₹50.50': 'fifty rupees fifty paise', '-₹1.05': 'minus one rupee five paise',
                       '₹1.234': 'one point two three four rupees'})
        ]:
            for text, expected in examples.items():
                with self.subTest(lang=normalizer.lang, text=text):
                    self.assertEqual(normalizer.normalize(text), expected)

    def test_kannada_decimal_suffix_has_a_pause(self):
        text = 'π=3.141592653589793-ಅಲ್ಲಿ.'
        expected = 'ಪೈ ಸಮಾನ ಮೂರು ದಶಮಲವ ಒಂದು ನಾಲ್ಕು ಒಂದು ಐದು ಒಂಬತ್ತು ಎರಡು ಆರು ಐದು ಮೂರು ಐದು ಎಂಟು ಒಂಬತ್ತು ಏಳು ಒಂಬತ್ತು ಮೂರು, ಅಲ್ಲಿ.'
        self.assertEqual(self.kn.normalize(text), expected)
        self.assertEqual(self.kn.normalize(text, punct_pre_process=True, punct_post_process=True), expected)
        for text in ['೩.೧೪-ಅಲ್ಲಿ', '3.14—ಅಲ್ಲಿ', '3.14 - ಅಲ್ಲಿ']:
            with self.subTest(text=text):
                self.assertEqual(self.kn.normalize(text), 'ಮೂರು ದಶಮಲವ ಒಂದು ನಾಲ್ಕು, ಅಲ್ಲಿ')
        self.assertEqual(self.kn.normalize('3.14 kg'), 'ಮೂರು ದಶಮಲವ ಒಂದು ನಾಲ್ಕು ಕಿಲೋಗ್ರಾಂ')
        self.assertEqual(self.kn.normalize_math('3.14-2'), 'ಮೂರು ದಶಮಲವ ಒಂದು ನಾಲ್ಕು ಮೈನಸ್ ಎರಡು')
        for text in ['https://example.com/3.14-ಅಲ್ಲಿ', 'user3.14-ಅಲ್ಲಿ@example.com']:
            with self.subTest(text=text):
                self.assertEqual(self.kn.normalize(text), text)

    def test_prose_and_electronics_do_not_become_formulas(self):
        self.assertEqual(self.en.normalize('Meet me on 2024-01-15.'), 'Meet me on january fifteenth twenty twenty four.')
        self.assertEqual(self.kn.normalize('https://example.com/1e3'), 'https://example.com/1e3')
        self.assertEqual(self.kn.normalize('user1e3@example.com'), 'user1e3@example.com')
        self.assertEqual(self.kn.normalize('+೯೧೫೭೧೧೪೦೦೭'),
                         'ಪ್ಲಸ್ ಒಂಬತ್ತು ಒಂದು ಐದು ಏಳು ಒಂದು ಒಂದು ನಾಲ್ಕು ಸೊನ್ನೆ ಸೊನ್ನೆ ಏಳು')
        self.assertEqual(self.kn.normalize('https://example.com/$x^2$'), 'https://example.com/$x^2$')
        self.assertEqual(self.en.normalize('It costs $5 or $10.'), 'It costs five dollars or ten dollars.')
        self.assertEqual(self.en.normalize('It costs $5 + $10.'), 'It costs five dollars plus ten dollars.')
        self.assertEqual(self.kn.normalize('ಕನ್ನಡ ಪಠ್ಯ'), 'ಕನ್ನಡ ಪಠ್ಯ')
        self.assertEqual(self.kn.normalize('\U000f0000'), '\U000f0000')
        self.assertEqual(self.kn.normalize('\U000f0000 ' + r'\(x^2\)'), '\U000f0000 x ಘಾತ ಎರಡು')

    def test_invalid_and_unsupported_formulas_fail(self):
        formulas = [r'\frac{1}', r'\unknown{x}', 'x +', '__import__("os")', 'x.real', 'f(x)',
                    '<!DOCTYPE math [<!ENTITY x "2">]><math><mn>&x;</mn></math>',
                    '<math><munknown>2</munknown></math>', 'x+' * 5000 + '1']
        for text in formulas:
            with self.subTest(text=text[:80]), self.assertRaises(NormalizationError):
                self.en.normalize_math(text)
        with self.assertRaises(NormalizationError):
            self.en.normalize(r'Use \(x+\) here.')

    def test_failures_are_explicit_and_keep_preserves_input(self):
        with patch.object(self.kn, 'find_verbalizer', side_effect=ValueError('broken verbalizer')):
            with self.assertRaisesRegex(NormalizationError, 'broken verbalizer'):
                self.kn.normalize('123')
        keeper = Normalizer(lang='kn', cache_dir=self.cache, on_error='keep')
        original = '  ೧೨೩  '
        with patch.object(keeper, 'find_verbalizer', side_effect=ValueError('broken verbalizer')):
            with self.assertLogs('Indic-Text-Normalization', level='WARNING'):
                self.assertEqual(keeper.normalize(original), original)

    def test_validation_and_empty_batches(self):
        self.assertEqual(self.kn.normalize_list([]), [])
        self.assertEqual(self.kn.normalize(' \n '), '')
        with self.assertRaises(TypeError):
            self.kn.normalize(None)
        with self.assertRaises(ValueError):
            self.kn.normalize_list(['1'], batch_size=0)
        for kwargs in [{'input_case': 'invalid'}, {'on_error': 'ignore'}, {'max_number_of_permutations_per_split': 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Normalizer(**kwargs)

    def test_batch_order_and_thread_reuse(self):
        values = ['೧೨೩', '₹0.05', '1:40', '3/4'] * 2
        expected = [self.kn.normalize(value) for value in values]
        self.assertEqual(self.kn.normalize_list(values, n_jobs=2, batch_size=2), expected)
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(self.kn.normalize, values)), expected)

    def test_long_prose_does_not_require_a_global_recursion_change(self):
        text = ' '.join(['ಕನ್ನಡ'] * 1100)
        self.assertEqual(self.kn.normalize(text), text)

    def test_manifest_order_atomic_output_and_empty_input(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / 'input.jsonl', Path(folder) / 'output.jsonl'
            records = [{'id': i, 'text': value} for i, value in enumerate(['1', '2', '3'])]
            source.write_text(''.join(json.dumps(record) + '\n' for record in records))
            kwargs = dict(manifest=str(source), n_jobs=2, batch_size=1, punct_pre_process=False,
                          punct_post_process=False, output_filename=str(target), output_field='spoken')
            self.en.normalize_manifest(**kwargs)
            actual = [json.loads(line) for line in target.read_text().splitlines()]
            self.assertEqual([row['id'] for row in actual], [0, 1, 2])
            self.assertEqual([row['spoken'] for row in actual], ['one', 'two', 'three'])
            source.write_text('{"text": "1"}\nnot json\n')
            original = target.read_bytes()
            with self.assertRaises(json.JSONDecodeError):
                self.en.normalize_manifest(**{**kwargs, 'n_jobs': 1})
            self.assertEqual(target.read_bytes(), original)
            self.assertEqual({path.name for path in Path(folder).iterdir()}, {'input.jsonl', 'output.jsonl'})
            with self.assertRaises(ValueError):
                self.en.normalize_manifest(**{**kwargs, 'output_filename': str(source)})
            source.write_text('')
            self.en.normalize_manifest(**kwargs)
            self.assertEqual(target.read_bytes(), b'')

    def test_cache_reuse_and_whitelist_invalidation(self):
        with patch('indic_text_normalization.kn.taggers.tokenize_and_classify.CardinalFst', side_effect=RuntimeError('cache miss')):
            warm = Normalizer(lang='kn', cache_dir=self.cache)
            self.assertEqual(warm.normalize('123'), self.kn.normalize('123'))
        with tempfile.TemporaryDirectory() as folder:
            whitelist = Path(folder) / 'words.tsv'
            whitelist.write_text('foo\tbar\n')
            first = _cache_path(folder, 'kn', str(whitelist))
            whitelist.write_text('foo\tbaz\n')
            self.assertNotEqual(first, _cache_path(folder, 'kn', str(whitelist)))

    def test_custom_whitelist_precedes_measurements_and_formulas(self):
        with tempfile.TemporaryDirectory() as folder:
            whitelist = Path(folder) / 'words.tsv'
            whitelist.write_text('12kg\tcustom unit\n1e3\tcustom value\n')
            normalizer = Normalizer(lang='en', cache_dir=self.cache, whitelist=str(whitelist))
            self.assertEqual(normalizer.normalize('Use 12kg and 1e3.'), 'Use custom unit and custom value.')
            self.assertEqual(normalizer.normalize('5 kg'), 'five kilograms')
            self.assertEqual(normalizer.normalize('https://example.com/12kg'), 'https://example.com/12kg')
            self.assertEqual(normalizer.normalize('user1e3@example.com'), 'user1e3@example.com')

    def test_test_runner_detects_wrong_outputs_and_missing_cases(self):
        with contextlib.redirect_stdout(io.StringIO()), patch('run_tests.Normalizer', return_value=self.en):
            with patch('run_tests.load_test_cases', return_value=[{'input': '1', 'category': 'cardinal', 'line': 1, 'expected': 'two'}]):
                self.assertEqual(run_tests(['--lang', 'en']), 1)
            with patch('run_tests.load_test_cases', side_effect=FileNotFoundError('missing fixture')):
                self.assertEqual(run_tests(['--lang', 'en']), 1)
        self.assertTrue(load_test_cases('kn'))


if __name__ == '__main__':
    unittest.main()

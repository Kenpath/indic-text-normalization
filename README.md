# Indic Text Normalization

Convert written text into spoken text before sending it to TTS. This package extends [NVIDIA NeMo Text Processing](https://github.com/NVIDIA/NeMo-text-processing) with Indic language grammars built using Pynini/OpenFST.

Supported language codes: `en`, `hi`, `bn`, `kn`, `ta`, `te`, `mr`, `gu`, `ml`, `ne`, `sa`, `pa`, `as`, `brx`, `doi`, `bho`, `mag`, `mai`, `hne`.

The language grammars handle numbers, decimals, money, fractions, dates, times, phone numbers, measurements, abbreviations, and electronic text. Coverage and pronunciation vary by language. The regression corpus measures specific behavior; it does not establish complete linguistic coverage.

## Installation

Use Python 3.10–3.12; Python 3.12 is the verified macOS setup. The runtime needs Pynini, joblib, regex, sacremoses, and tqdm. There is no Torch, Transformers, model download, or CUDA requirement.

### macOS without Conda

Install Xcode Command Line Tools if no C++ compiler is available, then install OpenFST and a supported Python:

```bash
brew install python@3.12 openfst uv
uv venv --python python3.12
source .venv/bin/activate
CPLUS_INCLUDE_PATH="$(brew --prefix openfst)/include" \
LIBRARY_PATH="$(brew --prefix openfst)/lib" \
uv pip install -e .
```

Pynini builds from source on this platform. The first install can take several minutes. These flags work with either the Apple Silicon or Intel Homebrew prefix.

### Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

[Pynini 2.1.7](https://pypi.org/project/pynini/2.1.7/) supplies Linux x86_64 wheels. Other platforms may need a C++ compiler and an OpenFST build with the required extensions; see the Pynini installation instructions.

### Conda

```bash
conda create -n indic_tn -c conda-forge python=3.12 pynini=2.1.7
conda activate indic_tn
python -m pip install -e .
```

Install into the activated environment. If pip tries to rebuild Pynini unexpectedly, check `python -c "import sys, pynini; print(sys.executable, pynini.__version__)"`. Avoid mixing the system interpreter with an unrelated Conda environment. `requirements.txt` installs this package; dependencies are defined once in `pyproject.toml`.

## TTS usage

Create one normalizer per language and reuse it. Compiling the grammars costs substantially more than normalizing a sentence; use a persistent cache for subsequent starts.

```python
from indic_text_normalization import Normalizer, NormalizationError

normalizer = Normalizer(lang="kn", cache_dir=".cache/indic_tn")
print(normalizer.normalize("₹0.05"))
# ಐದು ಪೈಸೆ
print(normalizer.normalize("12:30:45"))
# ಹನ್ನೆರಡು ಗಂಟೆಗೆ ಮೂವತ್ತು ನಿಮಿಷ ನಲವತ್ತೈದು ಸೆಕೆಂಡ್

texts = normalizer.normalize_list(["೧೨೩", "₹0.5"], batch_size=20, n_jobs=1)
```

Input is normalized to NFC and Unicode decimal digits are accepted, including native, mixed, and fullwidth digits. Seven or ten unseparated digits can be interpreted as a phone number by a language grammar. Explicit formats such as dates and decimals take precedence over the phone grammar where those formats overlap.

Kannada decimals joined to a suffix with a hyphen or em dash keep a TTS pause cue: `3.14-ಅಲ್ಲಿ` becomes `ಮೂರು ದಶಮಲವ ಒಂದು ನಾಲ್ಕು, ಅಲ್ಲಿ`. The comma marks the boundary after the full decimal; it does not change the digits. The actual pause depends on your TTS model.

Failures raise `NormalizationError` by default, so an invalid verbalization cannot silently reach TTS. If your application deliberately wants to preserve failed inputs, construct `Normalizer(lang="kn", on_error="keep")`; it returns the exact original input and logs a warning through `Indic-Text-Normalization`. Configure application logging to collect these warnings.

Unknown words can pass through a language grammar unchanged. An unchanged result is not proof that every entity was recognized. Domain vocabulary and abbreviations can be supplied through a TSV whitelist (`written<TAB>spoken`) using the constructor's `whitelist` argument.
Explicit whitelist entries take precedence over automatic measurement and formula expansion.

## Scientific text and formulas

A shared parser handles arithmetic, comparisons, nested grouping, powers, numeric subscripts, Greek letters, scientific notation, common unary functions, and compound units. It uses each locale's number and symbol vocabulary. Formula text is parsed without execution, and decimal digits are read from their original spelling rather than rounded through floating-point arithmetic.

```python
english = Normalizer(lang="en", cache_dir=".cache/indic_tn")
print(english.normalize_math("(x+1)/(x-1)"))
# open parenthesis x plus one close parenthesis divided by open parenthesis x minus one close parenthesis
print(english.normalize_math("E=mc²"))
# E equals open parenthesis m times open parenthesis c to the power of two close parenthesis close parenthesis
print(english.normalize("The value is 1e-9."))
# The value is one times ten to the power of minus nine.
print(english.normalize("9.81 m/s²"))
# nine point eight one meters per second to the power of two
print(english.normalize(r"Use \(\frac{x+1}{2}\) here."))
# Use open parenthesis x plus one close parenthesis divided by two here.
```

Use `normalize_math()` when an input is known to be a formula. In prose, delimit formulas using `\(...\)`, `\[...\]`, or `$$...$$`. Whole formulas, scientific notation, compound units, and embedded `<math>...</math>` are also recognized automatically. Single-dollar delimiters need a mathematical operator so pairs of currency amounts are not treated as equations.

Supported LaTeX includes `\frac`, `\sqrt`, Greek letter commands, `\times`, `\cdot`, `\div`, comparisons, braced powers/subscripts, and the unary functions `sqrt`, `sin`, `cos`, `tan`, `log`, `ln`, `exp`, `abs`. Presentation MathML supports `math`, `mrow`, `mn`, `mi`, `mo`, `mfrac`, `msup`, `msub`, and `msqrt`.

Latin variables remain letter names. Known units use the locale's unit table; unknown units and unsupported structured formulas raise an error in `normalize_math()`. Matrices, bounded integrals/summations, arbitrary LaTeX macros, and chemical expressions need additional domain grammars. Text containing unmarked unsupported math may still pass through the ordinary language grammar; delimit it or use the explicit API when correctness is required. Formula size and nesting are bounded.

Measurements share a reader across all 19 languages, including decimal/scientific quantities, fractions, ranges, and compound units with spaces (`5 kg / m²`). Liter aliases (`L`/`l`, `mL`/`ml`) are accepted. Unit symbols keep their case: `mW` means milliwatt and `MW` means megawatt. Standalone symbols and unsupported spellings can remain unchanged in prose; unit names are expanded when attached to a quantity.

Money reads one decimal currency digit as tenths (`₹0.5` → fifty paise), two as hundredths (`₹0.05` → five paise), and longer fractional spellings as decimals without rounding. The currency tables use the existing two-digit minor-unit convention; this is not a currency precision database.

## JSONL manifests

```python
normalizer.normalize_manifest(
    "input.jsonl", output_filename="spoken.jsonl",
    text_field="text", output_field="spoken", batch_size=100, n_jobs=2,
)
```

Each input line must be a JSON object. Other fields and input order are preserved. Output is written to a unique temporary file beside the destination and replaced only after the complete run succeeds. A failed run leaves an existing destination intact. Input and output paths must differ.

## Tests

```bash
python -m unittest discover -s tests -p test_regressions.py -v
python tests/run_tests.py --lang kn --cache-dir .cache/indic_tn
python tests/run_tests.py --lang all --cache-dir .cache/indic_tn
```

The corpus lives in `data/test_cases/<lang>.txt`:

```text
123|||cardinal
₹0.05|||money|||ಐದು ಪೈಸೆ
```

Two-field rows are legacy smoke cases. Three-field rows assert exact spoken output. The runner reports those counts separately and exits with status 1 for failures, mismatches, missing files, or an empty selection. Use `--category money` or `--verbose` to investigate a category. See [tests/README.md](tests/README.md).

## Development

Language modules contain `taggers/`, `verbalizers/`, and lexical TSV files under `data/`. Shared grammar helpers live in `grammar_utils.py`; structured mathematics lives in `math_normalization.py`. Keep language-specific words in the data files and add expected-output cases for changed behavior.

Compiled caches are namespaced by Pynini version, grammar source/data, and custom whitelist contents. Existing caches remain separate when these inputs change. Old cache directories can be removed when no application is using them.

Licensed under Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution to NVIDIA and Google.

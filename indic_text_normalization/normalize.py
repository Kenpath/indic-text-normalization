# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import hashlib
import itertools
import json
import os
import re
import tempfile
import unicodedata
from collections import OrderedDict
from functools import cached_property
from math import factorial
from pathlib import Path
from typing import Dict, List, Optional, Union

import pynini
import regex
from joblib import Parallel, delayed
from pynini.lib.rewrite import top_rewrite
from sacremoses import MosesDetokenizer
from tqdm import tqdm

from indic_text_normalization.data_loader_utils import (
    post_process_punct,
    pre_process,
)
from indic_text_normalization.preprocessing_utils import additional_split
from indic_text_normalization.token_parser import PRESERVE_ORDER_KEY, TokenParser
from indic_text_normalization.logging import logger

SPACE_DUP = re.compile(' {2,}')

# Supported language codes (must match folder names in text_normalization/)
# Uses standard ISO 639 codes: ISO 639-1 (2-letter) or ISO 639-3 (3-letter)
SUPPORTED_LANGUAGES = [
    'en', 'hi', 'bn', 'kn', 'ta', 'te', 'mr', 'gu', 'ml', 'ne', 
    'sa', 'pa', 'as', 'brx', 'doi', 'bho', 'mag', 'mai', 'hne'
]


class NormalizationError(ValueError):
    """The grammar could not produce a spoken form without losing the input."""


def _cache_path(cache_dir, lang, whitelist):
    """Namespace compiled grammars by their source/data, so stale caches cannot hide fixes."""
    if cache_dir is None or str(cache_dir) == "None":
        return None
    root = Path(__file__).parent
    digest = hashlib.sha256(pynini.__version__.encode())
    for dependency in sorted({lang, "hi", "en"}):
        for path in sorted((root / dependency).rglob("*")):
            if path.suffix in {".py", ".tsv"}:
                digest.update(str(path.relative_to(root)).encode())
                digest.update(path.read_bytes())
    digest.update((root / "grammar_utils.py").read_bytes())
    if whitelist:
        digest.update(Path(whitelist).read_bytes())
    return str(Path(cache_dir) / f"{lang}-{digest.hexdigest()[:16]}")


"""
Indic Text Normalization - Library Usage

Example usage:
    >>> from indic_text_normalization.normalize import Normalizer
    
    # Initialize for a specific language
    >>> normalizer = Normalizer(input_case='cased', lang='hi')
    
    # Normalize single text
    >>> normalizer.normalize("मैं 25 साल का हूं")
    
    # Normalize list of texts
    >>> normalizer.normalize_list(["text1", "text2"])
    
    # Normalize .json manifest
    >>> normalizer.normalize_manifest(
    ...     manifest="path/to/manifest.json",
    ...     n_jobs=-1,
    ...     batch_size=300,
    ...     output_filename="path/to/output.json",
    ...     text_field="text",
    ...     punct_pre_process=False,
    ...     punct_post_process=False
    ... )

For more details, see the Normalizer class documentation below.
"""


class Normalizer:
    """
    Normalizer class that converts text from written to spoken form.
    Useful for TTS preprocessing.

    Args:
        input_case: Input text capitalization, set to 'cased' if text contains capital letters.
            This flag affects normalization rules applied to the text. Note, `lower_cased` won't lower case input.
        lang: language specifying the TN rules, by default: English
        cache_dir: path to a dir with .far grammar file. Set to None to avoid using cache.
        overwrite_cache: set to True to overwrite .far files
        whitelist: path to a file with whitelist replacements
        post_process: WFST-based post processing, e.g. to remove extra spaces added during TN.
            Note: punct_post_process flag in normalize() supports all languages.
        max_number_of_permutations_per_split: a maximum number
            of permutations which can be generated from input sequence of tokens.
        on_error: 'raise' reports a NormalizationError; 'keep' logs the error and returns the original input.
    """

    def __init__(
        self,
        input_case: str = 'cased',
        lang: str = 'en',
        cache_dir: str = None,
        overwrite_cache: bool = False,
        whitelist: str = None,
        post_process: bool = True,
        max_number_of_permutations_per_split: int = 729,
        on_error: str = "raise",
    ):
        if input_case not in {"lower_cased", "cased"}:
            raise ValueError("input_case must be 'lower_cased' or 'cased'")
        if on_error not in {"raise", "keep"}:
            raise ValueError("on_error must be 'raise' or 'keep'")
        if max_number_of_permutations_per_split < 1:
            raise ValueError("max_number_of_permutations_per_split must be positive")
        
        # Validate language code
        if lang not in SUPPORTED_LANGUAGES:
            raise NotImplementedError(
                f"Language '{lang}' is not supported. "
                f"Supported languages: {', '.join(sorted(SUPPORTED_LANGUAGES))}"
            )
        
        self.lang = lang
        self.input_case = input_case
        self.on_error = on_error
        self.post_processor = None
        cache_dir = _cache_path(cache_dir, lang, whitelist)

        # Load language-specific modules dynamically
        base_path = f'indic_text_normalization.{lang}'
        self._overrides = {}
        if whitelist:
            rows = importlib.import_module(f'{base_path}.utils').load_labels(whitelist)
            self._overrides = {(row[0].lower() if input_case == 'lower_cased' else row[0]): row[1]
                               for row in rows if len(row) >= 2 and row[0]}
        self._override_pattern = regex.compile(
            r'(?<!\w)(?:' + '|'.join(re.escape(key) for key in sorted(self._overrides, key=len, reverse=True)) + r')(?!\w)'
        ) if self._overrides else None
        
        # Load tagger
        tagger_module = importlib.import_module(f'{base_path}.taggers.tokenize_and_classify')
        ClassifyFst = tagger_module.ClassifyFst
        
        # Load verbalizer
        verbalizer_module = importlib.import_module(f'{base_path}.verbalizers.verbalize_final')
        VerbalizeFinalFst = verbalizer_module.VerbalizeFinalFst

        # Load post-processor if available and requested
        if post_process:
            try:
                post_processing_module = importlib.import_module(f'{base_path}.verbalizers.post_processing')
                self.post_processor = post_processing_module.PostProcessingFst(
                    cache_dir=cache_dir, overwrite_cache=overwrite_cache
                )
            except (ImportError, AttributeError):
                # Post-processing not available for this language
                pass

        # Initialize tagger and verbalizer
        self.tagger = ClassifyFst(
            input_case=self.input_case,
            deterministic=True,
            cache_dir=cache_dir,
            overwrite_cache=overwrite_cache,
            whitelist=whitelist,
        )

        self.verbalizer = VerbalizeFinalFst(
            deterministic=True, cache_dir=cache_dir, overwrite_cache=overwrite_cache
        )
        
        self.max_number_of_permutations_per_split = max_number_of_permutations_per_split
        
        # Moses detokenizer only works well for European languages, not Indic scripts
        # For Indic languages, we rely on post_process_punct() instead
        self.moses_detokenizer = None
        if lang == 'en':
            self.moses_detokenizer = MosesDetokenizer(lang=lang)

    def normalize_list(
        self,
        texts: List[str],
        verbose: bool = False,
        punct_pre_process: bool = False,
        punct_post_process: bool = False,
        batch_size: int = 1,
        n_jobs: int = 1,
        **kwargs,
    ):
        """
        NeMo text normalizer

        Args:
            texts: list of input strings
            verbose: whether to print intermediate meta information
            punct_pre_process: whether to do punctuation pre-processing
            punct_post_process: whether to do punctuation post-processing
            n_jobs: the maximum number of concurrently running jobs. If -1 all CPUs are used. If 1 is given,
                no parallel computing code is used at all, which is useful for debugging. For n_jobs below -1,
                (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one are used.
            batch_size: Number of examples for each process

        Returns converted list input strings
        """

        def _process_batch(batch, verbose, punct_pre_process, punct_post_process, **kwargs):
            """
            Normalizes batch of text sequences
            Args:
                batch: list of texts
                verbose: whether to print intermediate meta information
                punct_pre_process: whether to do punctuation pre-processing
                punct_post_process: whether to do punctuation post-processing
            """
            normalized_lines = [
                self.normalize(
                    text,
                    verbose=verbose,
                    punct_pre_process=punct_pre_process,
                    punct_post_process=punct_post_process,
                    **kwargs,
                )
                for text in tqdm(batch, disable=not verbose)
            ]
            return normalized_lines

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not texts:
            return []
        batch = min(len(texts), batch_size)

        normalized_texts = Parallel(n_jobs=n_jobs)(
            delayed(_process_batch)(texts[i : i + batch], verbose, punct_pre_process, punct_post_process, **kwargs)
            for i in range(0, len(texts), batch)
        )

        normalized_texts = list(itertools.chain(*normalized_texts))
        return normalized_texts

    def _estimate_number_of_permutations_in_nested_dict(
        self, token_group: Dict[str, Union[OrderedDict, str, bool]]
    ) -> int:
        num_perms = 1
        for k, inner in token_group.items():
            if isinstance(inner, dict):
                num_perms *= self._estimate_number_of_permutations_in_nested_dict(inner)
        if PRESERVE_ORDER_KEY not in token_group:
            num_perms *= factorial(len(token_group))
        return num_perms

    def _split_tokens_to_reduce_number_of_permutations(self, tokens: List[dict]) -> List[List[dict]]:
        """
        Splits a sequence of tokens in a smaller sequences of tokens in a way that maximum number of composite
        tokens permutations does not exceed ``max_number_of_permutations_per_split``.

        For example,

        .. code-block:: python

            # setup normalizer with self.max_number_of_permutations_per_split=6
             tokens = [
                {"tokens": {"date": {"year": "twenty eighteen", "month": "december", "day": "thirty one"}}},
                {"tokens": {"date": {"year": "twenty eighteen", "month": "january", "day": "eight"}}},
            ]
            split = normalizer._split_tokens_to_reduce_number_of_permutations(tokens)
            assert split == [
                [{"tokens": {"date": {"year": "twenty eighteen", "month": "december", "day": "thirty one"}}}],
                [{"tokens": {"date": {"year": "twenty eighteen", "month": "january", "day": "eight"}}}],
            ]

        Date tokens contain 3 items each which gives 6 permutations for every date. Since there are 2 dates, total
        number of permutations would be ``6 * 6 == 36``. Parameter ``self.max_number_of_permutations_per_split`` equals 6,
        so input sequence of tokens is split into 2 smaller sequences.

        Args:
            tokens: a list of dictionaries, possibly nested.

        Returns:
            a list of smaller sequences of tokens resulting from ``tokens`` split.
        """
        splits = []
        prev_end_of_split = 0
        current_number_of_permutations = 1
        for i, token_group in enumerate(tokens):
            n = self._estimate_number_of_permutations_in_nested_dict(token_group)
            if n * current_number_of_permutations > self.max_number_of_permutations_per_split:
                if i > prev_end_of_split:
                    splits.append(tokens[prev_end_of_split:i])
                prev_end_of_split = i
                current_number_of_permutations = 1
            if n > self.max_number_of_permutations_per_split:
                raise ValueError(
                    f"Could not split token list with respect to condition that every split can generate number of "
                    f"permutations less or equal to "
                    f"`self.max_number_of_permutations_per_split={self.max_number_of_permutations_per_split}`. "
                    f"There is an unsplittable token group that generates more than "
                    f"{self.max_number_of_permutations_per_split} permutations. Try to increase "
                    f"`--max_number_of_permutations_per_split` parameter."
                )
            current_number_of_permutations *= n
        splits.append(tokens[prev_end_of_split:])
        assert sum([len(s) for s in splits]) == len(tokens)
        return splits

    def normalize(
        self, text: str, verbose: bool = False, punct_pre_process: bool = False, punct_post_process: bool = False
    ) -> str:
        """Convert text to speech text; failures raise unless on_error='keep' was requested."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        original = text
        try:
            replacements = {}
            def protect(spoken):
                marker = chr(0xF0000 + len(replacements))
                while marker in original or marker in replacements:
                    marker = chr(ord(marker) + 1)
                replacements[marker] = spoken
                return marker
            if self._override_pattern is not None:
                from indic_text_normalization.math_normalization import ELECTRONIC
                electronic = [match.span() for match in ELECTRONIC.finditer(text)]
                text = self._override_pattern.sub(
                    lambda match: match[0] if any(start <= match.start() < end for start, end in electronic)
                    else protect(self._overrides[match[0]]), text,
                )
            if re.search(r"[\d=^√≤≥≠≈⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉/@+*×÷]|\\[([]|\$\$|<(?:\w+:)?math\b", text):
                text = self.math.expand(text, protect)
            text = unicodedata.normalize("NFC", text)
            text = "".join(str(unicodedata.decimal(char)) if char.isdecimal() else char for char in text)
            result = self._normalize_plain(text, verbose, punct_pre_process, punct_post_process)
            for marker, spoken in reversed(replacements.items()):
                result = result.replace(marker, spoken)
            return result
        except Exception as error:
            if self.on_error == "keep":
                logger.warning("Normalization failed for %s: %r (%s)", self.lang, original, error)
                return original
            raise NormalizationError(f"Cannot normalize {self.lang} text {original!r}: {error}") from error

    @cached_property
    def math(self):
        from indic_text_normalization.math_normalization import MathNormalizer
        return MathNormalizer(self.lang, self._normalize_plain)

    def normalize_math(self, text: str) -> str:
        """Read a formula (plain text, common LaTeX or presentation MathML) explicitly."""
        try:
            return self.math.normalize(text)
        except Exception as error:
            raise NormalizationError(f"Cannot normalize {self.lang} formula {text!r}: {error}") from error

    def _normalize_plain(
        self, text: str, verbose: bool = False, punct_pre_process: bool = False, punct_post_process: bool = False
    ) -> str:
        """
        Main function. Normalizes tokens from written to spoken form
            e.g. 12 kg -> twelve kilograms

        Args:
            text: string that may include semiotic classes
            punct_pre_process: whether to perform punctuation pre-processing, for example, [25] -> [ 25 ]
            punct_post_process: whether to normalize punctuation
            verbose: whether to print intermediate meta information

        Returns: spoken form
        """
        if len(text.split()) > 500:
            logger.warning(
                "Your input is too long and could take a long time to normalize. "
                "Use split_text_into_sentences() to make the input shorter and then call normalize_list()."
            )
        original_text = text
        if punct_pre_process:
            text = pre_process(text)
        text = text.strip()
        if not text:
            logger.debug(text)
            return text
        # Punjabi grammar has tighter coverage for compact arithmetic forms like "10-7=3".
        # Compact common spaced variants to avoid hard failures on inputs such as "10 - 7 = 3".
        if self.lang == "pa":
            text = re.sub(r'([0-9०-९]+)\s*-\s*([0-9०-९]+)\s*=\s*([0-9०-९]+)', r'\1-\2=\3', text)
            # Normalize common rupee notations to a unified form for money grammars.
            # Examples: RS5000, Rs. 5000, rs 500/-, INR 500 -> ₹5000[/-]
            text = re.sub(
                r'(?<!\w)(?:RS|Rs|rs|INR|Inr|inr)\.?\s*([0-9०-९][0-9०-९,]*)(\s*/-)?',
                lambda m: f"₹{m.group(1)}{'/-' if m.group(2) else ''}",
                text,
            )
            # Expand Greek/math symbols to spoken Punjabi forms.
            pa_symbol_map = {
                "α": "ਅਲਫਾ",
                "β": "ਬੀਟਾ",
                "γ": "ਗਾਮਾ",
                "δ": "ਡੈਲਟਾ",
                "ε": "ਐਪਸਿਲਨ",
                "ζ": "ਜ਼ੀਟਾ",
                "η": "ਈਟਾ",
                "θ": "ਥੀਟਾ",
                "λ": "ਲੈਂਬਡਾ",
                "μ": "ਮਿਊ",
                "ξ": "ਕਸਾਈ",
                "π": "ਪਾਈ",
                "ρ": "ਰੋ",
                "σ": "ਸਿਗਮਾ",
                "τ": "ਟਾਊ",
                "φ": "ਫਾਈ",
                "ψ": "ਸਾਈ",
                "ω": "ਓਮੇਗਾ",
                "√": "ਵਰਗਮੂਲ",
                "×": "ਗੁਣਾ",
                "÷": "ਭਾਗ",
                "≈": "ਲਗਭਗ ਬਰਾਬਰ",
            }
            for sym, word in pa_symbol_map.items():
                if sym in text:
                    text = text.replace(sym, f" {word} ")
            text = SPACE_DUP.sub(" ", text).strip()
        text = pynini.escape(text)
        tagged_lattice = self.find_tags(text)
        tagged_text = Normalizer.select_tag(tagged_lattice)
        if verbose:
            logger.info("Tagged: %s", tagged_text)

        parser = TokenParser()
        parser(tagged_text)
        tokens = parser.parse()
        split_tokens = self._split_tokens_to_reduce_number_of_permutations(tokens)
        output = ""
        for s in split_tokens:
            for tagged_text in self.generate_permutations(s):
                verbalizer_lattice = self.find_verbalizer(pynini.escape(tagged_text))
                if verbalizer_lattice.num_states():
                    output += ' ' + Normalizer.select_verbalizer(verbalizer_lattice)
                    break
            else:
                raise ValueError(f"No verbalization for tokens {s}")
        output = re.sub(r"\s+", " ", output).strip()

        if self.post_processor is not None:
            output = self.post_process(output)

        if punct_post_process:
            # Moses detokenizer only for English; Indic languages use post_process_punct() only
            if self.moses_detokenizer is not None:
                output = self.moses_detokenizer.detokenize([output], unescape=False)
            output = post_process_punct(input=original_text, normalized_text=output)
        return output

    def normalize_line(
        self,
        line: str,
        verbose: bool = False,
        punct_pre_process=False,
        punct_post_process=True,
        text_field: str = "text",
        output_field: str = "normalized",
        **kwargs,
    ):
        """
        Normalizes "text_field" in line from a .json manifest

        Args:
            line: line of a .json manifest
            verbose: set to True to see intermediate output of normalization
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            text_field: name of the field in the manifest to normalize
            output_field: name of the field in the manifest to save normalized text
        """
        line = json.loads(line)

        normalized_text = self.normalize(
            text=line[text_field],
            verbose=verbose,
            punct_pre_process=punct_pre_process,
            punct_post_process=punct_post_process,
            **kwargs,
        )
        line[output_field] = normalized_text
        return line

    def normalize_manifest(
        self,
        manifest: str,
        n_jobs: int = 1,
        punct_pre_process: bool = False,
        punct_post_process: bool = False,
        batch_size: int = 300,
        output_filename: Optional[str] = None,
        text_field: str = "text",
        verbose: bool = False,
        **kwargs,
    ):
        """
        Normalizes "text_field" from .json manifest.

        Args:
            manifest: path to .json manifest file
            n_jobs: the maximum number of concurrently running jobs. If -1 all CPUs are used. If 1 is given,
                no parallel computing code is used at all, which is useful for debugging. For n_jobs below -1,
                (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one are used.
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            batch_size: number of samples to process per iteration (int)
            output_filename: path to .json file to save normalized text
            text_field: name of the field in the manifest to normalize
        """

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        source_path = Path(manifest)
        target = Path(output_filename) if output_filename else source_path.with_name(
            source_path.stem + "_normalized" + source_path.suffix
        )
        if source_path.resolve() == target.resolve():
            raise ValueError("output_filename must differ from the input manifest")

        def process_batch(batch):
            return "".join(
                json.dumps(self.normalize_line(
                    line, verbose=verbose, punct_pre_process=punct_pre_process,
                    punct_post_process=punct_post_process, text_field=text_field, **kwargs
                ), ensure_ascii=False) + "\n"
                for line in batch
            )

        temporary_path = None
        try:
            with source_path.open(encoding="utf-8") as source, tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=target.parent, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                batches = iter(lambda: list(itertools.islice(source, batch_size)), [])
                results = Parallel(n_jobs=n_jobs, return_as="generator")(
                    delayed(process_batch)(batch) for batch in batches
                )
                for result in results:
                    temporary.write(result)
            os.replace(temporary_path, target)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        logger.info("Normalized manifest saved at %s", target)

    def split_text_into_sentences(self, text: str, additional_split_symbols: str = "") -> List[str]:
        r"""
        Split text into sentences.

        Args:
            text: text
            additional_split_symbols: Symbols to split sentences if eos sentence split resulted in a long sequence.
                Use '|' as a separator between symbols, for example: ';|:'. Use '\s' to split by space.

        Returns list of sentences
        """
        lower_case_unicode = ""
        upper_case_unicode = ""

        # end of quoted speech - to be able to split sentences by full stop
        text = re.sub(r"([\.\?\!])([\"\'])", r"\g<2>\g<1> ", text)

        # remove extra space
        text = re.sub(r" +", " ", text)

        # remove space in the middle of the lower case abbreviation to avoid splitting into separate sentences
        matches = re.findall(rf"[a-z{lower_case_unicode}]\.\s[a-z{lower_case_unicode}]\.", text)
        for match in matches:
            text = text.replace(match, match.replace(". ", "."))

        # Read and split transcript by utterance (roughly, sentences)
        split_pattern = rf"(?<!\w\.\w.)(?<![A-Z{upper_case_unicode}][a-z{lower_case_unicode}]+\.)(?<![A-Z{upper_case_unicode}]\.)(?<=\.|\?|\!|\.”|\?”\!”)\s(?![0-9]+[a-z]*\.)"
        sentences = regex.split(split_pattern, text)
        sentences = additional_split(sentences, additional_split_symbols)
        return sentences

    def _permute(self, d: OrderedDict) -> List[str]:
        """
        Creates reorderings of dictionary elements and serializes as strings

        Args:
            d: (nested) dictionary of key value pairs

        Return permutations of different string serializations of key value pairs
        """
        l = []
        if PRESERVE_ORDER_KEY in d.keys():
            d_permutations = [d.items()]
        else:
            d_permutations = itertools.permutations(d.items())
        for perm in d_permutations:
            subl = [""]
            for k, v in perm:
                if isinstance(v, str):
                    subl = ["".join(x) for x in itertools.product(subl, [f"{k}: \"{v}\" "])]
                elif isinstance(v, OrderedDict):
                    rec = self._permute(v)
                    subl = ["".join(x) for x in itertools.product(subl, [f" {k} {{ "], rec, [f" }} "])]
                elif isinstance(v, bool):
                    subl = ["".join(x) for x in itertools.product(subl, [f"{k}: true "])]
                else:
                    raise ValueError("Key: " + str(k) + " Value: " + str(v))
            l.extend(subl)
        return l

    def generate_permutations(self, tokens: List[dict]):
        """
        Generates permutations of string serializations of list of dictionaries

        Args:
            tokens: list of dictionaries

        Returns string serialization of list of dictionaries
        """

        return ("".join(parts) for parts in itertools.product(*(self._permute(token) for token in tokens)))

    def find_tags(self, text: str) -> 'pynini.FstLike':
        """
        Given text use tagger Fst to tag text

        Args:
            text: sentence

        Returns: tagged lattice
        """
        lattice = text @ self.tagger.fst
        return lattice

    @staticmethod
    def select_tag(lattice: 'pynini.FstLike') -> str:
        """
        Given tagged lattice return shortest path

        Args:
            lattice: pynini.FstLike tag lattice

        Returns: shortest path
        """
        if not lattice.num_states():
            raise ValueError("No classification path for the input")
        tagged_text = pynini.shortestpath(lattice, nshortest=1, unique=True).string()
        return tagged_text

    def find_verbalizer(self, tagged_text: str) -> 'pynini.FstLike':
        """
        Given tagged text creates verbalization lattice
        This is context-independent.

        Args:
            tagged_text: input text

        Returns: verbalized lattice
        """
        lattice = tagged_text @ self.verbalizer.fst
        return lattice

    @staticmethod
    def select_verbalizer(lattice: 'pynini.FstLike') -> str:
        """
        Given verbalized lattice return shortest path

        Args:
            lattice: verbalization lattice
            text: full text line to raise in case of an exception

        Returns: shortest path
        """
        output = pynini.shortestpath(lattice, nshortest=1, unique=True).string()
        # lattice = output @ self.verbalizer.punct_graph
        # output = pynini.shortestpath(lattice, nshortest=1, unique=True).string()
        return output

    def post_process(self, normalized_text: 'pynini.FstLike') -> str:
        """
        Runs post-processing graph on normalized text

        Args:
            normalized_text: normalized text

        Returns: shortest path
        """
        normalized_text = normalized_text.strip()
        if not normalized_text:
            return normalized_text
        normalized_text = pynini.escape(normalized_text)

        if self.post_processor is not None:
            normalized_text = top_rewrite(normalized_text, self.post_processor.fst)
        return normalized_text

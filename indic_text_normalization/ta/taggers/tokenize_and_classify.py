# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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

import logging
import os

import pynini
from indic_text_normalization.grammar_utils import exclude
from pynini.lib import pynutil

from indic_text_normalization.ta.graph_utils import (
    NEMO_DIGIT,
    NEMO_SPACE,
    NEMO_TA_DIGIT,
    NEMO_SIGMA,
    NEMO_WHITE_SPACE,
    NEMO_ALPHA,
    GraphFst,
    delete_extra_space,
    delete_space,
    generator_main,
)
from indic_text_normalization.ta.taggers.cardinal import CardinalFst
from indic_text_normalization.ta.taggers.date import DateFst
from indic_text_normalization.ta.taggers.decimal import DecimalFst
from indic_text_normalization.ta.taggers.fraction import FractionFst
from indic_text_normalization.ta.taggers.measure import MeasureFst
from indic_text_normalization.ta.taggers.money import MoneyFst
from indic_text_normalization.ta.taggers.ordinal import OrdinalFst
from indic_text_normalization.ta.taggers.power import PowerFst
from indic_text_normalization.ta.taggers.punctuation import PunctuationFst
from indic_text_normalization.ta.taggers.scientific import ScientificFst
from indic_text_normalization.ta.taggers.telephone import TelephoneFst
from indic_text_normalization.ta.taggers.time import TimeFst
from indic_text_normalization.ta.taggers.whitelist import WhiteListFst
from indic_text_normalization.ta.taggers.word import WordFst


from indic_text_normalization.ta.taggers.serial import SerialFst

class ClassifyFst(GraphFst):
    def __init__(
        self,
        input_case: str,
        deterministic: bool = True,
        cache_dir: str = None,
        overwrite_cache: bool = False,
        whitelist: str = None,
    ):
        super().__init__(name="tokenize_and_classify", kind="classify", deterministic=deterministic)

        far_file = None
        if cache_dir is not None and cache_dir != "None":
            os.makedirs(cache_dir, exist_ok=True)
            whitelist_file = os.path.basename(whitelist) if whitelist else ""
            far_file = os.path.join(
                cache_dir,
                f"ta_tn_{deterministic}_deterministic_{input_case}_{whitelist_file}_tokenize.far",
            )
        if not overwrite_cache and far_file and os.path.exists(far_file):
            self.fst = pynini.Far(far_file, mode="r")["tokenize_and_classify"]
            logging.info(f"ClassifyFst.fst was restored from {far_file}.")
        else:
            logging.info(f"Creating ClassifyFst grammars.")

            cardinal = CardinalFst(deterministic=deterministic)
            cardinal_graph = cardinal.fst

            decimal = DecimalFst(cardinal=cardinal, deterministic=deterministic)
            decimal_graph = decimal.fst

            fraction = FractionFst(cardinal=cardinal, deterministic=deterministic)
            fraction_graph = fraction.fst

            timefst = TimeFst(cardinal=cardinal)
            time_graph = timefst.fst

            datefst = DateFst(cardinal=cardinal)
            date_graph = datefst.fst

            money = MoneyFst(cardinal=cardinal)
            money_graph = money.fst

            measure = MeasureFst(cardinal=cardinal, decimal=decimal, deterministic=deterministic)
            measure_graph = measure.fst

            telephone = TelephoneFst(deterministic=deterministic)
            telephone_graph = exclude(telephone.fst, decimal_graph, date_graph)

            ordinal = OrdinalFst(cardinal=cardinal, deterministic=deterministic)
            ordinal_graph = ordinal.fst

            from indic_text_normalization.ta.taggers.math import MathFst
            math = MathFst(cardinal=cardinal, deterministic=deterministic)
            math_graph = math.fst

            scientific = ScientificFst(cardinal=cardinal, deterministic=deterministic)
            scientific_graph = scientific.fst

            power = PowerFst(cardinal=cardinal, deterministic=deterministic)
            power_graph = power.fst

            serial = SerialFst(cardinal=cardinal, ordinal=ordinal, deterministic=deterministic)
            serial_graph = serial.fst

            whitelist_graph = WhiteListFst(
                input_case=input_case, deterministic=deterministic, input_file=whitelist
            ).fst

            punctuation = PunctuationFst(deterministic=deterministic)
            punct_graph = punctuation.fst

            classify = (
                pynutil.add_weight(whitelist_graph, 1.01)
                | pynutil.add_weight(telephone_graph, 0.5)  # Telephone highest priority (numbers with dashes)
                | pynutil.add_weight(measure_graph, 1.03)  # Measure before date/time (12 kg should be measure)
                | pynutil.add_weight(date_graph, 1.04)  # Date before time (dates with separators)
                | pynutil.add_weight(time_graph, 1.05)  # Higher priority for times
                | pynutil.add_weight(fraction_graph, 1.06)  # Fraction before cardinal (3/4 should be fraction, not cardinal)
                | pynutil.add_weight(decimal_graph, 1.08)
                | pynutil.add_weight(cardinal_graph, 1.1)
                | pynutil.add_weight(money_graph, 1.1)
                | pynutil.add_weight(ordinal_graph, 1.1)
                | pynutil.add_weight(scientific_graph, 1.17)
                | pynutil.add_weight(power_graph, 1.18)
                | pynutil.add_weight(math_graph, 1.2)  # Math expressions lowest priority (avoid matching dashes as minus)
                | pynutil.add_weight(serial_graph, 1.12)  # Serial numbers
            )

            word_graph = WordFst(punctuation=punctuation, deterministic=deterministic).fst

            punct = pynutil.insert("tokens { ") + pynutil.add_weight(punct_graph, weight=2.1) + pynutil.insert(" }")
            punct = pynini.closure(
                pynini.union(
                    pynini.compose(pynini.closure(NEMO_WHITE_SPACE, 1), delete_extra_space),
                    (pynutil.insert(NEMO_SPACE) + punct),
                ),
                1,
            )

            classify = pynini.union(classify, pynutil.add_weight(word_graph, 100))
            token = pynutil.insert("tokens { ") + classify + pynutil.insert(" }")
            token_plus_punct = (
                pynini.closure(punct + pynutil.insert(NEMO_SPACE))
                + token
                + pynini.closure(pynutil.insert(NEMO_SPACE) + punct)
            )

            graph = token_plus_punct + pynini.closure(
                pynini.union(
                    pynini.compose(pynini.closure(NEMO_WHITE_SPACE, 1), delete_extra_space),
                    (pynutil.insert(NEMO_SPACE) + punct + pynutil.insert(NEMO_SPACE)),
                )
                + token_plus_punct
            )

            graph = delete_space + graph + delete_space
            graph = pynini.union(graph, punct)

            # Replace hyphen used as a joiner between digits and Tamil letters with a SPACE, e.g.
            #   "3.14-அங்கு" -> "3.14 அங்கு"
            ta_block = pynini.union(*[chr(i) for i in range(0x0B80, 0x0C00)]).optimize()
            left_ctx = pynini.union(NEMO_DIGIT, NEMO_TA_DIGIT).optimize()
            right_ctx = ta_block
            joiner_hyphen_to_space = pynini.cdrewrite(pynini.cross("-", " "), left_ctx, right_ctx, NEMO_SIGMA)

            # Insert space between mathematical symbols (√, ∑, ∫, etc.) and following digits/letters
            # Example: "√2" -> "√ 2", "∑x" -> "∑ x"
            math_symbols = pynini.union("√", "∑", "∏", "∫", "∬", "∭", "∮", "∂", "∇").optimize()
            following_char = pynini.union(NEMO_DIGIT, NEMO_TA_DIGIT, NEMO_ALPHA).optimize()
            math_symbol_to_spaced = pynini.cdrewrite(pynutil.insert(" "), math_symbols, following_char, NEMO_SIGMA)

            self.fst = (math_symbol_to_spaced @ joiner_hyphen_to_space @ graph).optimize()

            if far_file:
                generator_main(far_file, {"tokenize_and_classify": self.fst})
                logging.info(f"ClassifyFst grammars are saved to {far_file}.")


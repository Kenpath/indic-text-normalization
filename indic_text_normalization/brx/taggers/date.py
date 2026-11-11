# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import pynini
from pynini.lib import pynutil

from indic_text_normalization.brx.graph_utils import (
    NEMO_DIGIT,
    NEMO_BRX_DIGIT,
    NEMO_BRX_NON_ZERO,
    NEMO_BRX_ZERO,
    GraphFst,
    insert_space,
    # Backward compatibility aliases
    NEMO_HI_DIGIT,
    NEMO_HI_NON_ZERO,
    NEMO_HI_ZERO,
)
from indic_text_normalization.brx.utils import get_abs_path

# Convert Arabic digits (0-9) to Bodo digits (०-९)
arabic_to_brx_digit = pynini.string_map([
    ("0", "०"), ("1", "१"), ("2", "२"), ("3", "३"), ("4", "४"),
    ("5", "५"), ("6", "६"), ("7", "७"), ("8", "८"), ("9", "९")
]).optimize()
arabic_to_brx_number = pynini.closure(arabic_to_brx_digit).optimize()
# Backward compatibility alias
arabic_to_hindi_number = arabic_to_brx_number

days = pynini.string_file(get_abs_path("data/date/days.tsv"))
months = pynini.string_file(get_abs_path("data/date/months.tsv"))
year_suffix = pynini.string_file(get_abs_path("data/date/year_suffix.tsv"))
digit = pynini.string_file(get_abs_path("data/numbers/digit.tsv"))
teens_ties = pynini.string_file(get_abs_path("data/numbers/teens_and_ties.tsv"))
teens_and_ties = pynutil.add_weight(teens_ties, -0.1)

# Read suffixes from file into a list
with open(get_abs_path("data/date/suffixes.tsv"), "r", encoding="utf-8") as f:
    suffixes_list = f.read().splitlines()
with open(get_abs_path("data/date/prefixes.tsv"), "r", encoding="utf-8") as f:
    prefixes_list = f.read().splitlines()

# Create union of suffixes and prefixes
suffix_union = pynini.union(*suffixes_list)
prefix_union = pynini.union(*prefixes_list)


class DateFst(GraphFst):
    """
    Finite state transducer for classifying date, e.g.
        "०१-०४-२०२४" -> date { day: "एक" month: "अप्रैल" year: "दो हज़ार चौबीस" }
        "०४-०१-२०२४" -> date { month: "अप्रैल" day: "एक" year: "दो हज़ार चौबीस" }


    Args:
        cardinal: cardinal GraphFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="date", kind="classify")

        # Support both Bodo and Arabic digits for dates
        # Year patterns: 4-digit years (e.g., 2024, २०२४)
        # Pattern for thousands: X0XX (e.g., 2024 -> 2०24)
        # Pattern for hundreds: X1-9XX (e.g., 1999 -> 1९99)
        
        # Year pattern definitions
        year_pattern_thousands = (NEMO_BRX_DIGIT + NEMO_BRX_ZERO + NEMO_BRX_DIGIT + NEMO_BRX_DIGIT)
        year_pattern_hundreds = (NEMO_BRX_DIGIT + NEMO_BRX_NON_ZERO + NEMO_BRX_DIGIT + NEMO_BRX_DIGIT)
        
        # Bodo digits for year patterns
        brx_year_thousands = pynini.compose(
            year_pattern_thousands, cardinal.graph_thousands
        )
        brx_year_hundreds_as_thousands = pynini.compose(
            year_pattern_hundreds, cardinal.graph_hundreds_as_thousand
        )
        
        # Arabic digits for year patterns - convert to Bodo first
        # Convert 4-digit Arabic year (e.g., "2024") to Bodo ("२०२४"), then match patterns
        arabic_year_4digits = (NEMO_DIGIT + NEMO_DIGIT + NEMO_DIGIT + NEMO_DIGIT)
        # Convert Arabic to Bodo
        arabic_to_brx_year = arabic_year_4digits @ arabic_to_brx_number
        
        # Match converted Bodo year against patterns and compose with cardinal
        arabic_year_thousands = pynini.compose(
            arabic_to_brx_year,
            pynini.compose(year_pattern_thousands, cardinal.graph_thousands)
        )
        arabic_year_hundreds_as_thousands = pynini.compose(
            arabic_to_brx_year,
            pynini.compose(year_pattern_hundreds, cardinal.graph_hundreds_as_thousand)
        )
        
        # Combined year graphs (supports both Bodo and Arabic digits)
        graph_year_thousands = brx_year_thousands | arabic_year_thousands
        graph_year_hundreds_as_thousands = brx_year_hundreds_as_thousands | arabic_year_hundreds_as_thousands

        cardinal_graph = pynini.union(
            digit, teens_and_ties, cardinal.graph_hundreds, graph_year_thousands, graph_year_hundreds_as_thousands
        )

        graph_year = pynini.union(graph_year_thousands, graph_year_hundreds_as_thousands)

        delete_dash = pynutil.delete("-")
        delete_slash = pynutil.delete("/")

        # Support both Bodo and Arabic digits for days and months
        # Bodo digits path: Bodo digits -> days/months mapping
        brx_days_graph = pynutil.insert("day: \"") + days + pynutil.insert("\"") + insert_space
        brx_months_graph = pynutil.insert("month: \"") + months + pynutil.insert("\"") + insert_space
        
        # Arabic digits path: Arabic digits -> convert to Bodo -> days/months mapping
        # Day pattern: 1-31 (can have leading zero: 01-09, or no leading zero: 1-31)
        # Match 1-2 digit Arabic numbers
        arabic_day_input = pynini.closure(NEMO_DIGIT, 1, 2)
        arabic_days_graph = pynutil.insert("day: \"") + pynini.compose(
            arabic_day_input,
            arabic_to_brx_number @ days
        ) + pynutil.insert("\"") + insert_space
        
        # Month pattern: 1-12 (can have leading zero: 01-09, or no leading zero: 1-12)
        # Match 1-2 digit Arabic numbers
        arabic_month_input = pynini.closure(NEMO_DIGIT, 1, 2)
        arabic_months_graph = pynutil.insert("month: \"") + pynini.compose(
            arabic_month_input,
            arabic_to_brx_number @ months
        ) + pynutil.insert("\"") + insert_space
        
        # Combined graphs (supports both Bodo and Arabic digits)
        days_graph = brx_days_graph | arabic_days_graph
        months_graph = brx_months_graph | arabic_months_graph

        years_graph = pynutil.insert("year: \"") + graph_year + pynutil.insert("\"") + insert_space

        graph_dd_mm = days_graph + delete_dash + months_graph

        graph_mm_dd = months_graph + delete_dash + days_graph

        graph_mm_dd += pynutil.insert(" preserve_order: true ")

        # Graph for era
        era_graph = pynutil.insert("era: \"") + year_suffix + pynutil.insert("\"") + insert_space

        range_graph = pynini.cross("-", "से")

        # Graph for year - support both Bodo and Arabic digits
        # Bodo digits path
        brx_century_input = pynini.closure(NEMO_BRX_DIGIT, 1)
        brx_century_number = pynini.compose(brx_century_input, cardinal_graph) + pynini.accep("वीं")
        
        # Arabic digits path
        arabic_century_input = pynini.closure(NEMO_DIGIT, 1)
        arabic_century_number = pynini.compose(
            arabic_century_input,
            arabic_to_brx_number @ cardinal_graph
        ) + pynini.accep("वीं")
        
        century_number = brx_century_number | arabic_century_number
        century_text = pynutil.insert("era: \"") + century_number + pynutil.insert("\"") + insert_space

        # Updated logic to use suffix_union
        year_number = graph_year + suffix_union
        year_text = pynutil.insert("era: \"") + year_number + pynutil.insert("\"") + insert_space

        # Updated logic to use prefix_union
        year_prefix = pynutil.insert("era: \"") + prefix_union + insert_space + graph_year + pynutil.insert("\"")

        delete_separator = pynini.union(delete_dash, delete_slash)
        graph_dd_mm_yyyy = days_graph + delete_separator + months_graph + delete_separator + years_graph

        graph_yyyy_mm_dd = years_graph + delete_dash + months_graph + delete_dash + days_graph

        graph_mm_dd_yyyy = months_graph + delete_separator + days_graph + delete_separator + years_graph

        graph_mm_dd_yyyy += pynutil.insert(" preserve_order: true ")

        graph_mm_yyyy = months_graph + delete_dash + insert_space + years_graph

        graph_year_suffix = era_graph

        graph_range = (
            pynutil.insert("era: \"")
            + cardinal_graph
            + insert_space
            + range_graph
            + insert_space
            + cardinal_graph
            + pynutil.insert("\"")
            + pynutil.insert(" preserve_order: true ")
        )

        # default assume dd_mm_yyyy

        final_graph = (
            pynutil.add_weight(graph_dd_mm, -0.001)
            | graph_mm_dd
            | pynutil.add_weight(graph_dd_mm_yyyy, -0.001)
            | graph_yyyy_mm_dd
            | graph_mm_dd_yyyy
            | pynutil.add_weight(graph_mm_yyyy, -0.2)
            | pynutil.add_weight(graph_year_suffix, -0.001)
            | pynutil.add_weight(graph_range, -0.005)
            | pynutil.add_weight(century_text, -0.001)
            | pynutil.add_weight(year_text, -0.001)
            | pynutil.add_weight(year_prefix, -0.009)
        )

        self.final_graph = final_graph.optimize()

        self.fst = self.add_tokens(self.final_graph)

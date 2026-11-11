# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
from indic_text_normalization.grammar_utils import digit_aliases, labels
from pynini.lib import pynutil

from indic_text_normalization.ml.graph_utils import GraphFst
from indic_text_normalization.ml.taggers.cardinal import CardinalFst
from indic_text_normalization.ml.utils import get_abs_path, load_labels


class OrdinalFst(GraphFst):
    """
    Finite state transducer for classifying Malayalam ordinals, e.g.
        ൧൦ാം -> ordinal { integer: "പത്ത്ാം" }
        ൨൧ാം -> ordinal { integer: "इक्ന്റെसാം" }

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: CardinalFst, deterministic: bool = True):
        super().__init__(name="ordinal", kind="classify", deterministic=deterministic)

        suffixes_list = pynini.string_file(get_abs_path("data/ordinal/suffixes.tsv"))
        suffixes_map = pynini.string_map(
            [(row[0], row[1]) for row in load_labels(get_abs_path("data/ordinal/suffixes_map.tsv"))
             if len(row) == 2 and row[0] and not row[0].isdecimal()]
        )
        # Only match non-empty suffixes (exclude empty string)
        non_empty_suffixes = pynini.difference(suffixes_list, pynini.accep("")).optimize()
        suffixes_fst = pynini.union(non_empty_suffixes, suffixes_map)
        exceptions = pynini.string_map(digit_aliases(labels("ml", "ordinal/exceptions.tsv")))

        # Ordinals: cardinal number + ordinal suffix
        # e.g., ൧൦ + वाँ -> പത്ത് + वाँ -> പത്ത്वाँ
        # The cardinal.final_graph handles both Malayalam (൦-൯) and Arabic (0-9) digits
        graph = cardinal.final_graph + suffixes_fst
        exceptions = pynutil.add_weight(exceptions, -0.1)
        graph = pynini.union(exceptions, graph)

        # Store graph before tokenization (needed for serial tagger)
        self.graph = graph.optimize()

        final_graph = pynutil.insert("integer: \"") + self.graph + pynutil.insert("\"")
        final_graph = self.add_tokens(final_graph)

        self.fst = final_graph.optimize()

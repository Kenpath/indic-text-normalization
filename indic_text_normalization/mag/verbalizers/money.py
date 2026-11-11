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

from indic_text_normalization.grammar_utils import money_verbalizer
from indic_text_normalization.mag.graph_utils import GraphFst


class MoneyFst(GraphFst):
    """Verbalize currency amounts using this language's major/minor-unit data."""

    def __init__(self):
        super().__init__(name="money", kind="verbalize")
        self.fst = self.delete_tokens(money_verbalizer("mag")).optimize()

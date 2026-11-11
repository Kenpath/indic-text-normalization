"""Shared grammar operations and data loading for language-specific FSTs."""

from pathlib import Path
import unicodedata

import pynini
from pynini.lib import pynutil, utf8


def labels(lang, relative_path, optional=False):
    path = Path(__file__).parent / lang / "data" / relative_path
    if optional and not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as source:
        return [line.rstrip().split("\t")[:2] for line in source if "\t" in line]


def digit_aliases(rows):
    """Accept native and ASCII digit spellings without changing the spoken label."""
    return rows + [("".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in key), value)
                   for key, value in rows]


def exclude(graph, *entities):
    """Reserve explicit entity formats instead of resolving them by FST weights."""
    blocked = pynini.arcmap(pynini.union(*entities).project("input"), map_type="rmweight").optimize()
    return (pynini.difference(pynini.closure(utf8.VALID_UTF8_CHAR), blocked) @ graph).optimize()


def minor_amount(cardinal_graph, lang):
    """Read one/two decimal currency digits as hundredths, in either digit script."""
    zero = next(key for key, _ in labels(lang, "numbers/zero.tsv") if key.isdecimal())
    digits = [(str(i), str(i)) for i in range(10)]
    digits += [(chr(ord(zero) + i), str(i)) for i in range(10)]
    convert = pynini.string_map(digits)
    hundredths = pynini.string_map(
        [(f"{i:02}", str(i)) for i in range(100)] + [(str(i), str(i * 10)) for i in range(10)]
    )
    return (pynini.closure(convert, 1, 2) @ hundredths @ cardinal_graph).optimize()


def precise_money(cardinal_graph, lang):
    """Keep amounts with more than two decimal places instead of splitting or rounding them."""
    currency = pynutil.insert('currency_maj: "') + pynini.string_map(
        labels(lang, "money/currency.tsv")
    ) + pynutil.insert('" ')
    digit = pynini.string_map([(str(i), str(i)) for i in range(10)]) @ cardinal_graph
    integer = pynutil.insert('integer_part: "') + cardinal_graph + pynutil.insert('" ')
    fractional = (pynutil.insert('fractional_part: "')
                  + digit + pynini.closure(pynutil.insert(" ") + digit, 2)
                  + pynutil.insert('" currency_min: "decimal"'))
    amount = integer + pynutil.delete(".") + fractional
    space = pynutil.delete(pynini.closure(" "))
    sign = pynini.closure(pynini.cross("-", 'negative: "true" '), 0, 1)
    return sign + (currency + space + amount | amount + space + pynutil.insert(" ") + currency)


def money_verbalizer(lang):
    """Shared money syntax; each language supplies its own currency and zero words."""
    not_quote = pynini.difference(utf8.VALID_UTF8_CHAR, '"')
    space = pynutil.delete(pynini.closure(" "))

    def field(name):
        return pynutil.delete(f'{name}: "') + pynini.closure(not_quote, 1) + pynutil.delete('"')

    major = dict(labels(lang, "money/major_minor_currencies.tsv"))
    symbols = dict(labels(lang, "math_operations.tsv"))
    integer, fraction = field("integer_part"), field("fractional_part")
    zero = pynini.union(*[value for _, value in labels(lang, "numbers/zero.tsv")])
    zero_integer = pynutil.delete('integer_part: "') + pynutil.delete(zero) + pynutil.delete('"')
    alternatives = [integer + space + pynutil.insert(" ") + field("currency_maj")]
    for currency, minor in major.items():
        currency_field = pynutil.delete(f'currency_maj: "{currency}"')
        cents = fraction + space + pynini.cross('currency_min: "centiles"', " " + minor)
        alternatives.append(integer + space + currency_field + pynutil.insert(" " + currency + " ") + space + cents)
        alternatives.append(pynutil.add_weight(zero_integer + space + currency_field + space + cents, -0.1))
        alternatives.append(integer + space + currency_field + pynutil.insert(" " + symbols["."] + " ") + space + fraction + space
                            + pynutil.delete('currency_min: "decimal"') + pynutil.insert(" " + currency))
    # Keep signs in currency amounts rather than silently dropping them.
    sign = pynini.closure(pynini.cross('negative: "true"', symbols["-"] + " ") + space, 0, 1)
    return sign + pynini.union(*alternatives)

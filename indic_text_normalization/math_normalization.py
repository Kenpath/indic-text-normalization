"""Read structured mathematics without evaluating it or changing numeric precision."""

import ast
import importlib
import re
import unicodedata
import xml.etree.ElementTree as ET
from functools import cached_property, lru_cache

import regex
from pynini.lib.rewrite import top_rewrite

from indic_text_normalization.grammar_utils import labels

SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
DECIMAL = r"(?:\d+(?:\.\d*)?|\.\d+)"
NUMBER = DECIMAL + r"(?:[eE][+-]?\d+)?"
MEASURE_NUMBER = r"(?:(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d+)?|" + NUMBER + ")"
FRACTION = r"(?:\d+\s+)?\d+\s*/\s*\d+"
RANGE = rf"{MEASURE_NUMBER}\s*[-–]\s*{MEASURE_NUMBER}"
SCIENTIFIC = re.compile(rf"(?<![\w.])[+-]?{DECIMAL}[eE][+-]?\d+(?!\w|\.\d)")
ELECTRONIC = regex.compile(r"(?:https?://|www\.)\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
MARKED = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]|\$\$(.*?)\$\$|(?<!\$)\$([^$\n]+)\$(?!\$)", re.S)
OPERATORS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "power",
    ast.Eq: "=", ast.NotEq: "≠", ast.Lt: "<", ast.Gt: ">", ast.LtE: "≤", ast.GtE: "≥", ast.Is: "≈",
}
FUNCTIONS = {"sqrt", "sin", "cos", "tan", "log", "ln", "exp", "abs"}


class MathNormalizer:
    """One parser for all locales; operators and numbers use existing language data."""

    def __init__(self, lang, read_quantity):
        self.lang = lang
        self.read_quantity = read_quantity
        self.words = dict(labels(lang, "whitelist/symbol.tsv", optional=True))
        self.words.update(labels(lang, "greek.tsv", optional=True))
        self.words.update(labels(lang, "math_operations.tsv"))
        for char in "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ":
            if char not in self.words and char.lower() in self.words:
                self.words[char] = self.words[char.lower()]
        self.units = dict(labels(lang, "measure/unit.tsv", optional=True))
        if "%" in self.words:
            self.units["%"] = self.words["%"]
        for first, second in [("L", "l"), ("mL", "ml"), ("kL", "kl"), ("kW", "KW"), ("kHz", "KHz")]:
            if first in self.units or second in self.units:
                value = self.units.get(first, self.units.get(second))
                self.units.setdefault(first, value)
                self.units.setdefault(second, value)
        for unit, spoken in list(self.units.items()):
            if "µ" in unit or "μ" in unit:
                self.units.setdefault(unit.replace("µ", "μ"), spoken)
                self.units.setdefault(unit.replace("μ", "µ"), spoken)
        # These legacy table entries are multiplication operators, not units.
        for operator in ("x", "X", "*"):
            self.units.pop(operator, None)
        unit = "(?:" + "|".join(re.escape(unit) for unit in sorted(self.units, key=len, reverse=True)) + ")"
        powered_unit = unit + r"(?:\s*\^\s*[+-]?\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)?"
        self.unit_token = re.compile(
            "(" + unit + r")(?:(?:\^([+-]?\d+))|([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+))?"
        )
        self.measurement = re.compile(
            rf"(?<![\w.,/:−–-])([+−-]?(?:{FRACTION}|{RANGE}|{MEASURE_NUMBER}))\s*"
            rf"({powered_unit}(?:\s*[/·⋅*]\s*{powered_unit})*)(?![\w⁰¹²³⁴⁵⁶⁷⁸⁹^/*·⋅])"
        )

    @cached_property
    def cardinal(self):
        module = importlib.import_module(f"indic_text_normalization.{self.lang}.taggers.cardinal")
        cardinal = module.CardinalFst()
        # Mathematics must not apply the English phone-number heuristic to integer operands.
        return cardinal.graph if self.lang == "en" else cardinal.final_graph

    @lru_cache(maxsize=512)
    def number(self, text):
        text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
        scientific = re.fullmatch(r"(.+)[eE]([+-]?\d+)", text)
        if scientific:
            base, exponent = scientific.groups()
            return f"{self.number(base)} {self.words['*']} {self.number('10')} {self.words['power']} {self.number(exponent)}"
        sign = ""
        if text.startswith(("-", "+")):
            sign, text = self.words[text[0]] + " ", text[1:]
        integer, point, fraction = text.partition(".")
        integer = integer.lstrip("0") or "0"
        if self.lang == "en":
            integer = integer.replace(",", "")
        result = top_rewrite(integer, self.cardinal)
        if point:
            if not fraction:
                raise ValueError("A decimal point needs fractional digits")
            result += " " + self.words["."] + " " + " ".join(top_rewrite(digit, self.cardinal) for digit in fraction)
        return sign + result

    def measure(self, amount, units):
        """Parse compound units completely; unknown units are not guessed."""
        amount = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in amount).replace("−", "-")
        fraction = re.fullmatch(r"([+-]?\d+)\s*/\s*(\d+)", amount)
        singular = amount.lstrip("+-") == "1" or bool(fraction and abs(int(fraction[1])) < int(fraction[2]))
        interval = re.fullmatch(rf"({MEASURE_NUMBER})\s*[-–]\s*({MEASURE_NUMBER})", amount)
        if interval and self.lang == "en":
            quantity = self.number(interval[1]) + " to " + self.number(interval[2])
        elif re.fullmatch(r"[+-]?(?:" + FRACTION + "|" + RANGE + ")", amount):
            quantity = self.read_quantity(re.sub(r"\s*([/–-])\s*", lambda m: "-" if m[1] == "–" else m[1], amount))
        else:
            quantity = self.number(amount)
        units = re.sub(r"\s*([/^*·⋅])\s*", r"\1", units)
        parts, position = [], 0
        while position < len(units):
            match = self.unit_token.match(units, position)
            if not match:
                raise ValueError(f"Unknown unit near {units[position:]!r}")
            unit, exponent, superscript = match.groups()
            spoken = self.units[unit]
            if self.lang == "en" and not parts and not singular:
                from indic_text_normalization.en.graph_utils import SINGULAR_TO_PLURAL
                head, per, tail = spoken.partition(" per ")
                spoken = top_rewrite(head, SINGULAR_TO_PLURAL) + per + tail
            parts.append(spoken)
            if exponent or superscript:
                parts.extend([self.words["power"], self.number(exponent or superscript.translate(SUPERSCRIPT))])
            position = match.end()
            if position < len(units):
                operator = units[position]
                if operator not in "/·⋅*":
                    raise ValueError("Expected a unit product or quotient")
                parts.append("per" if operator == "/" and self.lang == "en" else self.words["/" if operator == "/" else "*"])
                position += 1
                if position == len(units):
                    raise ValueError("Missing denominator/product unit")
        return quantity + " " + " ".join(parts)

    def normalize(self, text):
        if not isinstance(text, str):
            raise TypeError("A formula must be a string")
        if len(text) > 8192:
            raise ValueError("Formula exceeds 8192 characters")
        text = text.strip()
        if text.startswith("<") and "math" in text[:100]:
            text = self._mathml(text)
        else:
            for left, right in [("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")]:
                if text.startswith(left) and text.endswith(right):
                    text = text[len(left):-len(right)].strip()
                    break
            if "\\" in text:
                text = self._tex(text)
        if re.fullmatch(r"[+-]?" + NUMBER, text):
            return self.number(text)
        measurement = self.measurement.fullmatch(text)
        if measurement:
            try:
                return self.measure(*measurement.groups())
            except ValueError:
                pass  # A variable expression or scientific literal can look like a unit suffix.
        text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
        text = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)", lambda m: "**(" + m[0].translate(SUPERSCRIPT) + ")", text)
        text = re.sub(r"([₀₁₂₃₄₅₆₇₈₉]+)", lambda m: "[" + m[0].translate(SUBSCRIPT) + "]", text)
        text = re.sub(r"\b([A-Za-zα-ωΑ-Ω])_(\d+)\b", r"\1[\2]", text)
        for old, new in [("−", "-"), ("×", "*"), ("·", "*"), ("⋅", "*"), ("÷", "/"), ("^", "**"),
                         ("≤", "<="), ("≥", ">="), ("≠", "!="), ("≈", " is "), ("√", "sqrt")]:
            text = text.replace(old, new)
        text = re.sub(r"(?<![<>=!])=(?!=)", "==", text)
        text = re.sub(r"\bsqrt(?=\d)", "sqrt ", text)
        text = re.sub(r"\bsqrt\s+(" + NUMBER + ")", r"sqrt(\1)", text)
        text = re.sub(r"\bsqrt\s*([A-Za-zα-ωΑ-Ω])\b", r"sqrt(\1)", text)
        # Implicit multiplication: 2x, 2(x+1), (x+1)y, and adjacent variable letters.
        text = re.sub(r"(?<=[\d)])(?![eE][+-]?\d)(?=[A-Za-zα-ωΑ-Ω(])", "*", text)
        text = re.sub(r"\b([A-Za-z]{2,})\b", lambda m: m[0] if m[0] in FUNCTIONS | {"is"} else "*".join(m[0]) if len(m[0]) == 2 else m[0], text)
        text = text.strip()
        tree = ast.parse(text, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 512:
            raise ValueError("Formula exceeds 512 syntax nodes")
        return self._render(tree.body, text, 0)

    def _render(self, node, source, depth):
        if depth > 64:
            raise ValueError("Formula nesting exceeds 64 levels")
        def read(child):
            return self._render(child, source, depth + 1)
        def grouped(child):
            value = read(child)
            if isinstance(child, (ast.BinOp, ast.Compare, ast.UnaryOp)):
                return f"{self.words['(']} {value} {self.words[')']}"
            return value
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            literal = ast.get_source_segment(source, node)
            if not re.fullmatch(NUMBER, literal):
                raise ValueError("Only decimal numeric literals are supported")
            return self.number(literal)
        if isinstance(node, ast.Name):
            if re.fullmatch(r"[A-Za-z]", node.id):
                return node.id
            if node.id in self.words:
                return self.words[node.id]
            raise ValueError(f"Unknown mathematical identifier {node.id!r}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.words["-" if isinstance(node.op, ast.USub) else "+"] + " " + grouped(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return f"{grouped(node.left)} {self.words[OPERATORS[type(node.op)]]} {grouped(node.right)}"
        if isinstance(node, ast.Compare) and all(type(operator) in OPERATORS for operator in node.ops):
            parts = [grouped(node.left)]
            for operator, right in zip(node.ops, node.comparators):
                parts.extend([self.words[OPERATORS[type(operator)]], grouped(right)])
            return " ".join(parts)
        if isinstance(node, ast.Subscript):
            return grouped(node.value) + " " + self.words["_"] + " " + grouped(node.slice)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
            if len(node.args) != 1 or node.keywords:
                raise ValueError("Functions need exactly one positional argument")
            name = self.words.get("√" if node.func.id == "sqrt" else node.func.id, node.func.id)
            return name + " " + self.words["("] + " " + read(node.args[0]) + " " + self.words[")"]
        raise ValueError(f"Unsupported mathematical syntax: {type(node).__name__}")

    def expand(self, text, protect):
        """Normalize explicit math spans, whole formulas, scientific notation and compound units."""
        text = re.sub(r"<(?:\w+:)?math\b.*?</(?:\w+:)?math\s*>",
                      lambda match: " " + protect(self.normalize(match[0])) + " ", text, flags=re.S)
        text = ELECTRONIC.sub(lambda match: protect(match[0]), text)
        text = unicodedata.normalize("NFC", text)
        def marked(match):
            formula = next(part for part in match.groups() if part is not None)
            # A pair of dollar amounts in prose is not a LaTeX delimiter.
            if match[0].startswith("$") and not match[0].startswith("$$") and not re.search(r"[=^+*/√\\]", formula):
                return match[0]
            try:
                spoken = self.normalize(formula)
            except (ValueError, SyntaxError):
                if match[0].startswith("$") and not match[0].startswith("$$") and re.match(NUMBER, formula.strip()):
                    return match[0]  # Currency arithmetic such as "$5 + $10" is not a delimited formula.
                raise
            return " " + protect(spoken) + " "
        text = MARKED.sub(marked, text)
        if re.search(r"[=^√≤≥≠≈⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉*×÷]|[\w)\]]\s*\+", text):
            try:
                return protect(self.normalize(text))
            except (ValueError, SyntaxError, KeyError):
                pass  # Prose containing symbols still goes through the language classifier.
        def measurement(match):
            return protect(self.measure(*match.groups()))
        text = self.measurement.sub(measurement, text)
        return SCIENTIFIC.sub(lambda match: protect(self.number(match[0])), text)

    def _tex(self, text):
        """A bounded reader for common LaTeX math; unknown commands fail explicitly."""
        position = 0
        def sequence(closing=None, depth=0):
            nonlocal position
            if depth > 64:
                raise ValueError("LaTeX nesting exceeds 64 levels")
            result = []
            def group():
                nonlocal position
                while position < len(text) and text[position].isspace():
                    position += 1
                if position >= len(text) or text[position] != "{":
                    raise ValueError("LaTeX command requires a braced argument")
                position += 1
                return sequence("}", depth + 1)
            while position < len(text):
                char = text[position]
                position += 1
                if char == closing:
                    return "".join(result)
                if char == "}":
                    raise ValueError("Unmatched LaTeX brace")
                if char == "{":
                    result.append("(" + sequence("}", depth + 1) + ")")
                elif char == "_":
                    result.append("[" + group() + "]")
                elif char == "\\":
                    match = re.match(r"[A-Za-z]+|[,;! ]", text[position:])
                    if not match:
                        raise ValueError("Invalid LaTeX command")
                    command = match[0]
                    position += len(command)
                    if command == "frac":
                        numerator, denominator = group(), group()
                        result.append(f"(({numerator})/({denominator}))")
                    elif command == "sqrt":
                        result.append("sqrt(" + group() + ")")
                    elif command in {"left", "right", ",", ";", "!", " "}:
                        continue
                    elif command in FUNCTIONS:
                        result.append(command)
                    else:
                        aliases = {"times": "*", "cdot": "*", "div": "/", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "approx": "≈"}
                        greek = {unicodedata.name(c).split(" LETTER ")[-1].lower(): c for c in "αβγδεζηθικλμνξοπρστυφχψω"}
                        greek.update({unicodedata.name(c).split(" LETTER ")[-1].title(): c for c in "ΔΓΘΛΞΠΣΦΨΩ"})
                        value = aliases.get(command, greek.get(command))
                        if value is None:
                            raise ValueError(f"Unsupported LaTeX command \\{command}")
                        result.append(value)
                else:
                    result.append(char)
            if closing:
                raise ValueError("Unclosed LaTeX argument")
            return "".join(result)
        return sequence()

    def _mathml(self, text):
        if "<!" in text:
            raise ValueError("MathML declarations/entities are not supported")
        def read(element, depth=0):
            if depth > 64:
                raise ValueError("MathML nesting exceeds 64 levels")
            tag = element.tag.rsplit("}", 1)[-1]
            children = [read(child, depth + 1) for child in element]
            if tag in {"mn", "mi", "mo"} and not children:
                return element.text or ""
            if tag in {"math", "mrow"}:
                return "".join(children)
            if tag in {"mfrac", "msup", "msub"} and len(children) == 2:
                a, b = children
                return f"(({a})/({b}))" if tag == "mfrac" else f"({a})^({b})" if tag == "msup" else f"({a})[{b}]"
            if tag == "msqrt" and children:
                return "sqrt(" + "".join(children) + ")"
            raise ValueError(f"Unsupported MathML element {tag!r}")
        return read(ET.fromstring(text))

"""Comment-aware regex rule baselines evaluated at their single operating point."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Optional, Sequence

from vulnformer.eval.metrics import binary_classification_metrics

# Match C/C++ comments and string/char literals together so literals are preserved while comments strip cleanly.
_COMMENT_OR_STRING_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?\*/"
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
)


def strip_c_comments(code: Optional[str]) -> str:
    """Replace C/C++ line and block comments with spaces while keeping string literals intact."""
    if not code:
        return ""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("//") or token.startswith("/*"):
            return " "
        return token

    return _COMMENT_OR_STRING_RE.sub(_replace, str(code))


@dataclass
class RegexVulnerabilityBaseline:
    """Single-operating-point binary baseline flagging unsafe C/C++ API calls."""

    compiled_rules: dict[str, re.Pattern[str]]

    @classmethod
    def from_patterns(cls, patterns: Mapping[str, str]) -> "RegexVulnerabilityBaseline":
        if not patterns:
            raise ValueError("Regex rule set must not be empty.")
        compiled = {name: re.compile(expr) for name, expr in patterns.items()}
        return cls(compiled_rules=compiled)

    def predict_one(self, code: Optional[str]) -> tuple[int, list[str]]:
        stripped = strip_c_comments(code)
        hits = [name for name, pat in self.compiled_rules.items() if pat.search(stripped)]
        return (1 if hits else 0), hits

    def evaluate(
        self,
        codes: Sequence[str],
        y_true: Sequence[int],
    ) -> dict[str, Any]:
        """Evaluate at the fixed binary operating point (never top-fraction or AP)."""
        preds: list[int] = []
        rule_tp: dict[str, int] = {name: 0 for name in self.compiled_rules}
        rule_fp: dict[str, int] = {name: 0 for name in self.compiled_rules}

        for code, lbl_raw in zip(codes, y_true):
            lbl = int(lbl_raw)
            pred, hits = self.predict_one(code)
            preds.append(pred)
            for name in hits:
                if lbl == 1:
                    rule_tp[name] += 1
                else:
                    rule_fp[name] += 1

        op = binary_classification_metrics(y_true, preds)
        per_rule: list[dict[str, Any]] = []
        for name in self.compiled_rules:
            tp = rule_tp[name]
            fp = rule_fp[name]
            total_hits = tp + fp
            per_rule.append(
                {
                    "rule": name,
                    "hits": total_hits,
                    "tp": tp,
                    "fp": fp,
                    "precision": (tp / total_hits) if total_hits > 0 else 0.0,
                }
            )
        per_rule.sort(key=lambda r: (-r["hits"], -r["tp"], r["rule"]))
        return {
            "model_type": "regex_single_operating_point",
            "operating_point": op,
            "per_rule_hits": per_rule,
        }


def evaluate_regex_rule_sets(
    rule_sets: Mapping[str, Mapping[str, str]],
    codes: Sequence[str],
    y_true: Sequence[int],
) -> dict[str, Any]:
    """Evaluate all configured fixed regex rule sets (classic and broad)."""
    if not rule_sets:
        raise ValueError("regex_rule_sets must not be empty.")
    out: dict[str, Any] = {}
    for set_name, patterns in rule_sets.items():
        model = RegexVulnerabilityBaseline.from_patterns(patterns)
        out[str(set_name)] = model.evaluate(codes, y_true)
    return out

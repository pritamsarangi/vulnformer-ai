from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Any, Iterable, Optional

_HEX_RE = re.compile(r"^[0-9a-f]+$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_RAW_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_MIN_PREFIX_LEN = 7


def normalize_project_key(project: Optional[str]) -> str:
    """Return stripped lowercase project identifier; raise if empty."""
    key = (project or "").strip().lower()
    if not key:
        raise ValueError(f"Project identifier must not be empty, got {project!r}")
    return key


def strip_and_lowercase_commit(raw_commit: Optional[str]) -> tuple[str, bool, bool, bool]:
    """Strip text after '#' or '?' and lowercase; return (cleaned, is_raw_hex40, stripped, lowercased)."""
    if raw_commit is None:
        raise ValueError("Commit ID must not be None or empty.")
    original = str(raw_commit).strip()
    if not original:
        raise ValueError("Commit ID must not be empty.")

    is_raw_hex40 = bool(_RAW_HEX40_RE.match(original))
    stripped = re.split(r"[#?]", original, maxsplit=1)[0].strip()
    if not stripped:
        raise ValueError(f"Commit ID became empty after stripping fragment/query: {raw_commit!r}")
    was_stripped = stripped != original

    lowered = stripped.lower()
    was_lowercased = lowered != stripped
    return lowered, is_raw_hex40, was_stripped, was_lowercased


@dataclass(frozen=True)
class NormalizedCommitResult:
    """Canonical commit ID plus metadata for per-rule accounting."""

    canonical_commit: str
    project_key: str
    is_raw_hex40: bool
    was_stripped: bool
    was_lowercased: bool
    rule: str
    is_resolved_sha40: bool


class CommitNormalizer:
    """Deterministic normalizer supporting project-scoped >=7-char prefix matching."""

    def __init__(self, project_prefix7_index: dict[str, dict[str, set[str]]]) -> None:
        self._prefix7_index = project_prefix7_index

    @classmethod
    def from_project_commits(
        cls, pairs: Iterable[tuple[Optional[str], Optional[str]]]
    ) -> "CommitNormalizer":
        """Build per-project 7-char prefix index over all 40-char SHAs (post-strip/lower)."""
        index: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for project, raw_commit in pairs:
            proj_key = normalize_project_key(project)
            cleaned, _, _, _ = strip_and_lowercase_commit(raw_commit)
            if _HEX40_RE.match(cleaned):
                index[proj_key][cleaned[:_MIN_PREFIX_LEN]].add(cleaned)
        return cls({proj: dict(buckets) for proj, buckets in index.items()})

    def normalize(
        self, project: Optional[str], raw_commit: Optional[str]
    ) -> NormalizedCommitResult:
        """Apply exact normalization rules and classify how raw_commit resolved."""
        proj_key = normalize_project_key(project)
        cleaned, is_raw_hex40, was_stripped, was_lowercased = strip_and_lowercase_commit(
            raw_commit
        )

        if _HEX40_RE.match(cleaned):
            rule = (
                "exact_40hex"
                if (not was_stripped and not was_lowercased)
                else "resolved_via_strip_or_lowercase"
            )
            return NormalizedCommitResult(
                canonical_commit=cleaned,
                project_key=proj_key,
                is_raw_hex40=is_raw_hex40,
                was_stripped=was_stripped,
                was_lowercased=was_lowercased,
                rule=rule,
                is_resolved_sha40=True,
            )

        if _HEX_RE.match(cleaned):
            if len(cleaned) >= _MIN_PREFIX_LEN:
                bucket = self._prefix7_index.get(proj_key, {}).get(
                    cleaned[:_MIN_PREFIX_LEN], set()
                )
                matches = sorted(sha for sha in bucket if sha.startswith(cleaned))
                if len(matches) == 1:
                    return NormalizedCommitResult(
                        canonical_commit=matches[0],
                        project_key=proj_key,
                        is_raw_hex40=is_raw_hex40,
                        was_stripped=was_stripped,
                        was_lowercased=was_lowercased,
                        rule="prefix_matched_abbrev",
                        is_resolved_sha40=True,
                    )
                if len(matches) > 1:
                    return NormalizedCommitResult(
                        canonical_commit=f"abbrev_ambiguous:{proj_key}:{cleaned}",
                        project_key=proj_key,
                        is_raw_hex40=is_raw_hex40,
                        was_stripped=was_stripped,
                        was_lowercased=was_lowercased,
                        rule="unresolved_abbrev_ambiguous",
                        is_resolved_sha40=False,
                    )
                return NormalizedCommitResult(
                    canonical_commit=f"abbrev_unresolved:{proj_key}:{cleaned}",
                    project_key=proj_key,
                    is_raw_hex40=is_raw_hex40,
                    was_stripped=was_stripped,
                    was_lowercased=was_lowercased,
                    rule="unresolved_abbrev_no_match",
                    is_resolved_sha40=False,
                )

            return NormalizedCommitResult(
                canonical_commit=f"short_hex:{proj_key}:{cleaned}",
                project_key=proj_key,
                is_raw_hex40=is_raw_hex40,
                was_stripped=was_stripped,
                was_lowercased=was_lowercased,
                rule="short_lt7_unresolvable",
                is_resolved_sha40=False,
            )

        return NormalizedCommitResult(
            canonical_commit=f"tag:{proj_key}:{cleaned}",
            project_key=proj_key,
            is_raw_hex40=is_raw_hex40,
            was_stripped=was_stripped,
            was_lowercased=was_lowercased,
            rule="tag_style_unresolvable",
            is_resolved_sha40=False,
        )


def new_commit_stats() -> dict[str, Any]:
    """Create a zero-initialized accumulator for per-rule commit normalization counts."""
    return {
        "total_rows": 0,
        "raw_exact_40hex_rows": 0,
        "raw_messy_rows": 0,
        "stripped_fragment_rows": 0,
        "lowercased_rows": 0,
        "rule_counts": {
            "exact_40hex": 0,
            "resolved_via_strip_or_lowercase": 0,
            "prefix_matched_abbrev": 0,
            "unresolved_abbrev_ambiguous": 0,
            "unresolved_abbrev_no_match": 0,
            "short_lt7_unresolvable": 0,
            "tag_style_unresolvable": 0,
        },
        "unique_normalized_commits": set(),
    }


def record_commit_result(stats: dict[str, Any], result: NormalizedCommitResult) -> None:
    """Record one normalized commit decision into stats."""
    stats["total_rows"] += 1
    if result.is_raw_hex40:
        stats["raw_exact_40hex_rows"] += 1
    else:
        stats["raw_messy_rows"] += 1
    if result.was_stripped:
        stats["stripped_fragment_rows"] += 1
    if result.was_lowercased:
        stats["lowercased_rows"] += 1
    stats["rule_counts"][result.rule] += 1
    stats["unique_normalized_commits"].add(result.canonical_commit)


def finalize_commit_stats(stats: dict[str, Any]) -> dict[str, Any]:
    """Convert unique_normalized_commits set into a serialized integer count."""
    total = int(stats["total_rows"])
    raw_ok = int(stats["raw_exact_40hex_rows"])
    return {
        "total_rows": total,
        "raw_exact_40hex_rows": raw_ok,
        "raw_exact_40hex_pct": round((raw_ok / total) * 100.0, 4) if total else 0.0,
        "raw_messy_rows": int(stats["raw_messy_rows"]),
        "stripped_fragment_rows": int(stats["stripped_fragment_rows"]),
        "lowercased_rows": int(stats["lowercased_rows"]),
        "rule_counts": dict(stats["rule_counts"]),
        "unique_normalized_commits": len(stats["unique_normalized_commits"]),
    }

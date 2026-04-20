# ABOUTME: Presidio-based PHI sanitization pipeline for MCP tool responses.
# ABOUTME: Defines Policy dataclass, SanitizationError, and CustomRecognizer with HIPAA defaults.
"""Presidio-based PHI sanitization pipeline for MCP tool responses.

See docs/superpowers/specs/2026-04-19-presidio-sanitization-design.md
for the full design rationale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import re2
import yaml
from cachetools import LRUCache
from presidio_analyzer import (
    AnalysisExplanation,
    AnalyzerEngine,
    EntityRecognizer,
    RecognizerRegistry,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from presidio_anonymizer.operators import Operator, OperatorType

DEFAULT_HIPAA_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "LOCATION",
    "DATE_TIME",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "US_SSN",
    "US_DRIVER_LICENSE",
    "CREDIT_CARD",
    "URL",
    "IP_ADDRESS",
    "MEDICAL_LICENSE",
)

VALID_OPERATORS: frozenset[str] = frozenset({"replace", "redact", "mask", "hash", "year_only"})


class SanitizationError(Exception):
    """Raised on any sanitization failure. Never embeds value text."""


@dataclass(frozen=True)
class CustomRecognizer:
    name: str
    patterns: tuple[tuple[str, float], ...]  # (regex, score) pairs
    context: tuple[str, ...] = ()


@dataclass(frozen=True)
class Policy:
    enabled_entities: tuple[str, ...] = DEFAULT_HIPAA_ENTITIES
    custom_recognizers: tuple[CustomRecognizer, ...] = ()
    operators: dict[str, str] = field(
        default_factory=lambda: {
            entity: "year_only" if entity == "DATE_TIME" else "replace"
            for entity in DEFAULT_HIPAA_ENTITIES
        }
    )
    skip_columns: tuple[str, ...] = ()
    coerce_to_string_columns: tuple[str, ...] = ()
    memoization_maxsize: int = 10000
    model: str = "en_core_web_lg"


_VALID_TOP_LEVEL_KEYS = frozenset({"entities", "operators", "columns", "memoization", "model"})

# Every Presidio built-in entity type we permit in `entities.enabled`.
# Subset chosen by HIPAA relevance; complete list documented in design spec.
_KNOWN_PRESIDIO_ENTITIES = frozenset(DEFAULT_HIPAA_ENTITIES) | frozenset(
    {"NRP", "US_ITIN", "US_PASSPORT", "US_BANK_NUMBER", "IBAN_CODE", "CRYPTO"}
)

_VALID_SPACY_MODELS = frozenset({"en_core_web_sm", "en_core_web_lg"})


def load_policy(path: str | None) -> Policy:
    """Load and validate a policy file. Returns Policy() if path is None."""
    if path is None:
        return Policy()

    if not Path(path).is_file():
        raise SanitizationError(f"policy file not found: {path}")

    try:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    except yaml.YAMLError as e:
        raise SanitizationError(f"policy file is not valid YAML: {e}") from e

    if not isinstance(raw, dict):
        raise SanitizationError("policy file must be a YAML mapping at the top level")

    unknown_keys = set(raw.keys()) - _VALID_TOP_LEVEL_KEYS
    if unknown_keys:
        raise SanitizationError(f"unknown top-level key(s) in policy: {sorted(unknown_keys)}")

    entities_section = raw.get("entities") or {}
    enabled_list = entities_section.get("enabled")
    custom_list = entities_section.get("custom") or []

    # Parse custom recognizers first so we can validate entities.enabled against them
    custom_recognizers: list[CustomRecognizer] = []
    for idx, cust in enumerate(custom_list):
        name = cust.get("name")
        if not name:
            raise SanitizationError(f"entities.custom[{idx}].name is required")
        patterns_raw = cust.get("patterns") or []
        patterns: list[tuple[str, float]] = []
        for p_idx, pat in enumerate(patterns_raw):
            regex = pat.get("regex")
            score = pat.get("score", 0.5)
            if regex is None:
                raise SanitizationError(
                    f"entities.custom[{idx}].patterns[{p_idx}].regex is required"
                )
            try:
                re2.compile(regex)
            except re2.error as e:
                raise SanitizationError(
                    f"entities.custom[{idx}].patterns[{p_idx}].regex does not compile: {e}"
                ) from e
            patterns.append((regex, float(score)))
        context = tuple(cust.get("context") or ())
        custom_recognizers.append(
            CustomRecognizer(name=name, patterns=tuple(patterns), context=context)
        )

    custom_names = {c.name for c in custom_recognizers}

    if enabled_list is None:
        enabled_entities = DEFAULT_HIPAA_ENTITIES
    else:
        for ent in enabled_list:
            if ent not in _KNOWN_PRESIDIO_ENTITIES and ent not in custom_names:
                raise SanitizationError(
                    f"unknown entity in entities.enabled: {ent!r} "
                    f"(not a Presidio built-in and not defined in entities.custom)"
                )
        enabled_entities = tuple(enabled_list)

    operators_section = raw.get("operators") or {}
    # Default operators derived from enabled_entities (year_only for DATE_TIME, replace otherwise)
    operators: dict[str, str] = {
        entity: "year_only" if entity == "DATE_TIME" else "replace" for entity in enabled_entities
    }
    for entity, op_name in operators_section.items():
        if entity not in enabled_entities:
            raise SanitizationError(f"operators.{entity}: operator refers to disabled entity")
        if op_name not in VALID_OPERATORS:
            raise SanitizationError(
                f"operators.{entity}: invalid operator {op_name!r} "
                f"(valid: {sorted(VALID_OPERATORS)})"
            )
        operators[entity] = op_name

    columns_section = raw.get("columns") or {}
    skip = tuple(columns_section.get("skip") or ())
    coerce = tuple(columns_section.get("coerce_to_string") or ())
    for s in skip + coerce:
        if not isinstance(s, str):
            raise SanitizationError(
                "columns.skip and columns.coerce_to_string must be lists of strings"
            )

    memoization_section = raw.get("memoization") or {}
    maxsize = memoization_section.get("maxsize", 10000)
    if not isinstance(maxsize, int) or maxsize <= 0:
        raise SanitizationError("memoization.maxsize must be a positive integer")

    model = raw.get("model", "en_core_web_lg")
    if model not in _VALID_SPACY_MODELS:
        raise SanitizationError(
            f"unsupported spaCy model {model!r} (valid: {sorted(_VALID_SPACY_MODELS)})"
        )

    return Policy(
        enabled_entities=enabled_entities,
        custom_recognizers=tuple(custom_recognizers),
        operators=operators,
        skip_columns=skip,
        coerce_to_string_columns=coerce,
        memoization_maxsize=maxsize,
        model=model,
    )


def sanitize_comment(comment: str | None, pipeline: "SanitizationPipeline | None") -> str | None:
    """Scrub a comment string via the pipeline, or return unchanged if the
    comment is None/empty or the pipeline is not configured. Used by catalog
    tools (list_tables, list_columns) to sanitize DuckDB column/table comments."""
    if comment is None or comment == "" or pipeline is None:
        return comment
    return pipeline.sanitize_value(comment)


def year_only(value: date | datetime) -> date | datetime:
    """Truncate a date/datetime to the start of its year.

    Returns date(y, 1, 1) for date, datetime(y, 1, 1, 0, 0, 0) for datetime
    (preserving tzinfo if present). Raises SanitizationError on any other
    input type; error message references only the input's type, never its value.
    """
    if isinstance(value, datetime):
        return value.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    if isinstance(value, date):
        return date(value.year, 1, 1)
    raise SanitizationError(f"year_only: expected date or datetime, got {type(value).__name__}")


class YearOnlyOperator(Operator):
    """Presidio operator that truncates an ISO date/datetime string to
    year-start. Applied when DATE_TIME entities are detected inside
    VARCHAR values. Falls back to <DATE_TIME> for unparseable inputs."""

    def operate(self, text: str, params: dict[str, Any] | None = None) -> str:
        # Try ISO date first (date-only format: YYYY-MM-DD has no 'T'),
        # then ISO datetime (has time component).
        if "T" not in text and len(text) == 10:
            try:
                d = date.fromisoformat(text)
                return date(d.year, 1, 1).isoformat()
            except ValueError:
                pass
        try:
            dt = datetime.fromisoformat(text)
            return datetime(dt.year, 1, 1, 0, 0, 0).isoformat()
        except ValueError:
            pass
        return "<DATE_TIME>"

    def validate(self, params: dict[str, Any] | None = None) -> None:
        """No-op: operator takes no parameters."""

    def operator_name(self) -> str:
        return "year_only"

    def operator_type(self) -> OperatorType:
        return OperatorType.Anonymize


class Re2PatternRecognizer(EntityRecognizer):
    """Presidio recognizer that evaluates user-supplied regex patterns
    through google-re2 rather than stdlib re, guaranteeing linear-time
    scans and eliminating the ReDoS attack surface from policy files."""

    def __init__(
        self,
        name: str,
        supported_entity: str,
        patterns: list[tuple[str, float]],
        context: list[str] | None = None,
    ):
        super().__init__(
            supported_entities=[supported_entity],
            name=name,
            context=context,
        )
        self._patterns_raw = list(patterns)
        self._compiled = [(re2.compile(p), score) for p, score in patterns]
        self._entity = supported_entity

    def load(self) -> None:
        """No-op: patterns compiled in __init__."""

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: Any = None,
    ) -> list[RecognizerResult]:
        if self._entity not in entities:
            return []
        results: list[RecognizerResult] = []
        for (compiled, score), (pattern_str, _) in zip(self._compiled, self._patterns_raw):
            for m in compiled.finditer(text):
                explanation = AnalysisExplanation(
                    recognizer=self.name,
                    original_score=score,
                    pattern_name=pattern_str,
                    pattern=pattern_str,
                )
                results.append(
                    RecognizerResult(
                        entity_type=self._entity,
                        start=m.start(),
                        end=m.end(),
                        score=score,
                        analysis_explanation=explanation,
                    )
                )
        return results


class BuiltInSSNRecognizer(Re2PatternRecognizer):
    """US SSN recognizer using re2 patterns. Works around the fact that
    presidio-analyzer 2.2.362's UsSsnRecognizer returns zero matches for
    canonical SSN formats (e.g. 123-45-6789) due to upstream invalidation
    behavior. Uses Re2PatternRecognizer for linear-time scanning."""

    _SSN_PATTERNS = [
        # 3-2-4 with dash/space/dot separators.
        (r"\b\d{3}[- .]\d{2}[- .]\d{4}\b", 0.6),
        # Bare 9 digits — weaker; context words boost confidence.
        (r"\b\d{9}\b", 0.3),
    ]

    def __init__(self):
        super().__init__(
            name="BuiltInSSNRecognizer",
            supported_entity="US_SSN",
            patterns=self._SSN_PATTERNS,
            context=["ssn", "social security", "social", "security"],
        )


class SanitizationPipeline:
    """Owns Presidio analyzer, anonymizer, custom operators/recognizers,
    and a per-query memoization cache. Fail-closed on any error."""

    def __init__(self, policy: Policy):
        self.policy = policy

        # Build analyzer with the configured spaCy model
        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": policy.model}],
            }
        )
        registry = RecognizerRegistry()
        registry.load_predefined_recognizers()

        # Replace the broken Presidio US_SSN recognizer with our re2-based
        # one. Presidio 2.2.362's UsSsnRecognizer returns zero matches for
        # canonical SSN formats; our replacement uses deterministic re2
        # patterns.
        registry.remove_recognizer("UsSsnRecognizer")
        registry.add_recognizer(BuiltInSSNRecognizer())

        # Register custom recognizers from the policy
        for cust in policy.custom_recognizers:
            registry.add_recognizer(
                Re2PatternRecognizer(
                    name=cust.name,
                    supported_entity=cust.name,
                    patterns=list(cust.patterns),
                    context=list(cust.context),
                )
            )

        self.analyzer = AnalyzerEngine(
            nlp_engine=provider.create_engine(),
            registry=registry,
        )

        # Register the year_only operator with the anonymizer
        self.anonymizer = AnonymizerEngine()
        self.anonymizer.add_anonymizer(YearOnlyOperator)

    def sanitize_value(self, value: Any) -> Any:
        """Run a single value through analyze + anonymize. Used by catalog
        tools' comment fields.
        Non-strings, None, and empty strings pass through unchanged."""
        if value is None or not isinstance(value, str) or value == "":
            return value

        try:
            results = self.analyzer.analyze(
                text=value,
                entities=list(self.policy.enabled_entities),
                language="en",
            )
            if not results:
                return value
            anonymized = self.anonymizer.anonymize(
                text=value,
                analyzer_results=results,
                operators={
                    entity: OperatorConfig(op_name)
                    for entity, op_name in self.policy.operators.items()
                },
            )
            return anonymized.text
        except SanitizationError:
            raise
        except Exception as e:
            # Fail-closed: do not surface the value in the error
            raise SanitizationError(f"sanitize_value failed: {type(e).__name__}") from e

    _SENTINEL_TEXT = "Jane Doe, DOB 2000-01-01, email jane.doe@example.com, phone (555) 123-4567, SSN 123-45-6789."
    _EXPECTED_SENTINEL_ENTITIES = frozenset(
        {"PERSON", "EMAIL_ADDRESS", "DATE_TIME", "PHONE_NUMBER", "US_SSN"}
    )

    def self_check(self) -> None:
        """Run a known-PHI sentinel scan and raise if expected entities that
        the policy has enabled aren't found. Called once at startup to fail
        fast when Presidio / spaCy are broken."""
        results = self.analyzer.analyze(
            text=self._SENTINEL_TEXT,
            entities=list(self.policy.enabled_entities),
            language="en",
        )
        found = {r.entity_type for r in results}
        # Only verify sentinel entities that the policy has enabled.
        # Entities the user has deliberately disabled are not expected.
        expected = self._EXPECTED_SENTINEL_ENTITIES & set(self.policy.enabled_entities)
        missing = expected - found
        if missing:
            raise SanitizationError(
                f"self_check failed: expected sentinel entities not detected: "
                f"{sorted(missing)}. Presidio or spaCy may be broken."
            )

    def _scan_string(self, value: str, cache: LRUCache) -> str:
        """Memoized analyze+anonymize for a single string value."""
        if value in cache:
            return cache[value]
        try:
            results = self.analyzer.analyze(
                text=value,
                entities=list(self.policy.enabled_entities),
                language="en",
            )
            if not results:
                out = value
            else:
                anonymized = self.anonymizer.anonymize(
                    text=value,
                    analyzer_results=results,
                    operators={
                        entity: OperatorConfig(op_name)
                        for entity, op_name in self.policy.operators.items()
                    },
                )
                out = anonymized.text
        except SanitizationError:
            raise
        except Exception as e:
            raise SanitizationError(f"scan failed: {type(e).__name__}") from e
        cache[value] = out
        return out

    _MAX_TRAVERSAL_DEPTH = 100

    def sanitize_query_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Sanitize an execute_query result dict. Type-aware: strings through
        Presidio, dates via year_only, numerics pass through (unless coerced),
        complex types traversed iteratively with fail-closed depth sentinel."""
        cache: LRUCache = LRUCache(maxsize=self.policy.memoization_maxsize)
        columns = result.get("columns", [])
        column_types = result.get("columnTypes", [])
        rows = result.get("rows", [])

        new_rows: list[list[Any]] = []
        sanitized_cols: set[str] = set()

        for row_idx, row in enumerate(rows):
            new_row: list[Any] = []
            for col_idx, value in enumerate(row):
                col_name = columns[col_idx] if col_idx < len(columns) else ""
                col_type = (column_types[col_idx] if col_idx < len(column_types) else "").upper()

                if col_name in self.policy.skip_columns:
                    new_row.append(value)
                    continue

                try:
                    if col_name in self.policy.coerce_to_string_columns and value is not None:
                        scrubbed_str = self._scan_string(str(value), cache)
                        new_value = scrubbed_str
                        changed = scrubbed_str != str(value)
                    else:
                        new_value, changed = self._sanitize_cell(value, col_type, cache)
                except SanitizationError as e:
                    raise SanitizationError(
                        f"sanitize_query_result failed at column {col_idx} ({col_name!r}): {e}"
                    ) from e
                except Exception as e:
                    raise SanitizationError(
                        f"sanitize_query_result failed at column {col_idx} "
                        f"({col_name!r}): {type(e).__name__}"
                    ) from e

                if changed:
                    sanitized_cols.add(col_name)
                new_row.append(new_value)
            new_rows.append(new_row)

        out = dict(result)
        out["rows"] = new_rows
        out["sanitizationApplied"] = True
        out["sanitizedColumns"] = sorted(sanitized_cols)
        return out

    def _sanitize_cell(self, value: Any, col_type: str, cache: LRUCache) -> tuple[Any, bool]:
        """Sanitize a single cell value according to its declared type.
        Returns (new_value, changed). Uses iterative traversal for complex types."""
        if value is None:
            return value, False
        if isinstance(value, str):
            if value == "":
                return value, False
            scrubbed = self._scan_string(value, cache)
            return scrubbed, scrubbed != value
        if isinstance(value, datetime):
            new = year_only(value)
            return new, new != value
        if isinstance(value, date):
            new = year_only(value)
            return new, new != value
        if isinstance(value, (list, tuple, dict)):
            return self._sanitize_complex(value, cache)
        # Numeric, boolean, blob, bit, interval, uuid, etc. — pass through.
        return value, False

    def _sanitize_complex(self, value: Any, cache: LRUCache) -> tuple[Any, bool]:
        """Iteratively traverse a list/tuple/dict value, sanitizing string
        leaves. Raises SanitizationError at depth > 100 (fail-closed)."""

        def _process(node: Any, depth: int) -> tuple[Any, bool]:
            if depth > self._MAX_TRAVERSAL_DEPTH:
                raise SanitizationError(
                    f"max traversal depth ({self._MAX_TRAVERSAL_DEPTH}) exceeded"
                )
            if isinstance(node, dict):
                changed_any = False
                new_d: dict[Any, Any] = {}
                for k, v in node.items():
                    nv, changed = _process(v, depth + 1)
                    if changed:
                        changed_any = True
                    new_d[k] = nv
                return new_d, changed_any
            if isinstance(node, list):
                changed_any = False
                new_l: list[Any] = []
                for v in node:
                    nv, changed = _process(v, depth + 1)
                    if changed:
                        changed_any = True
                    new_l.append(nv)
                return new_l, changed_any
            if isinstance(node, tuple):
                changed_any = False
                new_t: list[Any] = []
                for v in node:
                    nv, changed = _process(v, depth + 1)
                    if changed:
                        changed_any = True
                    new_t.append(nv)
                return tuple(new_t), changed_any
            if isinstance(node, str):
                if node == "":
                    return node, False
                scrubbed = self._scan_string(node, cache)
                return scrubbed, scrubbed != node
            if isinstance(node, datetime):
                new = year_only(node)
                return new, new != node
            if isinstance(node, date):
                new = year_only(node)
                return new, new != node
            return node, False

        return _process(value, depth=0)

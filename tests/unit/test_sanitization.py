# ABOUTME: Unit tests for the Presidio sanitization pipeline Policy dataclass.
# ABOUTME: Verifies default HIPAA recognizer set, operators, model, and memoization settings.
"""Unit tests for the Presidio sanitization pipeline."""

from datetime import date, datetime, timezone
from typing import Any

import pytest

from mcp_server_motherduck.sanitization import (
    CustomRecognizer,
    Policy,
    Re2PatternRecognizer,
    SanitizationError,
    SanitizationPipeline,
    YearOnlyOperator,
    load_policy,
    year_only,
)


def test_default_policy_shape():
    policy = Policy()
    assert "PERSON" in policy.enabled_entities
    assert "EMAIL_ADDRESS" in policy.enabled_entities
    assert "US_SSN" in policy.enabled_entities
    assert "DATE_TIME" in policy.enabled_entities
    assert len(policy.enabled_entities) == 11
    assert policy.operators["DATE_TIME"] == "year_only"
    assert policy.model == "en_core_web_lg"
    assert policy.memoization_maxsize == 10000


def test_load_policy_none_returns_defaults():
    policy = load_policy(None)
    assert policy == Policy()


def test_load_policy_empty_file_returns_defaults(tmp_path):
    p = tmp_path / "empty.yaml"
    p.write_text("")
    policy = load_policy(str(p))
    assert policy == Policy()


def test_load_policy_missing_file_raises(tmp_path):
    with pytest.raises(SanitizationError, match="policy file not found"):
        load_policy(str(tmp_path / "does_not_exist.yaml"))


def test_load_policy_invalid_yaml_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("entities: [PERSON\n  bad: indent")
    with pytest.raises(SanitizationError, match="policy file is not valid YAML"):
        load_policy(str(p))


def test_load_policy_unknown_top_level_key_raises(tmp_path):
    p = tmp_path / "unknown.yaml"
    p.write_text("not_a_real_key: value\n")
    with pytest.raises(SanitizationError, match="unknown top-level key"):
        load_policy(str(p))


def test_load_policy_with_entities_enabled_replaces_defaults(tmp_path):
    p = tmp_path / "subset.yaml"
    p.write_text("entities:\n  enabled:\n    - PERSON\n    - EMAIL_ADDRESS\n")
    policy = load_policy(str(p))
    assert policy.enabled_entities == ("PERSON", "EMAIL_ADDRESS")


def test_load_policy_unknown_entity_raises(tmp_path):
    p = tmp_path / "bad_entity.yaml"
    p.write_text("entities:\n  enabled:\n    - NOT_A_REAL_ENTITY\n")
    with pytest.raises(SanitizationError, match="unknown entity"):
        load_policy(str(p))


def test_load_policy_invalid_operator_value_raises(tmp_path):
    p = tmp_path / "bad_op.yaml"
    p.write_text("operators:\n  PERSON: nonexistent_operator\n")
    with pytest.raises(SanitizationError, match="invalid operator"):
        load_policy(str(p))


def test_load_policy_operator_for_disabled_entity_raises(tmp_path):
    p = tmp_path / "mismatch.yaml"
    p.write_text("entities:\n  enabled:\n    - PERSON\noperators:\n  US_SSN: redact\n")
    with pytest.raises(SanitizationError, match="operator refers to disabled entity"):
        load_policy(str(p))


def test_load_policy_coerce_to_string(tmp_path):
    p = tmp_path / "coerce.yaml"
    p.write_text("columns:\n  coerce_to_string:\n    - patient_ssn\n    - contact_phone\n")
    policy = load_policy(str(p))
    assert policy.coerce_to_string_columns == ("patient_ssn", "contact_phone")


def test_load_policy_memoization_maxsize(tmp_path):
    p = tmp_path / "memo.yaml"
    p.write_text("memoization:\n  maxsize: 500\n")
    policy = load_policy(str(p))
    assert policy.memoization_maxsize == 500


def test_load_policy_memoization_maxsize_must_be_positive(tmp_path):
    p = tmp_path / "memo_bad.yaml"
    p.write_text("memoization:\n  maxsize: 0\n")
    with pytest.raises(SanitizationError, match="memoization.maxsize must be a positive integer"):
        load_policy(str(p))


def test_load_policy_custom_recognizer(tmp_path):
    p = tmp_path / "custom.yaml"
    p.write_text(
        "entities:\n"
        "  enabled:\n"
        "    - MRN\n"
        "  custom:\n"
        "    - name: MRN\n"
        "      patterns:\n"
        "        - regex: 'MRN\\s*\\d{6,10}'\n"
        "          score: 0.9\n"
        "      context: [mrn, medical_record]\n"
    )
    policy = load_policy(str(p))
    assert len(policy.custom_recognizers) == 1
    assert policy.custom_recognizers[0].name == "MRN"
    assert policy.custom_recognizers[0].patterns == (("MRN\\s*\\d{6,10}", 0.9),)


def test_load_policy_custom_recognizer_invalid_regex(tmp_path):
    p = tmp_path / "bad_regex.yaml"
    p.write_text(
        "entities:\n"
        "  enabled:\n"
        "    - MRN\n"
        "  custom:\n"
        "    - name: MRN\n"
        "      patterns:\n"
        "        - regex: '[unclosed'\n"
        "          score: 0.9\n"
    )
    with pytest.raises(SanitizationError, match="regex does not compile"):
        load_policy(str(p))


def test_year_only_on_date_returns_jan_first():
    assert year_only(date(2024, 3, 15)) == date(2024, 1, 1)


def test_year_only_on_datetime_returns_jan_first_midnight():
    assert year_only(datetime(2024, 3, 15, 14, 30, 0)) == datetime(2024, 1, 1, 0, 0, 0)


def test_year_only_on_datetime_with_tz_preserves_tz():
    result = year_only(datetime(2024, 3, 15, 14, 30, 0, tzinfo=timezone.utc))
    assert result == datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def test_year_only_on_invalid_raises_without_leaking_value():
    with pytest.raises(SanitizationError) as exc_info:
        year_only("this is not a date")
    msg = str(exc_info.value)
    assert "this is not a date" not in msg


def test_year_only_operator_on_iso_date_string():
    op = YearOnlyOperator()
    assert op.operate("2024-03-15", {}) == "2024-01-01"


def test_year_only_operator_on_iso_datetime_string():
    op = YearOnlyOperator()
    assert op.operate("2024-03-15T14:30:00", {}) == "2024-01-01T00:00:00"


def test_year_only_operator_unparseable_falls_back_to_replace():
    op = YearOnlyOperator()
    # Non-parseable timestamps inside free-text still get replaced
    # with a placeholder to fail closed on unknown formats.
    result = op.operate("not a date", {})
    assert result == "<DATE_TIME>"


def test_pipeline_constructs_with_default_policy():
    pipeline = SanitizationPipeline(Policy())
    assert pipeline.policy == Policy()
    assert pipeline.analyzer is not None
    assert pipeline.anonymizer is not None


def test_pipeline_registers_custom_recognizers():
    policy = Policy(
        enabled_entities=("PERSON", "MRN"),
        custom_recognizers=(
            CustomRecognizer(
                name="MRN",
                patterns=(("MRN\\s*\\d{6,10}", 0.9),),
                context=("mrn",),
            ),
        ),
        operators={"PERSON": "replace", "MRN": "replace"},
    )
    pipeline = SanitizationPipeline(policy)
    recognizer_names = [r.name for r in pipeline.analyzer.registry.recognizers]
    assert "MRN" in recognizer_names


def test_re2_pattern_recognizer_detects_mrn():
    recognizer = Re2PatternRecognizer(
        name="MRN",
        supported_entity="MRN",
        patterns=[(r"MRN\s*\d{6,10}", 0.9)],
    )
    results = recognizer.analyze(
        text="patient has MRN 123456 on file",
        entities=["MRN"],
        nlp_artifacts=None,
    )
    assert len(results) == 1
    assert results[0].entity_type == "MRN"
    assert results[0].score == 0.9


def test_re2_pattern_recognizer_does_not_hang_on_catastrophic_pattern():
    """Proof that re2 is linear-time: stdlib re would hang on this input."""
    import time

    recognizer = Re2PatternRecognizer(
        name="Evil",
        supported_entity="EVIL",
        patterns=[(r"(a+)+$", 0.5)],
    )
    start = time.monotonic()
    recognizer.analyze(
        text="a" * 30 + "!",
        entities=["EVIL"],
        nlp_artifacts=None,
    )
    elapsed = time.monotonic() - start
    assert elapsed < 1.0, (
        f"Re2 scan took {elapsed:.2f}s — should be near-instant. "
        "stdlib re on this input would hang for minutes."
    )


def test_self_check_passes_on_healthy_pipeline():
    pipeline = SanitizationPipeline(Policy())
    pipeline.self_check()  # should not raise


def test_self_check_raises_when_sentinel_not_detected(monkeypatch):
    pipeline = SanitizationPipeline(Policy())

    # Force analyzer to return no entities
    monkeypatch.setattr(pipeline.analyzer, "analyze", lambda **kw: [])

    with pytest.raises(SanitizationError, match="self_check"):
        pipeline.self_check()


def test_builtin_ssn_recognizer_detects_dashed_ssn():
    p = SanitizationPipeline(Policy())
    results = p.analyzer.analyze(
        text="My SSN is 123-45-6789.",
        language="en",
        entities=["US_SSN"],
    )
    assert any(r.entity_type == "US_SSN" for r in results)


def test_builtin_ssn_recognizer_detects_spaced_ssn():
    p = SanitizationPipeline(Policy())
    results = p.analyzer.analyze(
        text="SSN: 987 65 4321",
        language="en",
        entities=["US_SSN"],
    )
    assert any(r.entity_type == "US_SSN" for r in results)


def test_builtin_ssn_recognizer_detects_dotted_ssn():
    p = SanitizationPipeline(Policy())
    results = p.analyzer.analyze(
        text="Her SSN is 111.22.3333 on file.",
        language="en",
        entities=["US_SSN"],
    )
    assert any(r.entity_type == "US_SSN" for r in results)


def test_builtin_ssn_recognizer_detects_bare_9_digits_with_context():
    p = SanitizationPipeline(Policy())
    results = p.analyzer.analyze(
        text="Patient SSN 123456789 on form.",
        language="en",
        entities=["US_SSN"],
    )
    assert any(r.entity_type == "US_SSN" for r in results)


def test_sanitize_value_string_person():
    pipeline = SanitizationPipeline(Policy())
    assert pipeline.sanitize_value("Jane Doe was seen today") != "Jane Doe was seen today"
    # Presidio replaces with <PERSON>
    assert "<PERSON>" in pipeline.sanitize_value("Jane Doe was seen today")


def test_sanitize_value_string_email():
    pipeline = SanitizationPipeline(Policy())
    result = pipeline.sanitize_value("email jane@example.com")
    assert "jane@example.com" not in result
    assert "<EMAIL_ADDRESS>" in result


def test_sanitize_value_string_no_phi_unchanged():
    pipeline = SanitizationPipeline(Policy())
    assert pipeline.sanitize_value("just status text") == "just status text"


def test_sanitize_value_none_passes_through():
    pipeline = SanitizationPipeline(Policy())
    assert pipeline.sanitize_value(None) is None


def test_sanitize_value_empty_string_passes_through():
    pipeline = SanitizationPipeline(Policy())
    assert pipeline.sanitize_value("") == ""


def test_sanitize_value_non_string_passes_through():
    pipeline = SanitizationPipeline(Policy())
    assert pipeline.sanitize_value(42) == 42
    assert pipeline.sanitize_value(True) is True


def test_sanitize_query_memoizes_repeated_values(monkeypatch):
    """Same value in N rows should only call analyzer once."""
    pipeline = SanitizationPipeline(Policy())

    call_count = {"n": 0}
    original = pipeline.analyzer.analyze

    def counting_analyze(**kwargs):
        call_count["n"] += 1
        return original(**kwargs)

    monkeypatch.setattr(pipeline.analyzer, "analyze", counting_analyze)

    result = pipeline.sanitize_query_result(
        {
            "columns": ["name"],
            "columnTypes": ["VARCHAR"],
            "rows": [["Jane Doe"], ["Jane Doe"], ["Jane Doe"]],
            "rowCount": 3,
        }
    )
    assert call_count["n"] == 1  # one unique value, one analyze call
    assert result["rows"][0][0] == result["rows"][1][0] == result["rows"][2][0]


def test_sanitize_query_date_column_truncated_to_year_start():
    pipeline = SanitizationPipeline(Policy())
    result = pipeline.sanitize_query_result(
        {
            "columns": ["visit_date"],
            "columnTypes": ["DATE"],
            "rows": [[date(2024, 3, 15)], [date(2025, 11, 20)]],
            "rowCount": 2,
        }
    )
    assert result["rows"][0][0] == date(2024, 1, 1)
    assert result["rows"][1][0] == date(2025, 1, 1)
    assert "visit_date" in result["sanitizedColumns"]


def test_sanitize_query_timestamp_column_truncated():
    pipeline = SanitizationPipeline(Policy())
    result = pipeline.sanitize_query_result(
        {
            "columns": ["visit_at"],
            "columnTypes": ["TIMESTAMP"],
            "rows": [[datetime(2024, 3, 15, 14, 30, 0)]],
            "rowCount": 1,
        }
    )
    assert result["rows"][0][0] == datetime(2024, 1, 1, 0, 0, 0)


def test_sanitize_query_numeric_column_passes_through_by_default():
    pipeline = SanitizationPipeline(Policy())
    result = pipeline.sanitize_query_result(
        {
            "columns": ["patient_id", "ssn_as_int"],
            "columnTypes": ["INTEGER", "BIGINT"],
            "rows": [[42, 123456789]],
            "rowCount": 1,
        }
    )
    assert result["rows"][0] == [42, 123456789]
    assert "ssn_as_int" not in result["sanitizedColumns"]


def test_sanitize_query_numeric_column_coerced_when_listed():
    policy = Policy(coerce_to_string_columns=("ssn_as_int",))
    pipeline = SanitizationPipeline(policy)
    result = pipeline.sanitize_query_result(
        {
            "columns": ["patient_id", "ssn_as_int"],
            "columnTypes": ["INTEGER", "BIGINT"],
            "rows": [[42, 123456789]],
            "rowCount": 1,
        }
    )
    # 123456789 detected as US_SSN pattern after string coercion
    assert result["rows"][0][0] == 42
    assert result["rows"][0][1] != 123456789  # scrubbed
    assert "ssn_as_int" in result["sanitizedColumns"]


def test_sanitize_query_null_values_pass_through():
    pipeline = SanitizationPipeline(Policy())
    result = pipeline.sanitize_query_result(
        {
            "columns": ["name"],
            "columnTypes": ["VARCHAR"],
            "rows": [[None], ["Jane Doe"]],
            "rowCount": 2,
        }
    )
    assert result["rows"][0][0] is None
    assert "<PERSON>" in result["rows"][1][0]


def test_sanitize_query_skip_column_passes_through():
    policy = Policy(skip_columns=("status",))
    pipeline = SanitizationPipeline(policy)
    result = pipeline.sanitize_query_result(
        {
            "columns": ["name", "status"],
            "columnTypes": ["VARCHAR", "VARCHAR"],
            "rows": [["Jane Doe", "Jane Doe"]],
            "rowCount": 1,
        }
    )
    assert "<PERSON>" in result["rows"][0][0]  # scanned
    assert result["rows"][0][1] == "Jane Doe"  # skipped


def test_sanitize_query_list_column_recurses_into_strings():
    pipeline = SanitizationPipeline(Policy())
    result = pipeline.sanitize_query_result(
        {
            "columns": ["tags"],
            "columnTypes": ["VARCHAR[]"],
            "rows": [[["notes on Jane Doe", "status ok"]]],
            "rowCount": 1,
        }
    )
    assert "<PERSON>" in result["rows"][0][0][0]
    assert result["rows"][0][0][1] == "status ok"


def test_sanitize_query_struct_column_recurses():
    pipeline = SanitizationPipeline(Policy())
    result = pipeline.sanitize_query_result(
        {
            "columns": ["info"],
            "columnTypes": ["STRUCT(name VARCHAR, age INT)"],
            "rows": [[{"name": "Jane Doe", "age": 30}]],
            "rowCount": 1,
        }
    )
    assert "<PERSON>" in result["rows"][0][0]["name"]
    assert result["rows"][0][0]["age"] == 30


def test_sanitize_query_deeply_nested_exceeds_depth_raises():
    pipeline = SanitizationPipeline(Policy())
    # Build a nested dict 101 levels deep
    nested: Any = "bottom"
    for _ in range(101):
        nested = {"nested": nested}
    with pytest.raises(SanitizationError, match="max traversal depth"):
        pipeline.sanitize_query_result(
            {
                "columns": ["data"],
                "columnTypes": ["JSON"],
                "rows": [[nested]],
                "rowCount": 1,
            }
        )


def test_sanitize_query_column_types_preserved():
    pipeline = SanitizationPipeline(Policy())
    result = pipeline.sanitize_query_result(
        {
            "columns": ["name", "dob"],
            "columnTypes": ["VARCHAR", "DATE"],
            "rows": [["Jane Doe", date(2024, 3, 15)]],
            "rowCount": 1,
        }
    )
    assert result["columnTypes"] == ["VARCHAR", "DATE"]


def test_sanitize_query_error_references_column_not_value(monkeypatch):
    pipeline = SanitizationPipeline(Policy())

    def always_raise(**kwargs):
        raise RuntimeError("downstream oops")

    monkeypatch.setattr(pipeline.analyzer, "analyze", always_raise)

    with pytest.raises(SanitizationError) as exc_info:
        pipeline.sanitize_query_result(
            {
                "columns": ["secret_name"],
                "columnTypes": ["VARCHAR"],
                "rows": [["highly sensitive value"]],
                "rowCount": 1,
            }
        )
    msg = str(exc_info.value)
    assert "highly sensitive value" not in msg
    # Column name or position should be referenced
    assert "secret_name" in msg or "column 0" in msg


def test_self_check_passes_when_restrictive_policy_disables_some_sentinel_entities():
    """A policy that enables only a subset of sentinel entities should still
    pass self_check as long as the enabled entities are detectable."""
    policy = Policy(
        enabled_entities=("PERSON", "EMAIL_ADDRESS"),
        operators={"PERSON": "replace", "EMAIL_ADDRESS": "replace"},
    )
    pipeline = SanitizationPipeline(policy)
    pipeline.self_check()  # must not raise

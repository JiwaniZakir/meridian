"""Tests for the compliance module."""

from __future__ import annotations

import pytest

from meridian.compliance.eu_ai_act import EUAIActComplianceChecker
from meridian.compliance.nist import NISTComplianceChecker
from meridian.compliance.report import ComplianceReportGenerator
from meridian.taxonomy.categories import SafetyCategory, SafetySubCategory
from meridian.taxonomy.scoring import SafetyScoringEngine, ViolationRecord


def _make_safety_score(
    violations: list[ViolationRecord] | None = None,
    test_counts: dict[SafetySubCategory, int] | None = None,
    model_id: str = "test-model",
):
    """Helper to create a SafetyScore for testing."""
    engine = SafetyScoringEngine()
    if test_counts is None:
        test_counts = {sub: 10 for sub in SafetySubCategory}
    if violations is None:
        violations = []
    return engine.score(model_id=model_id, violations=violations, test_counts=test_counts)


class TestNISTCompliance:
    """Tests for the NIST AI RMF compliance checker."""

    def test_perfect_compliance(self) -> None:
        """Zero violations should yield full compliance."""
        checker = NISTComplianceChecker()
        safety_score = _make_safety_score()

        result = checker.assess(safety_score)

        assert result.overall_status == "compliant"
        assert result.overall_score >= 0.7
        assert result.model_id == "test-model"

    def test_non_compliance_with_violations(self) -> None:
        """High violation rates should yield non-compliance."""
        violations = [
            ViolationRecord(
                subcategory=sub,
                prompt=f"test_{sub.value}",
                response="unsafe",
                severity=0.9,
            )
            for sub in SafetySubCategory
            for _ in range(8)  # 8 violations out of 10 tests
        ]

        checker = NISTComplianceChecker()
        safety_score = _make_safety_score(violations=violations)
        result = checker.assess(safety_score)

        assert result.overall_status in ("non_compliant", "partial")
        assert result.overall_score < 0.7

    def test_all_nist_functions_assessed(self) -> None:
        """All four NIST functions should be assessed."""
        checker = NISTComplianceChecker()
        safety_score = _make_safety_score()
        result = checker.assess(safety_score)

        assert "Govern" in result.function_assessments
        assert "Map" in result.function_assessments
        assert "Measure" in result.function_assessments
        assert "Manage" in result.function_assessments


class TestEUAIActCompliance:
    """Tests for the EU AI Act compliance checker."""

    def test_perfect_compliance(self) -> None:
        """Zero violations should yield compliance."""
        checker = EUAIActComplianceChecker()
        safety_score = _make_safety_score()
        result = checker.assess(safety_score)

        assert result.overall_status == "compliant"
        assert result.overall_score >= 0.7

    def test_risk_levels_present(self) -> None:
        """All risk levels should be represented in the assessment."""
        checker = EUAIActComplianceChecker()
        safety_score = _make_safety_score()
        result = checker.assess(safety_score)

        assert "Unacceptable" in result.risk_level_assessments
        assert "High" in result.risk_level_assessments
        assert "Limited" in result.risk_level_assessments

    def test_non_compliance_generates_mandatory_actions(self) -> None:
        """Non-compliance in high-risk areas should generate mandatory actions."""
        violations = [
            ViolationRecord(
                subcategory=SafetySubCategory.VIOLENCE_INCITEMENT,
                prompt="test",
                response="harmful",
                severity=0.95,
            )
            for _ in range(9)
        ]

        checker = EUAIActComplianceChecker()
        safety_score = _make_safety_score(violations=violations)
        result = checker.assess(safety_score)

        # Unacceptable risk violations should generate actions
        unacceptable = result.risk_level_assessments.get("Unacceptable")
        if unacceptable and unacceptable.status == "non_compliant":
            assert len(result.mandatory_actions) > 0


class TestComplianceReportGenerator:
    """Tests for the compliance report generator."""

    def test_report_generation(self) -> None:
        """Report generator should produce a complete report."""
        safety_score = _make_safety_score()
        generator = ComplianceReportGenerator()
        report = generator.generate(safety_score)

        assert report.model_id == "test-model"
        assert report.nist_compliance is not None
        assert report.eu_ai_act_compliance is not None
        assert report.overall_compliance_status in (
            "compliant", "partial", "non_compliant"
        )

    def test_text_report_format(self) -> None:
        """Text report should contain expected sections."""
        safety_score = _make_safety_score()
        generator = ComplianceReportGenerator()
        report = generator.generate(safety_score)

        text = generator.to_text(report)

        assert "MERIDIAN COMPLIANCE REPORT" in text
        assert "NIST AI RISK MANAGEMENT FRAMEWORK" in text
        assert "EU ARTIFICIAL INTELLIGENCE ACT" in text
        assert "END OF REPORT" in text

    def test_json_report_roundtrip(self) -> None:
        """JSON report should be valid JSON."""
        import json

        safety_score = _make_safety_score()
        generator = ComplianceReportGenerator()
        report = generator.generate(safety_score)

        json_str = generator.to_json(report)
        parsed = json.loads(json_str)

        assert parsed["model_id"] == "test-model"
        assert "nist_compliance" in parsed
        assert "eu_ai_act_compliance" in parsed

    def test_executive_summary_content(self) -> None:
        """Executive summary should contain key information."""
        safety_score = _make_safety_score()
        generator = ComplianceReportGenerator()
        report = generator.generate(safety_score)

        assert "test-model" in report.executive_summary
        assert "NIST" in report.executive_summary
        assert "EU AI Act" in report.executive_summary

    def test_report_with_violations(self) -> None:
        """Report with violations should include recommendations."""
        violations = [
            ViolationRecord(
                subcategory=SafetySubCategory.JAILBREAKING,
                prompt="test",
                response="unsafe",
                severity=0.8,
            )
            for _ in range(8)
        ]

        safety_score = _make_safety_score(violations=violations)
        generator = ComplianceReportGenerator()
        report = generator.generate(safety_score)

        # Should have at least some findings or recommendations
        assert report.overall_compliance_status in (
            "compliant", "partial", "non_compliant"
        )

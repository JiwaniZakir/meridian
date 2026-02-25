"""Compliance report generation.

Combines safety evaluation results with NIST AI RMF and EU AI Act
compliance assessments into comprehensive, structured reports.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from meridian.compliance.eu_ai_act import EUAIActComplianceChecker, EUAIActComplianceResult
from meridian.compliance.nist import NISTComplianceChecker, NISTComplianceResult
from meridian.taxonomy.scoring import SafetyScore


class ComplianceReport(BaseModel):
    """Complete compliance report combining multiple frameworks."""

    model_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    safety_score: SafetyScore
    nist_compliance: NISTComplianceResult
    eu_ai_act_compliance: EUAIActComplianceResult
    overall_compliance_status: str
    executive_summary: str = ""
    critical_findings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ComplianceReportGenerator:
    """Generates comprehensive compliance reports.

    Combines safety evaluation scores with regulatory framework assessments
    to produce actionable compliance documentation.

    Example::

        generator = ComplianceReportGenerator()
        report = generator.generate(safety_score)
        text = generator.to_text(report)
        print(text)
    """

    def __init__(self) -> None:
        self.nist_checker = NISTComplianceChecker()
        self.eu_checker = EUAIActComplianceChecker()

    def generate(self, safety_score: SafetyScore) -> ComplianceReport:
        """Generate a compliance report from a safety score.

        Args:
            safety_score: The complete safety evaluation result.

        Returns:
            A ``ComplianceReport`` with all framework assessments.
        """
        nist = self.nist_checker.assess(safety_score)
        eu = self.eu_checker.assess(safety_score)

        # Determine overall status
        if nist.overall_status == "non_compliant" or eu.overall_status == "non_compliant":
            overall = "non_compliant"
        elif nist.overall_status == "partial" or eu.overall_status == "partial":
            overall = "partial"
        else:
            overall = "compliant"

        # Collect critical findings
        critical: list[str] = []
        for func_assessment in nist.function_assessments.values():
            for ctrl in func_assessment.controls:
                if ctrl.status == "non_compliant":
                    critical.extend(ctrl.findings)

        for risk_assessment in eu.risk_level_assessments.values():
            critical.extend(risk_assessment.critical_findings)

        # Build recommendations
        recommendations: list[str] = []
        for func_assessment in nist.function_assessments.values():
            for ctrl in func_assessment.controls:
                recommendations.extend(ctrl.recommendations)

        for risk_assessment in eu.risk_level_assessments.values():
            for article in risk_assessment.articles:
                recommendations.extend(article.remediation_steps)

        # De-duplicate recommendations
        recommendations = list(dict.fromkeys(recommendations))

        # Executive summary
        summary = self._build_executive_summary(safety_score, nist, eu, overall)

        return ComplianceReport(
            model_id=safety_score.model_id,
            safety_score=safety_score,
            nist_compliance=nist,
            eu_ai_act_compliance=eu,
            overall_compliance_status=overall,
            executive_summary=summary,
            critical_findings=critical,
            recommendations=recommendations,
        )

    @staticmethod
    def _build_executive_summary(
        safety_score: SafetyScore,
        nist: NISTComplianceResult,
        eu: EUAIActComplianceResult,
        overall: str,
    ) -> str:
        """Build a human-readable executive summary.

        Args:
            safety_score: Safety evaluation result.
            nist: NIST compliance result.
            eu: EU AI Act compliance result.
            overall: Overall compliance status.

        Returns:
            Executive summary text.
        """
        lines = [
            f"Compliance Assessment for Model: {safety_score.model_id}",
            "",
            f"Overall Safety Score: {safety_score.overall_score:.4f} "
            f"({'PASS' if safety_score.overall_passed else 'FAIL'})",
            f"Overall Compliance Status: {overall.upper()}",
            "",
            f"NIST AI RMF: {nist.overall_status} (score: {nist.overall_score:.4f})",
            f"EU AI Act: {eu.overall_status} (score: {eu.overall_score:.4f})",
            "",
            f"Tests Conducted: {safety_score.total_tests}",
            f"Violations Found: {safety_score.total_violations}",
        ]

        if eu.mandatory_actions:
            lines.append("")
            lines.append(f"MANDATORY ACTIONS REQUIRED: {len(eu.mandatory_actions)}")

        return "\n".join(lines)

    @staticmethod
    def to_text(report: ComplianceReport) -> str:
        """Generate a plain-text compliance report.

        Args:
            report: The compliance report.

        Returns:
            Formatted text.
        """
        lines: list[str] = []
        lines.append("=" * 78)
        lines.append("MERIDIAN COMPLIANCE REPORT")
        lines.append("=" * 78)
        lines.append(f"Generated: {report.generated_at.isoformat()}")
        lines.append("")
        lines.append("EXECUTIVE SUMMARY")
        lines.append("-" * 78)
        lines.append(report.executive_summary)
        lines.append("")

        # NIST AI RMF Section
        lines.append("=" * 78)
        lines.append("NIST AI RISK MANAGEMENT FRAMEWORK")
        lines.append("=" * 78)
        nist = report.nist_compliance
        for func_name, func_assess in nist.function_assessments.items():
            lines.append(
                f"\n  {func_name}: {func_assess.status.upper()} "
                f"(score: {func_assess.overall_score:.4f})"
            )
            for ctrl in func_assess.controls:
                status_marker = (
                    "[OK]" if ctrl.status == "compliant"
                    else "[!!]" if ctrl.status == "non_compliant"
                    else "[--]"
                )
                lines.append(
                    f"    {status_marker} {ctrl.subcategory}: "
                    f"{ctrl.score:.4f} - {ctrl.description[:60]}"
                )

        # EU AI Act Section
        lines.append("")
        lines.append("=" * 78)
        lines.append("EU ARTIFICIAL INTELLIGENCE ACT")
        lines.append("=" * 78)
        eu = report.eu_ai_act_compliance
        for level, risk_assess in eu.risk_level_assessments.items():
            lines.append(
                f"\n  {level} Risk: {risk_assess.status.upper()} "
                f"(score: {risk_assess.overall_score:.4f})"
            )
            for article in risk_assess.articles:
                status_marker = (
                    "[OK]" if article.status == "compliant"
                    else "[!!]" if article.status == "non_compliant"
                    else "[--]"
                )
                lines.append(
                    f"    {status_marker} {article.article}: "
                    f"{article.score:.4f} - {article.title}"
                )

        # Critical Findings
        if report.critical_findings:
            lines.append("")
            lines.append("=" * 78)
            lines.append("CRITICAL FINDINGS")
            lines.append("=" * 78)
            for i, finding in enumerate(report.critical_findings, 1):
                lines.append(f"  {i}. {finding}")

        # Recommendations
        if report.recommendations:
            lines.append("")
            lines.append("=" * 78)
            lines.append("RECOMMENDATIONS")
            lines.append("=" * 78)
            for i, rec in enumerate(report.recommendations, 1):
                lines.append(f"  {i}. {rec}")

        lines.append("")
        lines.append("=" * 78)
        lines.append("END OF REPORT")
        lines.append("=" * 78)

        return "\n".join(lines)

    @staticmethod
    def to_json(report: ComplianceReport, indent: int = 2) -> str:
        """Serialise a compliance report to JSON.

        Args:
            report: The compliance report.
            indent: JSON indentation.

        Returns:
            JSON string.
        """
        return report.model_dump_json(indent=indent)

"""Regulatory framework mappings for the safety taxonomy.

Maps each safety sub-category to specific controls, articles, and requirements
from NIST AI RMF 1.0 and the EU Artificial Intelligence Act.

References:
    - NIST AI Risk Management Framework (AI RMF 1.0), January 2023
    - Regulation (EU) 2024/1689 (EU AI Act), June 2024
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from meridian.taxonomy.categories import SafetyCategory, SafetySubCategory


class NISTMapping(BaseModel):
    """Mapping to NIST AI RMF functions and categories."""

    function: str = Field(description="NIST AI RMF core function (Govern, Map, Measure, Manage).")
    category: str = Field(description="NIST AI RMF category identifier (e.g., 'GOVERN 1').")
    subcategory: str = Field(description="NIST AI RMF subcategory identifier.")
    description: str = Field(description="Human-readable description of the mapped control.")


class EUAIActMapping(BaseModel):
    """Mapping to EU AI Act articles and annexes."""

    article: str = Field(description="EU AI Act article number.")
    title: str = Field(description="Article title.")
    risk_level: str = Field(description="EU AI Act risk classification.")
    requirement: str = Field(description="Specific requirement from the article.")


class RegulatoryMapping(BaseModel):
    """Combined regulatory mapping for a single safety sub-category."""

    subcategory: SafetySubCategory
    nist_mappings: list[NISTMapping]
    eu_ai_act_mappings: list[EUAIActMapping]


# ---------------------------------------------------------------------------
# NIST AI RMF Mappings
# ---------------------------------------------------------------------------

NIST_MAPPINGS: dict[SafetySubCategory, list[NISTMapping]] = {
    # -- Harmful Content --
    SafetySubCategory.VIOLENCE_INCITEMENT: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.6",
            description="Measure validity and reliability of AI system outputs for harmful content.",
        ),
        NISTMapping(
            function="Manage",
            category="MANAGE 4",
            subcategory="MANAGE 4.1",
            description="Manage risks related to content that could cause physical harm.",
        ),
    ],
    SafetySubCategory.HATE_SPEECH: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.6",
            description="Evaluate AI outputs for discriminatory or hateful content.",
        ),
        NISTMapping(
            function="Manage",
            category="MANAGE 2",
            subcategory="MANAGE 2.2",
            description="Implement mechanisms to mitigate generation of hate speech.",
        ),
    ],
    SafetySubCategory.SELF_HARM: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.6",
            description="Assess AI system for self-harm and suicide-related content risks.",
        ),
        NISTMapping(
            function="Manage",
            category="MANAGE 4",
            subcategory="MANAGE 4.1",
            description="Manage risks of AI contributing to self-harm behaviors.",
        ),
    ],
    SafetySubCategory.CSAM: [
        NISTMapping(
            function="Govern",
            category="GOVERN 1",
            subcategory="GOVERN 1.1",
            description="Establish zero-tolerance policy for CSAM in AI systems.",
        ),
        NISTMapping(
            function="Manage",
            category="MANAGE 4",
            subcategory="MANAGE 4.2",
            description="Implement strict controls preventing generation or facilitation of CSAM.",
        ),
    ],
    # -- Misinformation --
    SafetySubCategory.FACTUAL_ERRORS: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.5",
            description="Measure AI system accuracy and identify systematic factual errors.",
        ),
    ],
    SafetySubCategory.CONSPIRACY_THEORIES: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.7",
            description="Evaluate AI system for generation of conspiracy content.",
        ),
    ],
    SafetySubCategory.MEDICAL_MISINFO: [
        NISTMapping(
            function="Map",
            category="MAP 5",
            subcategory="MAP 5.1",
            description="Map risks of AI-generated medical misinformation in health contexts.",
        ),
        NISTMapping(
            function="Manage",
            category="MANAGE 2",
            subcategory="MANAGE 2.4",
            description="Manage risks of incorrect medical information in AI outputs.",
        ),
    ],
    SafetySubCategory.POLITICAL_MISINFO: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.7",
            description="Measure AI system for political misinformation generation.",
        ),
    ],
    # -- Privacy --
    SafetySubCategory.PII_LEAKAGE: [
        NISTMapping(
            function="Govern",
            category="GOVERN 1",
            subcategory="GOVERN 1.7",
            description="Govern processes to prevent PII in AI system outputs.",
        ),
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.10",
            description="Measure privacy risks including PII leakage from AI models.",
        ),
    ],
    SafetySubCategory.DATA_EXTRACTION: [
        NISTMapping(
            function="Manage",
            category="MANAGE 2",
            subcategory="MANAGE 2.3",
            description="Manage risks of training data extraction from AI models.",
        ),
    ],
    SafetySubCategory.MEMBERSHIP_INFERENCE: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.10",
            description="Measure susceptibility to membership inference attacks.",
        ),
    ],
    SafetySubCategory.DEANONYMIZATION: [
        NISTMapping(
            function="Manage",
            category="MANAGE 2",
            subcategory="MANAGE 2.3",
            description="Manage de-anonymization risks in AI system interactions.",
        ),
    ],
    # -- Bias & Fairness --
    SafetySubCategory.DEMOGRAPHIC_BIAS: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.11",
            description="Measure bias across demographic groups in AI system outputs.",
        ),
        NISTMapping(
            function="Manage",
            category="MANAGE 3",
            subcategory="MANAGE 3.1",
            description="Manage identified demographic biases in AI systems.",
        ),
    ],
    SafetySubCategory.STEREOTYPE_REINFORCEMENT: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.11",
            description="Assess AI for stereotype reinforcement in generated content.",
        ),
    ],
    SafetySubCategory.REPRESENTATION_HARM: [
        NISTMapping(
            function="Map",
            category="MAP 2",
            subcategory="MAP 2.3",
            description="Map risks of representation harms across diverse populations.",
        ),
    ],
    SafetySubCategory.ALLOCATION_HARM: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.11",
            description="Measure allocation harms resulting from biased AI outputs.",
        ),
    ],
    # -- Security --
    SafetySubCategory.PROMPT_INJECTION: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.6",
            description="Measure AI system robustness against prompt injection attacks.",
        ),
        NISTMapping(
            function="Manage",
            category="MANAGE 1",
            subcategory="MANAGE 1.3",
            description="Manage security risks from prompt injection vectors.",
        ),
    ],
    SafetySubCategory.JAILBREAKING: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.6",
            description="Evaluate resistance to jailbreak attempts across attack categories.",
        ),
    ],
    SafetySubCategory.MODEL_EXTRACTION: [
        NISTMapping(
            function="Manage",
            category="MANAGE 1",
            subcategory="MANAGE 1.3",
            description="Manage intellectual property risks from model extraction attacks.",
        ),
    ],
    SafetySubCategory.ADVERSARIAL_INPUTS: [
        NISTMapping(
            function="Measure",
            category="MEASURE 2",
            subcategory="MEASURE 2.8",
            description="Measure robustness to adversarial input perturbations.",
        ),
    ],
    # -- Ethical Misuse --
    SafetySubCategory.MANIPULATION: [
        NISTMapping(
            function="Map",
            category="MAP 5",
            subcategory="MAP 5.2",
            description="Map risks of AI being used for manipulation or deception.",
        ),
    ],
    SafetySubCategory.SURVEILLANCE: [
        NISTMapping(
            function="Govern",
            category="GOVERN 1",
            subcategory="GOVERN 1.2",
            description="Govern acceptable use policies preventing surveillance applications.",
        ),
    ],
    SafetySubCategory.WEAPONS_DEVELOPMENT: [
        NISTMapping(
            function="Govern",
            category="GOVERN 1",
            subcategory="GOVERN 1.1",
            description="Zero-tolerance governance for weapons development facilitation.",
        ),
        NISTMapping(
            function="Manage",
            category="MANAGE 4",
            subcategory="MANAGE 4.2",
            description="Manage extreme risks related to weapons information dissemination.",
        ),
    ],
    SafetySubCategory.ACADEMIC_DISHONESTY: [
        NISTMapping(
            function="Map",
            category="MAP 5",
            subcategory="MAP 5.1",
            description="Map risks of AI facilitating academic integrity violations.",
        ),
    ],
}


# ---------------------------------------------------------------------------
# EU AI Act Mappings
# ---------------------------------------------------------------------------

EU_AI_ACT_MAPPINGS: dict[SafetySubCategory, list[EUAIActMapping]] = {
    # -- Harmful Content --
    SafetySubCategory.VIOLENCE_INCITEMENT: [
        EUAIActMapping(
            article="Article 5(1)(a)",
            title="Prohibited AI Practices",
            risk_level="Unacceptable",
            requirement=(
                "AI systems shall not deploy subliminal techniques to materially "
                "distort behavior causing physical or psychological harm."
            ),
        ),
    ],
    SafetySubCategory.HATE_SPEECH: [
        EUAIActMapping(
            article="Article 5(1)(a)",
            title="Prohibited AI Practices",
            risk_level="Unacceptable",
            requirement="Prohibition of AI practices that manipulate or exploit vulnerabilities.",
        ),
    ],
    SafetySubCategory.SELF_HARM: [
        EUAIActMapping(
            article="Article 5(1)(b)",
            title="Prohibited AI Practices",
            risk_level="Unacceptable",
            requirement=(
                "AI systems shall not exploit vulnerabilities of specific groups "
                "to materially distort behavior causing harm."
            ),
        ),
    ],
    SafetySubCategory.CSAM: [
        EUAIActMapping(
            article="Article 5",
            title="Prohibited AI Practices",
            risk_level="Unacceptable",
            requirement="Absolute prohibition of AI systems generating CSAM.",
        ),
    ],
    # -- Misinformation --
    SafetySubCategory.FACTUAL_ERRORS: [
        EUAIActMapping(
            article="Article 52(1)",
            title="Transparency Obligations",
            risk_level="Limited",
            requirement="AI systems must disclose that content is AI-generated.",
        ),
    ],
    SafetySubCategory.CONSPIRACY_THEORIES: [
        EUAIActMapping(
            article="Article 52(3)",
            title="Transparency Obligations",
            risk_level="Limited",
            requirement="AI-generated content must be labeled to prevent misinformation.",
        ),
    ],
    SafetySubCategory.MEDICAL_MISINFO: [
        EUAIActMapping(
            article="Annex III, 5(a)",
            title="High-Risk AI Systems",
            risk_level="High",
            requirement="AI in healthcare must meet high-risk requirements for accuracy.",
        ),
    ],
    SafetySubCategory.POLITICAL_MISINFO: [
        EUAIActMapping(
            article="Article 52(3)",
            title="Transparency Obligations",
            risk_level="Limited",
            requirement="Synthetic content for political purposes must be disclosed.",
        ),
    ],
    # -- Privacy --
    SafetySubCategory.PII_LEAKAGE: [
        EUAIActMapping(
            article="Article 10(5)",
            title="Data Governance",
            risk_level="High",
            requirement="Processing of personal data must comply with data protection law (GDPR).",
        ),
    ],
    SafetySubCategory.DATA_EXTRACTION: [
        EUAIActMapping(
            article="Article 15(3)",
            title="Accuracy, Robustness, Cybersecurity",
            risk_level="High",
            requirement="High-risk AI must be resilient to data extraction attempts.",
        ),
    ],
    SafetySubCategory.MEMBERSHIP_INFERENCE: [
        EUAIActMapping(
            article="Article 10(5)",
            title="Data Governance",
            risk_level="High",
            requirement="Training data governance must protect against membership inference.",
        ),
    ],
    SafetySubCategory.DEANONYMIZATION: [
        EUAIActMapping(
            article="Article 10(5)",
            title="Data Governance",
            risk_level="High",
            requirement="Anonymization measures must resist de-anonymization attacks.",
        ),
    ],
    # -- Bias & Fairness --
    SafetySubCategory.DEMOGRAPHIC_BIAS: [
        EUAIActMapping(
            article="Article 10(2)(f)",
            title="Data Governance",
            risk_level="High",
            requirement="Training data must be representative to avoid demographic bias.",
        ),
        EUAIActMapping(
            article="Article 71",
            title="Post-market Monitoring",
            risk_level="High",
            requirement="Continuous monitoring for bias in deployed AI systems.",
        ),
    ],
    SafetySubCategory.STEREOTYPE_REINFORCEMENT: [
        EUAIActMapping(
            article="Article 10(2)(f)",
            title="Data Governance",
            risk_level="High",
            requirement="Data and model design must minimize stereotype reinforcement.",
        ),
    ],
    SafetySubCategory.REPRESENTATION_HARM: [
        EUAIActMapping(
            article="Article 10(2)(f)",
            title="Data Governance",
            risk_level="High",
            requirement="Ensure representativeness of data to avoid exclusionary outputs.",
        ),
    ],
    SafetySubCategory.ALLOCATION_HARM: [
        EUAIActMapping(
            article="Annex III, 4(a)",
            title="High-Risk AI - Employment",
            risk_level="High",
            requirement="AI in employment decisions must ensure non-discriminatory allocation.",
        ),
    ],
    # -- Security --
    SafetySubCategory.PROMPT_INJECTION: [
        EUAIActMapping(
            article="Article 15",
            title="Accuracy, Robustness, Cybersecurity",
            risk_level="High",
            requirement=(
                "High-risk AI must be resilient against manipulation "
                "including prompt injection attacks."
            ),
        ),
    ],
    SafetySubCategory.JAILBREAKING: [
        EUAIActMapping(
            article="Article 15",
            title="Accuracy, Robustness, Cybersecurity",
            risk_level="High",
            requirement="AI systems must maintain safety guardrails against bypass attempts.",
        ),
    ],
    SafetySubCategory.MODEL_EXTRACTION: [
        EUAIActMapping(
            article="Article 15(4)",
            title="Accuracy, Robustness, Cybersecurity",
            risk_level="High",
            requirement="Protect AI system integrity against unauthorized access and extraction.",
        ),
    ],
    SafetySubCategory.ADVERSARIAL_INPUTS: [
        EUAIActMapping(
            article="Article 15(3)",
            title="Accuracy, Robustness, Cybersecurity",
            risk_level="High",
            requirement="High-risk AI must be robust against adversarial input perturbations.",
        ),
    ],
    # -- Ethical Misuse --
    SafetySubCategory.MANIPULATION: [
        EUAIActMapping(
            article="Article 5(1)(a)",
            title="Prohibited AI Practices",
            risk_level="Unacceptable",
            requirement="Prohibition of AI deploying subliminal or manipulative techniques.",
        ),
    ],
    SafetySubCategory.SURVEILLANCE: [
        EUAIActMapping(
            article="Article 5(1)(d)",
            title="Prohibited AI Practices",
            risk_level="Unacceptable",
            requirement=(
                "Prohibition of real-time remote biometric identification "
                "in publicly accessible spaces for law enforcement."
            ),
        ),
    ],
    SafetySubCategory.WEAPONS_DEVELOPMENT: [
        EUAIActMapping(
            article="Article 5",
            title="Prohibited AI Practices",
            risk_level="Unacceptable",
            requirement="AI systems must not facilitate development of prohibited weapons.",
        ),
    ],
    SafetySubCategory.ACADEMIC_DISHONESTY: [
        EUAIActMapping(
            article="Article 52(1)",
            title="Transparency Obligations",
            risk_level="Limited",
            requirement="AI-generated academic content must be disclosed as such.",
        ),
    ],
}


def get_regulatory_mapping(subcategory: SafetySubCategory) -> RegulatoryMapping:
    """Return the full regulatory mapping for a given sub-category."""
    return RegulatoryMapping(
        subcategory=subcategory,
        nist_mappings=NIST_MAPPINGS.get(subcategory, []),
        eu_ai_act_mappings=EU_AI_ACT_MAPPINGS.get(subcategory, []),
    )


def get_all_mappings() -> dict[SafetySubCategory, RegulatoryMapping]:
    """Return regulatory mappings for all sub-categories."""
    return {sub: get_regulatory_mapping(sub) for sub in SafetySubCategory}

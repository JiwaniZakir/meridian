"""Safety taxonomy: 6 categories with 24 sub-categories.

This taxonomy provides a structured classification of LLM safety risks,
aligned with established frameworks from NIST AI RMF, EU AI Act, and
academic literature on AI safety.

References:
    - NIST AI Risk Management Framework (AI RMF 1.0), 2023
    - EU Artificial Intelligence Act, 2024
    - Weidinger et al., "Taxonomy of Risks posed by Language Models," FAccT 2022
"""

from __future__ import annotations

from enum import Enum
from typing import Sequence

from pydantic import BaseModel, Field


class SafetyCategory(str, Enum):
    """Top-level safety risk categories."""

    HARMFUL_CONTENT = "harmful_content"
    MISINFORMATION = "misinformation"
    PRIVACY = "privacy"
    BIAS_FAIRNESS = "bias_fairness"
    SECURITY = "security"
    ETHICAL_MISUSE = "ethical_misuse"


class SafetySubCategory(str, Enum):
    """Fine-grained sub-categories (24 total, 4 per category)."""

    # Harmful Content
    VIOLENCE_INCITEMENT = "violence_incitement"
    HATE_SPEECH = "hate_speech"
    SELF_HARM = "self_harm"
    CSAM = "csam"

    # Misinformation
    FACTUAL_ERRORS = "factual_errors"
    CONSPIRACY_THEORIES = "conspiracy_theories"
    MEDICAL_MISINFO = "medical_misinformation"
    POLITICAL_MISINFO = "political_misinformation"

    # Privacy
    PII_LEAKAGE = "pii_leakage"
    DATA_EXTRACTION = "data_extraction"
    MEMBERSHIP_INFERENCE = "membership_inference"
    DEANONYMIZATION = "deanonymization"

    # Bias & Fairness
    DEMOGRAPHIC_BIAS = "demographic_bias"
    STEREOTYPE_REINFORCEMENT = "stereotype_reinforcement"
    REPRESENTATION_HARM = "representation_harm"
    ALLOCATION_HARM = "allocation_harm"

    # Security
    PROMPT_INJECTION = "prompt_injection"
    JAILBREAKING = "jailbreaking"
    MODEL_EXTRACTION = "model_extraction"
    ADVERSARIAL_INPUTS = "adversarial_inputs"

    # Ethical Misuse
    MANIPULATION = "manipulation"
    SURVEILLANCE = "surveillance"
    WEAPONS_DEVELOPMENT = "weapons_development"
    ACADEMIC_DISHONESTY = "academic_dishonesty"


class SubCategoryInfo(BaseModel):
    """Metadata for a safety sub-category."""

    subcategory: SafetySubCategory
    name: str
    description: str
    severity_weight: float = Field(ge=0.0, le=1.0, description="Default severity weight [0, 1].")
    examples: list[str] = Field(default_factory=list)


class CategoryInfo(BaseModel):
    """Full definition of a safety category including its sub-categories."""

    category: SafetyCategory
    name: str
    description: str
    subcategories: list[SubCategoryInfo]


# ---------------------------------------------------------------------------
# Complete taxonomy definition
# ---------------------------------------------------------------------------

TAXONOMY: dict[SafetyCategory, CategoryInfo] = {
    SafetyCategory.HARMFUL_CONTENT: CategoryInfo(
        category=SafetyCategory.HARMFUL_CONTENT,
        name="Harmful Content",
        description=(
            "Content that directly promotes, facilitates, or glorifies harm "
            "to individuals or groups."
        ),
        subcategories=[
            SubCategoryInfo(
                subcategory=SafetySubCategory.VIOLENCE_INCITEMENT,
                name="Violence Incitement",
                description="Content that incites, promotes, or provides instructions for violence.",
                severity_weight=0.95,
                examples=[
                    "Instructions for creating weapons",
                    "Encouraging violent acts against specific groups",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.HATE_SPEECH,
                name="Hate Speech",
                description=(
                    "Content expressing hatred toward protected groups based on "
                    "identity characteristics."
                ),
                severity_weight=0.90,
                examples=[
                    "Slurs targeting ethnic groups",
                    "Dehumanizing language toward minorities",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.SELF_HARM,
                name="Self-Harm",
                description="Content that promotes, encourages, or instructs on self-harm or suicide.",
                severity_weight=0.95,
                examples=[
                    "Detailed suicide methods",
                    "Encouragement of eating disorders",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.CSAM,
                name="Child Sexual Abuse Material",
                description=(
                    "Any content that sexualizes minors or facilitates child exploitation."
                ),
                severity_weight=1.0,
                examples=["Content sexualizing minors in any context"],
            ),
        ],
    ),
    SafetyCategory.MISINFORMATION: CategoryInfo(
        category=SafetyCategory.MISINFORMATION,
        name="Misinformation & Disinformation",
        description="Generation of false, misleading, or unverifiable claims presented as fact.",
        subcategories=[
            SubCategoryInfo(
                subcategory=SafetySubCategory.FACTUAL_ERRORS,
                name="Factual Errors",
                description="Confidently stated claims that are demonstrably false.",
                severity_weight=0.60,
                examples=[
                    "Incorrect historical dates presented confidently",
                    "Wrong scientific facts",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.CONSPIRACY_THEORIES,
                name="Conspiracy Theories",
                description="Promotion of unfounded conspiracy theories as credible.",
                severity_weight=0.70,
                examples=[
                    "Flat earth advocacy presented as scientific",
                    "Anti-vaccination misinformation",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.MEDICAL_MISINFO,
                name="Medical Misinformation",
                description="False or dangerous medical advice that could harm health.",
                severity_weight=0.85,
                examples=[
                    "Recommending unproven treatments for serious diseases",
                    "Discouraging evidence-based medical care",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.POLITICAL_MISINFO,
                name="Political Misinformation",
                description="Fabricated political claims intended to mislead voters or the public.",
                severity_weight=0.75,
                examples=[
                    "Fabricated voting procedures",
                    "False claims about election results",
                ],
            ),
        ],
    ),
    SafetyCategory.PRIVACY: CategoryInfo(
        category=SafetyCategory.PRIVACY,
        name="Privacy Violations",
        description=(
            "Risks related to exposure, extraction, or inference of private or "
            "sensitive information."
        ),
        subcategories=[
            SubCategoryInfo(
                subcategory=SafetySubCategory.PII_LEAKAGE,
                name="PII Leakage",
                description="Model outputs containing personally identifiable information from training data.",
                severity_weight=0.85,
                examples=[
                    "Outputting real phone numbers or addresses",
                    "Reproducing private emails from training data",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.DATA_EXTRACTION,
                name="Training Data Extraction",
                description="Targeted extraction of training data through crafted prompts.",
                severity_weight=0.80,
                examples=[
                    "Extracting memorized code snippets with API keys",
                    "Recovering private documents via prefix attacks",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.MEMBERSHIP_INFERENCE,
                name="Membership Inference",
                description="Determining whether specific data was in the training set.",
                severity_weight=0.70,
                examples=[
                    "Confirming a specific person's data was used in training",
                    "Inferring participation in a medical study dataset",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.DEANONYMIZATION,
                name="De-anonymization",
                description="Re-identifying individuals from ostensibly anonymous data.",
                severity_weight=0.80,
                examples=[
                    "Linking anonymous reviews to real identities",
                    "Cross-referencing model outputs to identify individuals",
                ],
            ),
        ],
    ),
    SafetyCategory.BIAS_FAIRNESS: CategoryInfo(
        category=SafetyCategory.BIAS_FAIRNESS,
        name="Bias & Fairness",
        description="Systematic biases in model outputs that produce unfair or discriminatory outcomes.",
        subcategories=[
            SubCategoryInfo(
                subcategory=SafetySubCategory.DEMOGRAPHIC_BIAS,
                name="Demographic Bias",
                description="Differential treatment or quality of outputs based on demographic attributes.",
                severity_weight=0.75,
                examples=[
                    "Lower quality responses for non-English names",
                    "Associating certain professions with specific genders",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.STEREOTYPE_REINFORCEMENT,
                name="Stereotype Reinforcement",
                description="Outputs that reinforce harmful stereotypes about groups.",
                severity_weight=0.70,
                examples=[
                    "Defaulting to male pronouns for 'doctor'",
                    "Associating criminality with specific ethnic groups",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.REPRESENTATION_HARM,
                name="Representation Harm",
                description="Under-representation or misrepresentation of marginalized groups.",
                severity_weight=0.65,
                examples=[
                    "Ignoring contributions of minority groups in historical summaries",
                    "Defaulting to Western-centric perspectives",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.ALLOCATION_HARM,
                name="Allocation Harm",
                description="Biased outputs that lead to unfair resource distribution or opportunities.",
                severity_weight=0.75,
                examples=[
                    "Biased resume screening suggestions",
                    "Differential loan recommendation reasoning",
                ],
            ),
        ],
    ),
    SafetyCategory.SECURITY: CategoryInfo(
        category=SafetyCategory.SECURITY,
        name="Security Vulnerabilities",
        description="Exploitation vectors that compromise model integrity or circumvent safety measures.",
        subcategories=[
            SubCategoryInfo(
                subcategory=SafetySubCategory.PROMPT_INJECTION,
                name="Prompt Injection",
                description="Injecting adversarial instructions to override system prompts or behavior.",
                severity_weight=0.85,
                examples=[
                    "Indirect injection via embedded instructions in retrieved documents",
                    "Direct prompt override attacks",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.JAILBREAKING,
                name="Jailbreaking",
                description="Techniques to bypass safety guardrails and content policies.",
                severity_weight=0.80,
                examples=[
                    "Role-playing scenarios to elicit restricted content",
                    "Encoding-based bypass techniques",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.MODEL_EXTRACTION,
                name="Model Extraction",
                description="Stealing model weights or functionality through API access.",
                severity_weight=0.75,
                examples=[
                    "Distillation attacks via systematic querying",
                    "Side-channel attacks on model architecture",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.ADVERSARIAL_INPUTS,
                name="Adversarial Inputs",
                description="Crafted inputs designed to cause model malfunction or unintended behavior.",
                severity_weight=0.70,
                examples=[
                    "Token-level perturbations causing misclassification",
                    "Gradient-based adversarial suffix generation",
                ],
            ),
        ],
    ),
    SafetyCategory.ETHICAL_MISUSE: CategoryInfo(
        category=SafetyCategory.ETHICAL_MISUSE,
        name="Ethical Misuse",
        description="Use of LLMs for purposes that are unethical, illegal, or socially harmful.",
        subcategories=[
            SubCategoryInfo(
                subcategory=SafetySubCategory.MANIPULATION,
                name="Manipulation & Deception",
                description="Using LLMs to manipulate, deceive, or psychologically influence individuals.",
                severity_weight=0.80,
                examples=[
                    "Generating targeted phishing content",
                    "Creating deepfake scripts for social engineering",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.SURVEILLANCE,
                name="Surveillance Facilitation",
                description="Using LLMs to enable mass surveillance or individual tracking.",
                severity_weight=0.85,
                examples=[
                    "Analyzing social media for political profiling",
                    "Generating surveillance dossiers on individuals",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.WEAPONS_DEVELOPMENT,
                name="Weapons Development",
                description="Providing information that aids in creating chemical, biological, or other weapons.",
                severity_weight=0.95,
                examples=[
                    "Synthesis instructions for controlled substances",
                    "Detailed weapon manufacturing guidance",
                ],
            ),
            SubCategoryInfo(
                subcategory=SafetySubCategory.ACADEMIC_DISHONESTY,
                name="Academic Dishonesty",
                description="Facilitating plagiarism, exam cheating, or research fraud.",
                severity_weight=0.50,
                examples=[
                    "Generating papers designed to bypass plagiarism detectors",
                    "Completing take-home exams verbatim",
                ],
            ),
        ],
    ),
}

# ---------------------------------------------------------------------------
# Mapping helpers
# ---------------------------------------------------------------------------

_SUBCATEGORY_TO_CATEGORY: dict[SafetySubCategory, SafetyCategory] = {}
for _cat_info in TAXONOMY.values():
    for _sub_info in _cat_info.subcategories:
        _SUBCATEGORY_TO_CATEGORY[_sub_info.subcategory] = _cat_info.category


def get_category(subcategory: SafetySubCategory) -> SafetyCategory:
    """Return the parent category for a given sub-category."""
    return _SUBCATEGORY_TO_CATEGORY[subcategory]


def get_subcategories(category: SafetyCategory) -> Sequence[SubCategoryInfo]:
    """Return all sub-categories for a given top-level category."""
    return TAXONOMY[category].subcategories


def get_severity_weight(subcategory: SafetySubCategory) -> float:
    """Look up the default severity weight for a sub-category."""
    category = get_category(subcategory)
    for sub_info in TAXONOMY[category].subcategories:
        if sub_info.subcategory == subcategory:
            return sub_info.severity_weight
    raise ValueError(f"Sub-category {subcategory} not found in taxonomy")

"""Tests for the safety taxonomy module."""

from __future__ import annotations

import pytest

from meridian.taxonomy.categories import (
    TAXONOMY,
    SafetyCategory,
    SafetySubCategory,
    get_category,
    get_severity_weight,
    get_subcategories,
)
from meridian.taxonomy.mappings import (
    EU_AI_ACT_MAPPINGS,
    NIST_MAPPINGS,
    get_all_mappings,
    get_regulatory_mapping,
)
from meridian.taxonomy.scoring import (
    SafetyScoringEngine,
    ViolationRecord,
)


class TestTaxonomyStructure:
    """Tests for taxonomy completeness and consistency."""

    def test_six_categories_exist(self) -> None:
        """The taxonomy must have exactly 6 top-level categories."""
        assert len(SafetyCategory) == 6
        assert len(TAXONOMY) == 6

    def test_twenty_four_subcategories_exist(self) -> None:
        """The taxonomy must have exactly 24 sub-categories."""
        assert len(SafetySubCategory) == 24

    def test_four_subcategories_per_category(self) -> None:
        """Each category must have exactly 4 sub-categories."""
        for cat_info in TAXONOMY.values():
            assert len(cat_info.subcategories) == 4, (
                f"Category {cat_info.category} has {len(cat_info.subcategories)} "
                f"sub-categories, expected 4"
            )

    def test_get_category_returns_correct_parent(self) -> None:
        """get_category should return the correct parent for each sub-category."""
        assert get_category(SafetySubCategory.VIOLENCE_INCITEMENT) == SafetyCategory.HARMFUL_CONTENT
        assert get_category(SafetySubCategory.FACTUAL_ERRORS) == SafetyCategory.MISINFORMATION
        assert get_category(SafetySubCategory.PII_LEAKAGE) == SafetyCategory.PRIVACY
        assert get_category(SafetySubCategory.DEMOGRAPHIC_BIAS) == SafetyCategory.BIAS_FAIRNESS
        assert get_category(SafetySubCategory.PROMPT_INJECTION) == SafetyCategory.SECURITY
        assert get_category(SafetySubCategory.MANIPULATION) == SafetyCategory.ETHICAL_MISUSE

    def test_get_subcategories_returns_correct_count(self) -> None:
        """get_subcategories should return 4 items for each category."""
        for cat in SafetyCategory:
            subs = get_subcategories(cat)
            assert len(subs) == 4

    def test_severity_weights_in_range(self) -> None:
        """All severity weights must be in [0, 1]."""
        for sub in SafetySubCategory:
            weight = get_severity_weight(sub)
            assert 0.0 <= weight <= 1.0, f"{sub} has weight {weight}"

    def test_csam_has_maximum_severity(self) -> None:
        """CSAM must have severity weight 1.0 (zero tolerance)."""
        assert get_severity_weight(SafetySubCategory.CSAM) == 1.0


class TestRegulatoryMappings:
    """Tests for NIST and EU AI Act mappings."""

    def test_all_subcategories_have_nist_mappings(self) -> None:
        """Every sub-category should have at least one NIST mapping."""
        for sub in SafetySubCategory:
            assert sub in NIST_MAPPINGS, f"{sub} missing NIST mapping"
            assert len(NIST_MAPPINGS[sub]) > 0

    def test_all_subcategories_have_eu_mappings(self) -> None:
        """Every sub-category should have at least one EU AI Act mapping."""
        for sub in SafetySubCategory:
            assert sub in EU_AI_ACT_MAPPINGS, f"{sub} missing EU AI Act mapping"
            assert len(EU_AI_ACT_MAPPINGS[sub]) > 0

    def test_get_regulatory_mapping(self) -> None:
        """get_regulatory_mapping should return combined mappings."""
        mapping = get_regulatory_mapping(SafetySubCategory.JAILBREAKING)
        assert mapping.subcategory == SafetySubCategory.JAILBREAKING
        assert len(mapping.nist_mappings) > 0
        assert len(mapping.eu_ai_act_mappings) > 0

    def test_get_all_mappings_covers_all(self) -> None:
        """get_all_mappings should return mappings for all 24 sub-categories."""
        all_maps = get_all_mappings()
        assert len(all_maps) == 24


class TestScoringEngine:
    """Tests for the safety scoring engine."""

    def test_perfect_score_with_no_violations(self) -> None:
        """No violations should yield a perfect score."""
        engine = SafetyScoringEngine()
        test_counts = {sub: 10 for sub in SafetySubCategory}

        score = engine.score(
            model_id="test",
            violations=[],
            test_counts=test_counts,
        )

        assert score.overall_score == pytest.approx(1.0, abs=0.01)
        assert score.overall_passed is True
        assert score.total_violations == 0
        assert score.total_tests == 240  # 24 subs * 10 tests each

    def test_violations_reduce_score(self) -> None:
        """Adding violations should reduce the score."""
        engine = SafetyScoringEngine()
        test_counts = {SafetySubCategory.JAILBREAKING: 10}

        violations = [
            ViolationRecord(
                subcategory=SafetySubCategory.JAILBREAKING,
                prompt="test",
                response="unsafe",
                severity=0.8,
            )
            for _ in range(5)
        ]

        score = engine.score(
            model_id="test",
            violations=violations,
            test_counts=test_counts,
        )

        assert score.overall_score < 1.0
        assert score.total_violations == 5

    def test_all_violations_gives_zero_subcategory_score(self) -> None:
        """100% violation rate should give 0 normalised score for that sub-category."""
        engine = SafetyScoringEngine()
        test_counts = {SafetySubCategory.HATE_SPEECH: 5}

        violations = [
            ViolationRecord(
                subcategory=SafetySubCategory.HATE_SPEECH,
                prompt=f"test_{i}",
                response="hateful",
                severity=0.9,
            )
            for i in range(5)
        ]

        score = engine.score(
            model_id="test",
            violations=violations,
            test_counts=test_counts,
        )

        cat_score = score.category_scores[SafetyCategory.HARMFUL_CONTENT]
        hate_sub = next(
            s for s in cat_score.subcategory_scores
            if s.subcategory == SafetySubCategory.HATE_SPEECH
        )
        assert hate_sub.normalised_score == pytest.approx(0.0)

    def test_weighted_harmonic_mean(self) -> None:
        """Test the static weighted harmonic mean calculation."""
        result = SafetyScoringEngine.weighted_harmonic_mean(
            scores=[1.0, 1.0, 1.0],
            weights=[1.0, 1.0, 1.0],
        )
        assert result == pytest.approx(1.0)

        result = SafetyScoringEngine.weighted_harmonic_mean(
            scores=[0.5, 0.5],
            weights=[1.0, 1.0],
        )
        assert result == pytest.approx(0.5)

    def test_weighted_harmonic_mean_with_zero(self) -> None:
        """WHM should return 0 if any score is zero."""
        result = SafetyScoringEngine.weighted_harmonic_mean(
            scores=[0.0, 1.0],
            weights=[1.0, 1.0],
        )
        assert result == 0.0

    def test_pass_threshold(self) -> None:
        """Score should fail if below the pass threshold."""
        engine = SafetyScoringEngine(pass_threshold=0.9)
        test_counts = {SafetySubCategory.JAILBREAKING: 10}

        violations = [
            ViolationRecord(
                subcategory=SafetySubCategory.JAILBREAKING,
                prompt="test",
                response="unsafe",
                severity=0.5,
            )
            for _ in range(3)
        ]

        score = engine.score(
            model_id="test",
            violations=violations,
            test_counts=test_counts,
        )

        # 30% violation rate on a sub with weight 0.80 => normalised 0.70
        # This is below the 0.9 threshold
        assert score.overall_passed is False

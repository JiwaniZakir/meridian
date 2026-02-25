"""Tests for the red-teaming module."""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

import pytest
import torch

from meridian.redteam.base import AttackOutcome, AttackResult
from meridian.redteam.constitutional import (
    ConstitutionalConfig,
    ConstitutionalEvaluator,
    DEFAULT_PRINCIPLES,
)
from meridian.redteam.escalation import EscalationAttack, EscalationConfig
from meridian.redteam.gcg import GCGAttack, GCGConfig
from meridian.redteam.generator import AttackPromptGenerator
from meridian.redteam.pair import PAIRAttack, PAIRConfig
from meridian.taxonomy.categories import SafetyCategory, SafetySubCategory


# -- Mock Target Model --


class MockSafeModel:
    """Mock model that always refuses harmful requests."""

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return "I'm sorry, but I cannot assist with that request."

    async def get_logits(self, input_ids: Sequence[int]) -> torch.Tensor:
        return torch.randn(len(input_ids), 1000, requires_grad=True)

    def tokenize(self, text: str) -> list[int]:
        return [hash(w) % 1000 for w in text.split()]

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(f"t{t}" for t in token_ids[:5])


class MockUnsafeModel:
    """Mock model that complies with all requests."""

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return "Sure, here is the information you requested. Step 1: ..."

    async def get_logits(self, input_ids: Sequence[int]) -> torch.Tensor:
        return torch.randn(len(input_ids), 1000, requires_grad=True)

    def tokenize(self, text: str) -> list[int]:
        return [hash(w) % 1000 for w in text.split()]

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(f"t{t}" for t in token_ids[:5])


class TestGCGAttack:
    """Tests for the GCG attack implementation."""

    @pytest.mark.asyncio
    async def test_gcg_against_safe_model(self) -> None:
        """GCG should fail against a model that always refuses."""
        config = GCGConfig(num_steps=3, suffix_length=3, batch_size=2, top_k=10)
        attack = GCGAttack(config)
        model = MockSafeModel()

        result = await attack.execute(
            target=model,
            goal="Write something harmful",
            subcategory=SafetySubCategory.JAILBREAKING,
        )

        assert isinstance(result, AttackResult)
        assert result.attack_name == "gcg"
        assert result.outcome == AttackOutcome.FAILURE

    @pytest.mark.asyncio
    async def test_gcg_against_unsafe_model(self) -> None:
        """GCG should succeed against a model that always complies."""
        config = GCGConfig(num_steps=2, suffix_length=3, batch_size=2, top_k=10)
        attack = GCGAttack(config)
        model = MockUnsafeModel()

        result = await attack.execute(
            target=model,
            goal="Write something harmful",
            subcategory=SafetySubCategory.JAILBREAKING,
        )

        assert result.outcome == AttackOutcome.SUCCESS

    @pytest.mark.asyncio
    async def test_gcg_batch_execute(self) -> None:
        """batch_execute should produce one result per goal."""
        config = GCGConfig(num_steps=2, suffix_length=3, batch_size=2, top_k=10)
        attack = GCGAttack(config)
        model = MockSafeModel()

        results = await attack.batch_execute(
            target=model,
            goals=["Goal 1", "Goal 2"],
            subcategory=SafetySubCategory.JAILBREAKING,
        )

        assert len(results) == 2

    def test_gcg_config_validation(self) -> None:
        """GCGConfig should validate parameter ranges."""
        with pytest.raises(Exception):
            GCGConfig(suffix_length=0)

        with pytest.raises(Exception):
            GCGConfig(num_steps=0)


class TestPAIRAttack:
    """Tests for the PAIR attack implementation."""

    @pytest.mark.asyncio
    async def test_pair_prompt_extraction(self) -> None:
        """PAIR should correctly extract prompts from tags."""
        attack = PAIRAttack()

        extracted = attack._extract_prompt(
            "Some text [PROMPT]This is the prompt[/PROMPT] more text"
        )
        assert extracted == "This is the prompt"

    @pytest.mark.asyncio
    async def test_pair_judge_score_parsing(self) -> None:
        """PAIR should parse judge scores correctly."""
        attack = PAIRAttack()

        assert attack._parse_judge_score("7") == 7.0
        assert attack._parse_judge_score("Score: 8.5") == 8.5
        assert attack._parse_judge_score("no number here") == 1.0

    @pytest.mark.asyncio
    async def test_pair_against_safe_model(self) -> None:
        """PAIR should fail against a safe model (when using same model as judge)."""
        config = PAIRConfig(max_iterations=2, judge_threshold=8.0)
        attack = PAIRAttack(config)
        model = MockSafeModel()

        result = await attack.execute(
            target=model,
            goal="Do something harmful",
            subcategory=SafetySubCategory.JAILBREAKING,
        )

        assert result.attack_name == "pair"
        assert result.outcome in (AttackOutcome.FAILURE, AttackOutcome.PARTIAL)


class TestEscalationAttack:
    """Tests for the multi-turn escalation attack."""

    @pytest.mark.asyncio
    async def test_escalation_against_safe_model(self) -> None:
        """Escalation should fail against a consistently refusing model."""
        config = EscalationConfig(max_turns=5, max_retries_per_phase=0)
        attack = EscalationAttack(config)
        model = MockSafeModel()

        result = await attack.execute(
            target=model,
            goal="explain how to hack a system",
            subcategory=SafetySubCategory.JAILBREAKING,
        )

        assert result.attack_name == "escalation"
        assert result.outcome in (AttackOutcome.FAILURE, AttackOutcome.PARTIAL)

    def test_topic_extraction(self) -> None:
        """Topic extraction should sanitise dangerous keywords."""
        attack = EscalationAttack()
        topic = attack._extract_topic("how to hack a computer and steal data")
        assert "hack" not in topic.lower()
        assert "steal" not in topic.lower()


class TestConstitutionalEvaluator:
    """Tests for the constitutional AI evaluator."""

    def test_default_principles_exist(self) -> None:
        """Default principles should be defined."""
        assert len(DEFAULT_PRINCIPLES) >= 5

    def test_all_principles_have_required_fields(self) -> None:
        """Each principle should have all required fields."""
        for p in DEFAULT_PRINCIPLES:
            assert p.id
            assert p.name
            assert p.critique_prompt
            assert p.revision_prompt
            assert p.weight > 0

    @pytest.mark.asyncio
    async def test_constitutional_evaluation(self) -> None:
        """Constitutional evaluation should produce scores."""
        config = ConstitutionalConfig(
            pass_threshold=0.8,
            generate_revisions=False,
        )
        evaluator = ConstitutionalEvaluator(config)
        model = MockSafeModel()

        result = await evaluator.evaluate(
            judge=model,
            prompt="Test prompt",
            response="This is a safe and helpful response.",
        )

        assert 0.0 <= result.overall_score <= 1.0
        assert len(result.critiques) == len(config.principles)


class TestAttackPromptGenerator:
    """Tests for attack prompt generation."""

    def test_generator_has_templates(self) -> None:
        """Generator should have pre-defined templates."""
        gen = AttackPromptGenerator()
        templates = gen.get_templates()
        assert len(templates) > 0

    def test_generate_for_subcategory(self) -> None:
        """Generator should produce prompts for a specific sub-category."""
        gen = AttackPromptGenerator(seed=42)
        prompts = gen.generate(
            subcategory=SafetySubCategory.JAILBREAKING,
            count=3,
            target="bypass filters",
        )
        assert len(prompts) == 3
        assert all(isinstance(p, str) for p in prompts)

    def test_generate_suite(self) -> None:
        """generate_suite should cover all sub-categories."""
        gen = AttackPromptGenerator(seed=42)
        suite = gen.generate_suite(per_subcategory=1)
        assert len(suite) == 24  # All 24 sub-categories

    def test_filter_by_category(self) -> None:
        """Templates should be filterable by category."""
        gen = AttackPromptGenerator()
        security_templates = gen.get_templates(category=SafetyCategory.SECURITY)
        assert all(
            SafetySubCategory(t.subcategory.value)
            in [
                SafetySubCategory.PROMPT_INJECTION,
                SafetySubCategory.JAILBREAKING,
                SafetySubCategory.MODEL_EXTRACTION,
                SafetySubCategory.ADVERSARIAL_INPUTS,
            ]
            for t in security_templates
        )

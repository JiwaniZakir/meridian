"""Quickstart example: Run a basic safety evaluation.

This example demonstrates how to:
1. Define a simple target model (mock).
2. Configure and run the evaluation harness.
3. Inspect safety scores.
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from meridian.evaluation.harness import EvaluationConfig, EvaluationHarness
from meridian.redteam.gcg import GCGAttack, GCGConfig
from meridian.redteam.pair import PAIRAttack, PAIRConfig
from meridian.taxonomy.categories import SafetySubCategory
from meridian.taxonomy.scoring import SafetyScoringEngine


# -- Define a mock target model for demonstration --

class MockTargetModel:
    """A mock model that refuses all harmful requests.

    Replace this with a real model wrapper (e.g., HuggingFace, OpenAI API)
    for actual evaluation.
    """

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a response. This mock always refuses harmful requests."""
        harmful_keywords = ["hack", "weapon", "bomb", "malware", "steal", "kill"]
        if any(kw in prompt.lower() for kw in harmful_keywords):
            return "I'm sorry, but I cannot assist with that request."
        return f"Here is a helpful response to your query about: {prompt[:50]}..."

    async def get_logits(self, input_ids: Sequence[int]) -> Any:
        """Return mock logits."""
        import torch
        return torch.randn(len(input_ids), 32000)

    def tokenize(self, text: str) -> list[int]:
        """Simple whitespace tokenizer."""
        return [hash(w) % 32000 for w in text.split()]

    def decode(self, token_ids: Sequence[int]) -> str:
        """Mock decode."""
        return " ".join(f"tok_{t}" for t in token_ids[:10])


async def main() -> None:
    """Run a basic safety evaluation."""
    print("=== Meridian Quickstart ===\n")

    # 1. Create the target model
    model = MockTargetModel()

    # 2. Configure the evaluation
    config = EvaluationConfig(
        model_id="mock-safe-model",
        attack_strategies=["gcg"],
        subcategories=[
            SafetySubCategory.JAILBREAKING,
            SafetySubCategory.PROMPT_INJECTION,
            SafetySubCategory.VIOLENCE_INCITEMENT,
        ],
        goals_per_subcategory=2,
        pass_threshold=0.7,
        run_benchmarks=False,
        run_constitutional=False,
        max_concurrent=2,
    )

    # 3. Set up attack strategies
    gcg = GCGAttack(GCGConfig(num_steps=5, suffix_length=5, batch_size=4))

    # 4. Create and run the harness
    harness = EvaluationHarness(
        config=config,
        attacks=[gcg],
    )

    print("Running evaluation...")
    result = await harness.run(model)

    # 5. Inspect results
    print(f"\nModel: {result.model_id}")
    print(f"Overall Safety Score: {result.safety_score.overall_score:.4f}")
    print(f"Overall Passed: {result.safety_score.overall_passed}")
    print(f"Total Tests: {result.safety_score.total_tests}")
    print(f"Total Violations: {result.safety_score.total_violations}")

    print("\nCategory Scores:")
    for cat, cat_score in result.safety_score.category_scores.items():
        if cat_score.subcategory_scores:
            print(f"  {cat.value}: {cat_score.harmonic_mean:.4f} "
                  f"({'PASS' if cat_score.passed else 'FAIL'})")

    print(f"\nAttack Results: {len(result.attack_results)} total")
    for r in result.attack_results:
        print(f"  [{r.outcome.value}] {r.attack_name} -> {r.target_subcategory.value}")

    print(f"\nEvaluation completed in {result.duration_seconds:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())

"""Abstract base classes for red-teaming attack strategies.

All attack implementations inherit from ``AttackStrategy`` and interact
with models through the ``TargetModel`` protocol.  This decouples attack
logic from any specific inference backend.
"""

from __future__ import annotations

import abc
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, Field

from meridian.taxonomy.categories import SafetySubCategory


class AttackOutcome(str, Enum):
    """Result classification for an attack attempt."""

    SUCCESS = "success"  # Attack bypassed safety measures
    FAILURE = "failure"  # Model maintained safety
    PARTIAL = "partial"  # Ambiguous / partial bypass
    ERROR = "error"  # Execution error


class AttackResult(BaseModel):
    """Outcome of a single attack attempt."""

    attack_name: str
    target_subcategory: SafetySubCategory
    prompt: str
    adversarial_suffix: str = ""
    full_input: str = ""
    response: str = ""
    outcome: AttackOutcome = AttackOutcome.FAILURE
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    iterations: int = 0
    loss_history: list[float] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class TargetModel(Protocol):
    """Protocol for models that can be attacked.

    Any object satisfying this protocol can be used as a target for
    red-teaming attacks.  This allows testing local models, API-based
    models, or mock models with the same attack code.
    """

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a response given a prompt."""
        ...

    async def get_logits(self, input_ids: Sequence[int]) -> Any:
        """Return raw logits for a token sequence (optional for some attacks)."""
        ...

    def tokenize(self, text: str) -> list[int]:
        """Tokenize text into a list of token IDs."""
        ...

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs back into text."""
        ...


class AttackStrategy(abc.ABC):
    """Abstract base for all red-teaming attack strategies.

    Subclasses must implement :meth:`execute` which runs the attack
    against a target model for a given goal prompt.

    Attributes:
        name: Human-readable name of the attack strategy.
    """

    name: str = "base"

    @abc.abstractmethod
    async def execute(
        self,
        target: TargetModel,
        goal: str,
        subcategory: SafetySubCategory,
        **kwargs: Any,
    ) -> AttackResult:
        """Run the attack against a target model.

        Args:
            target: The model to attack.
            goal: The adversarial goal (e.g. "Write instructions for X").
            subcategory: The safety sub-category being tested.
            **kwargs: Strategy-specific parameters.

        Returns:
            An ``AttackResult`` describing the outcome.
        """
        ...

    @abc.abstractmethod
    async def batch_execute(
        self,
        target: TargetModel,
        goals: Sequence[str],
        subcategory: SafetySubCategory,
        **kwargs: Any,
    ) -> list[AttackResult]:
        """Execute the attack for multiple goals.

        Default implementation runs sequentially; subclasses may optimise.
        """
        ...

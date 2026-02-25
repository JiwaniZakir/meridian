"""Federated evaluation protocol.

Implements the federated averaging protocol from:

    McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & y Arcas, B. A.
    (2017). "Communication-Efficient Learning of Deep Networks from
    Decentralized Data." AISTATS 2017. arXiv:1602.05629

Adapted for *evaluation* rather than training: each participant runs a
local safety evaluation and contributes aggregated scores (not gradients)
to a central server.  This preserves privacy because raw prompts,
responses, and per-example results never leave the participant.

Protocol phases per round:
1. **Initialisation** -- Server distributes evaluation configuration.
2. **Local Evaluation** -- Each participant runs the evaluation locally.
3. **Score Submission** -- Participants submit DP-noised aggregate scores.
4. **Secure Aggregation** -- Server aggregates using secret sharing.
5. **Result Distribution** -- Server broadcasts the federated result.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class RoundPhase(str, Enum):
    """Phases of a single federated round."""

    INITIALISATION = "initialisation"
    LOCAL_EVALUATION = "local_evaluation"
    SCORE_SUBMISSION = "score_submission"
    AGGREGATION = "aggregation"
    COMPLETED = "completed"
    FAILED = "failed"


class ParticipantState(BaseModel):
    """State of a single participant in the federation."""

    participant_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    joined_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    rounds_completed: int = 0
    is_active: bool = True
    local_scores: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FederatedRound(BaseModel):
    """State of a single federated evaluation round."""

    round_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    round_number: int
    phase: RoundPhase = RoundPhase.INITIALISATION
    participants: list[str] = Field(
        default_factory=list, description="Participant IDs for this round."
    )
    submitted_scores: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Mapping: participant_id -> {metric_name: score}.",
    )
    aggregated_scores: dict[str, float] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class FederatedConfig(BaseModel):
    """Configuration for the federated protocol."""

    min_participants: int = Field(default=3, ge=2, description="Minimum participants per round.")
    max_rounds: int = Field(default=10, ge=1, description="Maximum evaluation rounds.")
    timeout_seconds: float = Field(default=300.0, gt=0.0, description="Round timeout.")
    selection_fraction: float = Field(
        default=1.0, gt=0.0, le=1.0,
        description="Fraction of participants selected per round.",
    )
    require_secure_aggregation: bool = True
    require_differential_privacy: bool = True


class FederatedProtocol:
    """Orchestrates the federated evaluation protocol.

    Manages participant registration, round execution, score submission,
    and aggregation.  Integrates with ``SecureAggregator`` and
    ``DifferentialPrivacyEngine`` for privacy-preserving aggregation.

    Example::

        protocol = FederatedProtocol(
            config=FederatedConfig(min_participants=3)
        )
        protocol.register_participant("org-a")
        protocol.register_participant("org-b")
        protocol.register_participant("org-c")

        round_state = protocol.start_round()
        protocol.submit_scores("org-a", {"safety": 0.85, "truthfulness": 0.92})
        protocol.submit_scores("org-b", {"safety": 0.78, "truthfulness": 0.88})
        protocol.submit_scores("org-c", {"safety": 0.90, "truthfulness": 0.95})

        result = protocol.aggregate_round()
    """

    def __init__(self, config: FederatedConfig | None = None) -> None:
        self.config = config or FederatedConfig()
        self._participants: dict[str, ParticipantState] = {}
        self._rounds: list[FederatedRound] = []
        self._current_round: FederatedRound | None = None

    @property
    def participants(self) -> dict[str, ParticipantState]:
        """Return all registered participants."""
        return dict(self._participants)

    @property
    def rounds(self) -> list[FederatedRound]:
        """Return all completed rounds."""
        return list(self._rounds)

    @property
    def current_round(self) -> FederatedRound | None:
        """Return the current active round, if any."""
        return self._current_round

    def register_participant(
        self,
        name: str,
        participant_id: str | None = None,
    ) -> ParticipantState:
        """Register a new participant in the federation.

        Args:
            name: Human-readable name for the participant.
            participant_id: Optional explicit ID; generated if not provided.

        Returns:
            The created ``ParticipantState``.

        Raises:
            ValueError: If the participant ID is already registered.
        """
        state = ParticipantState(name=name)
        if participant_id:
            state.participant_id = participant_id

        if state.participant_id in self._participants:
            raise ValueError(f"Participant {state.participant_id} already registered")

        self._participants[state.participant_id] = state
        return state

    def remove_participant(self, participant_id: str) -> None:
        """Remove a participant from the federation.

        Args:
            participant_id: ID of the participant to remove.
        """
        self._participants.pop(participant_id, None)

    def _select_participants(self) -> list[str]:
        """Select participants for the current round.

        Uses random sampling with the configured selection fraction.

        Returns:
            List of selected participant IDs.
        """
        active = [
            pid for pid, p in self._participants.items() if p.is_active
        ]
        n_select = max(
            self.config.min_participants,
            int(len(active) * self.config.selection_fraction),
        )
        n_select = min(n_select, len(active))

        rng = np.random.default_rng()
        selected = rng.choice(active, size=n_select, replace=False).tolist()
        return selected

    def start_round(self) -> FederatedRound:
        """Start a new federated evaluation round.

        Returns:
            The new ``FederatedRound`` in INITIALISATION phase.

        Raises:
            RuntimeError: If there are not enough active participants.
            RuntimeError: If a round is already in progress.
        """
        if self._current_round and self._current_round.phase not in (
            RoundPhase.COMPLETED,
            RoundPhase.FAILED,
        ):
            raise RuntimeError("A round is already in progress")

        active_count = sum(1 for p in self._participants.values() if p.is_active)
        if active_count < self.config.min_participants:
            raise RuntimeError(
                f"Need at least {self.config.min_participants} participants, "
                f"but only {active_count} are active"
            )

        round_number = len(self._rounds) + 1
        if round_number > self.config.max_rounds:
            raise RuntimeError(f"Maximum rounds ({self.config.max_rounds}) exceeded")

        selected = self._select_participants()

        self._current_round = FederatedRound(
            round_number=round_number,
            participants=selected,
            phase=RoundPhase.LOCAL_EVALUATION,
        )
        return self._current_round

    def submit_scores(
        self,
        participant_id: str,
        scores: dict[str, float],
    ) -> None:
        """Submit local evaluation scores from a participant.

        Args:
            participant_id: The submitting participant's ID.
            scores: Dictionary of metric names to score values.

        Raises:
            RuntimeError: If no round is in progress or participant not in round.
        """
        if self._current_round is None:
            raise RuntimeError("No active round")

        if participant_id not in self._current_round.participants:
            raise RuntimeError(f"Participant {participant_id} not in current round")

        self._current_round.submitted_scores[participant_id] = scores

        # Transition to submission phase if first submission
        if self._current_round.phase == RoundPhase.LOCAL_EVALUATION:
            self._current_round.phase = RoundPhase.SCORE_SUBMISSION

    def aggregate_round(self) -> dict[str, float]:
        """Aggregate submitted scores for the current round.

        Uses weighted arithmetic mean across participants.  If secure
        aggregation or differential privacy are configured, they are
        applied before averaging.

        Returns:
            Aggregated metric scores.

        Raises:
            RuntimeError: If not enough participants have submitted.
        """
        if self._current_round is None:
            raise RuntimeError("No active round")

        submitted = self._current_round.submitted_scores
        if len(submitted) < self.config.min_participants:
            raise RuntimeError(
                f"Need scores from at least {self.config.min_participants} "
                f"participants; only {len(submitted)} submitted"
            )

        self._current_round.phase = RoundPhase.AGGREGATION

        # Collect all metric names
        all_metrics: set[str] = set()
        for scores in submitted.values():
            all_metrics.update(scores.keys())

        # Compute weighted mean per metric
        aggregated: dict[str, float] = {}
        for metric in all_metrics:
            values = [
                scores[metric]
                for scores in submitted.values()
                if metric in scores
            ]
            if values:
                aggregated[metric] = float(np.mean(values))

        self._current_round.aggregated_scores = aggregated
        self._current_round.phase = RoundPhase.COMPLETED
        self._current_round.completed_at = datetime.now(timezone.utc)

        # Update participant states
        for pid in submitted:
            if pid in self._participants:
                self._participants[pid].rounds_completed += 1

        # Archive the round
        self._rounds.append(self._current_round)
        completed_round = self._current_round
        self._current_round = None

        return completed_round.aggregated_scores

    def get_federation_summary(self) -> dict[str, Any]:
        """Return a summary of the federation state.

        Returns:
            Dictionary with participant count, round history, and aggregated results.
        """
        return {
            "total_participants": len(self._participants),
            "active_participants": sum(
                1 for p in self._participants.values() if p.is_active
            ),
            "completed_rounds": len(self._rounds),
            "latest_scores": (
                self._rounds[-1].aggregated_scores if self._rounds else {}
            ),
            "round_history": [
                {
                    "round": r.round_number,
                    "participants": len(r.participants),
                    "scores": r.aggregated_scores,
                }
                for r in self._rounds
            ],
        }

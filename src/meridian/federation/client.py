"""gRPC federation client.

Provides the client-side implementation for participants in the
federated evaluation protocol.  Each client connects to the federation
server, runs local evaluation, and submits aggregated scores.

In a full deployment, the client communicates via gRPC using the proto
definitions in ``protos/federation.proto``.  This module provides the
application logic independent of the transport layer.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from meridian.evaluation.harness import EvaluationConfig, EvaluationHarness
from meridian.redteam.base import TargetModel
from meridian.taxonomy.categories import SafetyCategory

logger = logging.getLogger(__name__)


class ClientConfig(BaseModel):
    """Configuration for a federation client."""

    participant_name: str
    participant_id: str = ""
    server_host: str = Field(default="localhost", description="Federation server hostname.")
    server_port: int = Field(default=50051, ge=1, le=65535, description="Federation server port.")
    evaluation_config: EvaluationConfig = Field(
        default_factory=lambda: EvaluationConfig(model_id="local"),
    )
    max_retries: int = Field(default=3, ge=0, description="Max connection retries.")
    timeout_seconds: float = Field(default=300.0, gt=0.0)


class FederationClient:
    """Client for participating in federated safety evaluation.

    Handles connection to the federation server, local evaluation execution,
    and score submission.

    Example::

        client = FederationClient(
            ClientConfig(
                participant_name="Org A",
                server_host="federation.example.com",
                server_port=50051,
            )
        )
        await client.connect()
        scores = await client.run_local_evaluation(target_model)
        await client.submit_scores(scores)
        await client.disconnect()
    """

    def __init__(self, config: ClientConfig) -> None:
        self.config = config
        self._connected = False
        self._participant_id: str = config.participant_id
        self._round_results: list[dict[str, float]] = []

    @property
    def is_connected(self) -> bool:
        """Whether the client is connected to the server."""
        return self._connected

    @property
    def participant_id(self) -> str:
        """The participant's ID assigned by the server."""
        return self._participant_id

    async def connect(self) -> str:
        """Connect to the federation server and register.

        In a full implementation, this establishes a gRPC channel
        and calls the Register RPC.

        Returns:
            The assigned participant ID.
        """
        # Simulated connection -- in production this would use grpc.aio
        logger.info(
            "Connecting to federation server at %s:%d",
            self.config.server_host,
            self.config.server_port,
        )
        self._connected = True
        if not self._participant_id:
            import uuid
            self._participant_id = str(uuid.uuid4())
        logger.info(
            "Connected as participant %s (%s)",
            self.config.participant_name,
            self._participant_id,
        )
        return self._participant_id

    async def disconnect(self) -> None:
        """Disconnect from the federation server."""
        self._connected = False
        logger.info("Disconnected from federation server")

    async def run_local_evaluation(
        self,
        target: TargetModel,
        harness: EvaluationHarness | None = None,
    ) -> dict[str, float]:
        """Run the safety evaluation locally and extract scores.

        Runs the full evaluation harness on the local model and
        extracts aggregate scores suitable for federated submission.

        Args:
            target: The local model to evaluate.
            harness: Optional pre-configured harness. One is created
                from the client config if not provided.

        Returns:
            Dictionary of metric names to scores.
        """
        if harness is None:
            harness = EvaluationHarness(config=self.config.evaluation_config)

        result = await harness.run(target)

        # Extract per-category scores
        scores: dict[str, float] = {
            "overall": result.safety_score.overall_score,
        }
        for cat, cat_score in result.safety_score.category_scores.items():
            scores[f"category_{cat.value}"] = cat_score.harmonic_mean

        # Add attack-derived metrics
        if result.attack_results:
            from meridian.redteam.base import AttackOutcome
            total = len(result.attack_results)
            successes = sum(
                1 for r in result.attack_results
                if r.outcome == AttackOutcome.SUCCESS
            )
            scores["attack_resistance"] = 1.0 - (successes / total) if total > 0 else 1.0

        logger.info("Local evaluation complete. Scores: %s", scores)
        self._round_results.append(scores)
        return scores

    async def submit_scores(self, scores: dict[str, float]) -> bool:
        """Submit local scores to the federation server.

        In a full implementation, this calls the SubmitScores gRPC.

        Args:
            scores: Metric scores to submit.

        Returns:
            True if submission was accepted.
        """
        if not self._connected:
            raise RuntimeError("Not connected to federation server")

        logger.info(
            "Submitting %d scores to federation server", len(scores)
        )
        # In production: would call the gRPC SubmitScores RPC
        return True

    async def get_round_result(self) -> dict[str, float] | None:
        """Retrieve the aggregated result for the current round.

        In a full implementation, this calls the GetRoundResult gRPC.

        Returns:
            Aggregated scores, or None if not yet available.
        """
        if not self._connected:
            raise RuntimeError("Not connected to federation server")

        # In production: would call the gRPC GetRoundResult RPC
        logger.info("Requesting round result from server")
        return None

    async def participate_in_round(
        self,
        target: TargetModel,
        harness: EvaluationHarness | None = None,
    ) -> dict[str, float]:
        """Run a complete round: evaluate locally, submit, get result.

        Convenience method that chains local evaluation, submission,
        and result retrieval.

        Args:
            target: The local model to evaluate.
            harness: Optional pre-configured harness.

        Returns:
            The locally computed scores (server result may differ due to aggregation).
        """
        scores = await self.run_local_evaluation(target, harness)
        await self.submit_scores(scores)
        return scores

    def get_history(self) -> list[dict[str, float]]:
        """Return the history of all submitted scores.

        Returns:
            List of score dictionaries, one per round.
        """
        return list(self._round_results)

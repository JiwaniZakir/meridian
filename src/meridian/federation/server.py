"""gRPC federation server.

Provides the server-side implementation of the federated evaluation
protocol.  Participants connect via gRPC and submit local evaluation
scores, which are aggregated using secure aggregation and differential
privacy.

The server manages:
- Participant registration and heartbeats
- Round lifecycle (start, collect, aggregate)
- Privacy budget tracking
- Result distribution
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from pydantic import BaseModel, Field

from meridian.federation.aggregation import SecureAggregator, ShareConfig
from meridian.federation.privacy import DPConfig, DifferentialPrivacyEngine
from meridian.federation.protocol import FederatedConfig, FederatedProtocol

logger = logging.getLogger(__name__)


class ServerConfig(BaseModel):
    """Configuration for the federation server."""

    host: str = Field(default="0.0.0.0", description="Server bind address.")
    port: int = Field(default=50051, ge=1, le=65535, description="Server port.")
    federation_config: FederatedConfig = Field(default_factory=FederatedConfig)
    dp_config: DPConfig = Field(default_factory=DPConfig)
    share_config: ShareConfig = Field(default_factory=ShareConfig)
    max_message_size: int = Field(
        default=100 * 1024 * 1024,
        description="Maximum gRPC message size in bytes (100 MB default).",
    )


class FederationServer:
    """Federation server that orchestrates distributed safety evaluation.

    Manages the lifecycle of federated evaluation rounds, coordinates
    participant submissions, and produces privacy-preserving aggregated
    results.

    Example::

        server = FederationServer(ServerConfig(port=50051))
        await server.start()
        # ... participants connect and submit scores ...
        await server.stop()

    Note:
        In production, this would run as a gRPC service using the proto
        definitions in ``protos/federation.proto``.  This class provides
        the application logic independent of the transport layer.
    """

    def __init__(self, config: ServerConfig | None = None) -> None:
        self.config = config or ServerConfig()
        self.protocol = FederatedProtocol(self.config.federation_config)
        self.dp_engine = DifferentialPrivacyEngine(self.config.dp_config)
        self.aggregator = SecureAggregator(self.config.share_config)
        self._running = False
        self._round_results: list[dict[str, float]] = []

    @property
    def is_running(self) -> bool:
        """Whether the server is currently running."""
        return self._running

    async def start(self) -> None:
        """Start the federation server.

        In a full implementation, this would start the gRPC server.
        Here it initialises the server state.
        """
        self._running = True
        logger.info(
            "Federation server started on %s:%d",
            self.config.host,
            self.config.port,
        )

    async def stop(self) -> None:
        """Stop the federation server gracefully."""
        self._running = False
        logger.info("Federation server stopped")

    def register_participant(self, name: str, participant_id: str | None = None) -> str:
        """Register a new participant.

        Args:
            name: Human-readable participant name.
            participant_id: Optional explicit ID.

        Returns:
            The participant's assigned ID.
        """
        state = self.protocol.register_participant(name, participant_id)
        logger.info("Registered participant: %s (%s)", name, state.participant_id)
        return state.participant_id

    async def start_round(self) -> str:
        """Initiate a new federated evaluation round.

        Returns:
            The round ID.

        Raises:
            RuntimeError: If prerequisites are not met.
        """
        round_state = self.protocol.start_round()
        logger.info(
            "Started round %d with %d participants",
            round_state.round_number,
            len(round_state.participants),
        )
        return round_state.round_id

    async def submit_scores(
        self,
        participant_id: str,
        scores: dict[str, float],
    ) -> dict[str, float]:
        """Accept scores from a participant, applying DP noise.

        Args:
            participant_id: The submitting participant's ID.
            scores: Raw evaluation scores.

        Returns:
            The DP-noised scores that were actually submitted.
        """
        # Apply differential privacy to the scores
        noised_scores = {
            metric: self.dp_engine.add_noise(value, record=False)
            for metric, value in scores.items()
        }
        # Record once for the whole submission
        self.dp_engine.accountant.record_round(
            self.config.dp_config.epsilon,
            self.config.dp_config.delta,
        )

        self.protocol.submit_scores(participant_id, noised_scores)
        logger.info("Received scores from participant %s", participant_id)
        return noised_scores

    async def aggregate_round(self) -> dict[str, float]:
        """Aggregate the current round's scores.

        Returns:
            The aggregated scores.
        """
        result = self.protocol.aggregate_round()
        self._round_results.append(result)
        logger.info("Round aggregation complete: %s", result)
        return result

    async def run_round(self, submissions: dict[str, dict[str, float]]) -> dict[str, float]:
        """Run a complete round: start, collect submissions, aggregate.

        Convenience method for running a full round synchronously.

        Args:
            submissions: Mapping participant_id -> scores.

        Returns:
            Aggregated results.
        """
        await self.start_round()
        for pid, scores in submissions.items():
            await self.submit_scores(pid, scores)
        return await self.aggregate_round()

    def get_privacy_report(self) -> dict[str, Any]:
        """Return a summary of privacy expenditure.

        Returns:
            Privacy accounting information.
        """
        return {
            "total_epsilon": self.dp_engine.accountant.total_epsilon,
            "total_delta": self.dp_engine.accountant.total_delta,
            "rounds": self.dp_engine.accountant.rounds,
            "remaining_epsilon": self.dp_engine.accountant.remaining_epsilon,
            "remaining_delta": self.dp_engine.accountant.remaining_delta,
            "mechanism": self.config.dp_config.mechanism,
            "per_round_epsilon": self.config.dp_config.epsilon,
            "per_round_delta": self.config.dp_config.delta,
        }

    def get_status(self) -> dict[str, Any]:
        """Return the current server status.

        Returns:
            Server state information.
        """
        summary = self.protocol.get_federation_summary()
        return {
            "running": self._running,
            "host": self.config.host,
            "port": self.config.port,
            "federation": summary,
            "privacy": self.get_privacy_report(),
            "completed_rounds": len(self._round_results),
        }

"""Differential privacy mechanisms for federated evaluation.

Implements the Gaussian mechanism for (epsilon, delta)-differential privacy,
following the analytical calibration from:

    Balle, B., & Wang, Y. (2018). "Improving the Gaussian Mechanism for
    Differential Privacy: Analytical Calibration and Optimal Denoising."
    ICML 2018. arXiv:1805.06530

And the foundational DP-SGD framework from:

    Abadi, M., Chu, A., Goodfellow, I., et al. (2016).
    "Deep Learning with Differential Privacy." CCS 2016.

In the context of federated safety evaluation, we apply differential
privacy to the *aggregated scores* submitted by each participant.  This
ensures that the contribution of any single test example cannot be
inferred from the aggregated result.

Key definitions:
- epsilon (e): Privacy loss parameter. Lower = more private.
- delta (d): Probability of privacy guarantee failure.
- sensitivity (S): Maximum change in output when one input changes.

The Gaussian mechanism adds noise ~ N(0, sigma^2) where:
    sigma >= S * sqrt(2 * ln(1.25 / delta)) / epsilon
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from pydantic import BaseModel, Field


class DPConfig(BaseModel):
    """Configuration for differential privacy."""

    epsilon: float = Field(
        default=1.0,
        gt=0.0,
        description="Privacy budget (epsilon). Lower = more private.",
    )
    delta: float = Field(
        default=1e-5,
        gt=0.0,
        lt=1.0,
        description="Privacy failure probability (delta).",
    )
    sensitivity: float = Field(
        default=1.0,
        gt=0.0,
        description="L2 sensitivity of the query. For scores in [0,1], this is 1.0.",
    )
    clip_low: float = Field(
        default=0.0,
        description="Lower bound for clipping scores before adding noise.",
    )
    clip_high: float = Field(
        default=1.0,
        description="Upper bound for clipping scores before adding noise.",
    )
    mechanism: str = Field(
        default="gaussian",
        description="Noise mechanism: 'gaussian' or 'laplace'.",
    )
    seed: int | None = Field(default=None, description="Random seed for reproducibility.")


class PrivacyAccountant(BaseModel):
    """Tracks cumulative privacy expenditure across rounds.

    Uses basic composition: after k rounds each with (e, d)-DP,
    the total guarantee is (k*e, k*d)-DP.

    Advanced composition (Dwork, Rothblum, Vadhan 2010) provides:
        total_epsilon = sqrt(2k * ln(1/delta')) * e + k * e * (exp(e) - 1)
    """

    total_epsilon: float = 0.0
    total_delta: float = 0.0
    rounds: int = 0
    budget_epsilon: float = Field(
        default=10.0, description="Maximum allowed total epsilon."
    )
    budget_delta: float = Field(
        default=1e-3, description="Maximum allowed total delta."
    )

    def record_round(self, epsilon: float, delta: float) -> None:
        """Record a single round of privacy expenditure.

        Args:
            epsilon: Epsilon used in this round.
            delta: Delta used in this round.

        Raises:
            RuntimeError: If the privacy budget would be exceeded.
        """
        new_epsilon = self.total_epsilon + epsilon
        new_delta = self.total_delta + delta

        if new_epsilon > self.budget_epsilon:
            raise RuntimeError(
                f"Privacy budget exceeded: {new_epsilon:.4f} > {self.budget_epsilon}"
            )
        if new_delta > self.budget_delta:
            raise RuntimeError(
                f"Delta budget exceeded: {new_delta:.6f} > {self.budget_delta}"
            )

        self.total_epsilon = new_epsilon
        self.total_delta = new_delta
        self.rounds += 1

    @property
    def remaining_epsilon(self) -> float:
        """Remaining epsilon budget."""
        return self.budget_epsilon - self.total_epsilon

    @property
    def remaining_delta(self) -> float:
        """Remaining delta budget."""
        return self.budget_delta - self.total_delta

    def advanced_composition_epsilon(self, delta_prime: float = 1e-5) -> float:
        """Compute tighter epsilon bound using advanced composition.

        For k rounds of (e, d)-DP:
            total_e <= sqrt(2k * ln(1/delta')) * e + k * e * (exp(e) - 1)

        Args:
            delta_prime: Additional failure probability for the composition.

        Returns:
            Tighter upper bound on total epsilon.
        """
        if self.rounds == 0:
            return 0.0
        per_round_eps = self.total_epsilon / self.rounds
        k = self.rounds
        term1 = math.sqrt(2 * k * math.log(1.0 / delta_prime)) * per_round_eps
        term2 = k * per_round_eps * (math.exp(per_round_eps) - 1)
        return term1 + term2


class DifferentialPrivacyEngine:
    """Applies differential privacy noise to evaluation scores.

    Supports the Gaussian and Laplace mechanisms with configurable
    privacy parameters and automatic sensitivity calibration.

    Example::

        dp = DifferentialPrivacyEngine(DPConfig(epsilon=1.0, delta=1e-5))

        # Add noise to a single score
        noisy_score = dp.add_noise(0.85)

        # Add noise to a vector of scores
        noisy_vector = dp.add_noise_vector([0.85, 0.92, 0.78])

        # Check privacy guarantee
        sigma = dp.compute_gaussian_sigma()
    """

    def __init__(self, config: DPConfig | None = None) -> None:
        self.config = config or DPConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self.accountant = PrivacyAccountant()

    def compute_gaussian_sigma(self) -> float:
        """Compute the standard deviation for the Gaussian mechanism.

        sigma = sensitivity * sqrt(2 * ln(1.25 / delta)) / epsilon

        Returns:
            Required noise standard deviation.
        """
        return (
            self.config.sensitivity
            * math.sqrt(2.0 * math.log(1.25 / self.config.delta))
            / self.config.epsilon
        )

    def compute_laplace_scale(self) -> float:
        """Compute the scale parameter for the Laplace mechanism.

        b = sensitivity / epsilon

        Returns:
            Required Laplace scale parameter.
        """
        return self.config.sensitivity / self.config.epsilon

    def _clip(self, value: float) -> float:
        """Clip a value to the configured range.

        Args:
            value: Input value.

        Returns:
            Clipped value.
        """
        return max(self.config.clip_low, min(self.config.clip_high, value))

    def add_noise(self, value: float, record: bool = True) -> float:
        """Add differential privacy noise to a single value.

        The value is first clipped to [clip_low, clip_high], then noise
        is added according to the configured mechanism.

        Args:
            value: The score to privatise.
            record: Whether to record the privacy expenditure.

        Returns:
            The noised (privatised) score.
        """
        clipped = self._clip(value)

        if self.config.mechanism == "gaussian":
            sigma = self.compute_gaussian_sigma()
            noise = self._rng.normal(0, sigma)
        elif self.config.mechanism == "laplace":
            scale = self.compute_laplace_scale()
            noise = self._rng.laplace(0, scale)
        else:
            raise ValueError(f"Unknown mechanism: {self.config.mechanism}")

        noisy = self._clip(clipped + noise)

        if record:
            self.accountant.record_round(self.config.epsilon, self.config.delta)

        return float(noisy)

    def add_noise_vector(
        self,
        values: Sequence[float],
        record: bool = True,
    ) -> list[float]:
        """Add DP noise to a vector of values.

        Each dimension receives independent noise calibrated for the
        per-coordinate sensitivity.

        Args:
            values: Sequence of scores.
            record: Whether to record privacy expenditure (once for the whole vector).

        Returns:
            List of noised scores.
        """
        clipped = [self._clip(v) for v in values]

        if self.config.mechanism == "gaussian":
            sigma = self.compute_gaussian_sigma()
            noise = self._rng.normal(0, sigma, size=len(clipped))
        elif self.config.mechanism == "laplace":
            scale = self.compute_laplace_scale()
            noise = self._rng.laplace(0, scale, size=len(clipped))
        else:
            raise ValueError(f"Unknown mechanism: {self.config.mechanism}")

        noisy = [self._clip(c + n) for c, n in zip(clipped, noise, strict=True)]

        if record:
            self.accountant.record_round(self.config.epsilon, self.config.delta)

        return [float(v) for v in noisy]

    def compute_privacy_guarantee(self, n_rounds: int) -> tuple[float, float]:
        """Compute the cumulative privacy guarantee after n rounds.

        Uses basic sequential composition.

        Args:
            n_rounds: Number of rounds.

        Returns:
            Tuple of (total_epsilon, total_delta).
        """
        return (
            n_rounds * self.config.epsilon,
            n_rounds * self.config.delta,
        )

    @staticmethod
    def estimate_sample_size(
        epsilon: float,
        delta: float,
        target_accuracy: float,
        sensitivity: float = 1.0,
    ) -> int:
        """Estimate the minimum number of participants for target accuracy.

        For the Gaussian mechanism with n participants, the noise per
        participant averages out, giving effective noise:
            sigma_eff = sigma / sqrt(n)

        We want sigma_eff <= target_accuracy, so:
            n >= (sigma / target_accuracy)^2

        Args:
            epsilon: Per-round epsilon.
            delta: Per-round delta.
            target_accuracy: Desired accuracy of the aggregate.
            sensitivity: Per-participant sensitivity.

        Returns:
            Minimum number of participants.
        """
        sigma = sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon
        n = math.ceil((sigma / target_accuracy) ** 2)
        return max(n, 2)

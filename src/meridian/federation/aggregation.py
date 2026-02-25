"""Secure aggregation via Shamir's Secret Sharing.

Implements the secure aggregation protocol inspired by:

    Bonawitz, K., Ivanov, V., Kreuter, B., et al. (2017).
    "Practical Secure Aggregation for Privacy-Preserving Machine Learning."
    CCS 2017. https://doi.org/10.1145/3133956.3133982

In this protocol, each participant splits their score into secret shares
distributed among all other participants.  The server can reconstruct the
*sum* of all participants' scores without learning any individual score.

We use Shamir's (t, n) threshold scheme over a large prime field:
- n = number of participants
- t = reconstruction threshold (minimum shares needed)
- Each participant's value is encoded as the constant term of a random
  polynomial of degree t-1 over GF(p).

The implementation operates over floating-point scores by first scaling
them to integers, performing the secret-sharing in integer arithmetic,
and then rescaling.
"""

from __future__ import annotations

import secrets
from typing import Sequence

import numpy as np
from pydantic import BaseModel, Field


class ShareConfig(BaseModel):
    """Configuration for the secret sharing scheme."""

    threshold: int = Field(
        default=3,
        ge=2,
        description="Minimum shares needed to reconstruct (t in (t,n) scheme).",
    )
    prime: int = Field(
        default=2**61 - 1,
        description="Prime modulus for the finite field. Must be large enough for score precision.",
    )
    scale_factor: int = Field(
        default=10**9,
        ge=1,
        description="Scaling factor for converting floats to integers.",
    )


class Share(BaseModel):
    """A single secret share."""

    participant_id: str
    share_index: int = Field(ge=1, description="x-coordinate (1-indexed).")
    value: int = Field(description="y-coordinate in the finite field.")


class SecureAggregator:
    """Performs secure aggregation via Shamir's Secret Sharing.

    Each participant calls :meth:`create_shares` to split their score.
    Shares are distributed to other participants.  The server collects
    one share per participant and calls :meth:`reconstruct_sum` to recover
    the aggregate without learning individual scores.

    Example::

        agg = SecureAggregator(ShareConfig(threshold=3))

        # Each participant creates shares for their score
        shares_a = agg.create_shares(0.85, n_shares=3, participant_id="a")
        shares_b = agg.create_shares(0.78, n_shares=3, participant_id="b")
        shares_c = agg.create_shares(0.92, n_shares=3, participant_id="c")

        # Collect shares at index 1 from each participant
        collected = [shares_a[0], shares_b[0], shares_c[0]]
        total = agg.reconstruct_sum(collected, n_participants=3)
        # total ~ 0.85 + 0.78 + 0.92 = 2.55
    """

    def __init__(self, config: ShareConfig | None = None) -> None:
        self.config = config or ShareConfig()

    def _mod(self, x: int) -> int:
        """Reduce x modulo the field prime."""
        return x % self.config.prime

    def _mod_inverse(self, a: int) -> int:
        """Compute the modular inverse of a (mod prime) using Fermat's little theorem.

        Since prime is prime, a^{-1} = a^{p-2} mod p.

        Args:
            a: The value to invert.

        Returns:
            a^{-1} mod prime.
        """
        return pow(a, self.config.prime - 2, self.config.prime)

    def _float_to_field(self, value: float) -> int:
        """Convert a floating-point score to a field element.

        Args:
            value: Score in [0, 1] (or any reasonable range).

        Returns:
            Scaled integer in the finite field.
        """
        return self._mod(int(round(value * self.config.scale_factor)))

    def _field_to_float(self, value: int) -> float:
        """Convert a field element back to a floating-point score.

        Handles wrap-around: values greater than prime/2 are treated as
        negative (for signed arithmetic).

        Args:
            value: Field element.

        Returns:
            Floating-point score.
        """
        if value > self.config.prime // 2:
            value -= self.config.prime
        return value / self.config.scale_factor

    def _evaluate_polynomial(self, coefficients: list[int], x: int) -> int:
        """Evaluate a polynomial at point x in the finite field.

        p(x) = c_0 + c_1*x + c_2*x^2 + ... + c_{t-1}*x^{t-1}  (mod prime)

        Uses Horner's method for efficient evaluation.

        Args:
            coefficients: List of coefficients [c_0, c_1, ..., c_{t-1}].
            x: The evaluation point.

        Returns:
            p(x) mod prime.
        """
        result = 0
        for coeff in reversed(coefficients):
            result = self._mod(result * x + coeff)
        return result

    def create_shares(
        self,
        value: float,
        n_shares: int,
        participant_id: str = "",
    ) -> list[Share]:
        """Create n secret shares for a value using Shamir's scheme.

        Constructs a random polynomial of degree (threshold - 1) with
        the secret as the constant term, then evaluates at points 1..n.

        Args:
            value: The score to share.
            n_shares: Number of shares to create (n in (t,n) scheme).
            participant_id: ID of the participant creating shares.

        Returns:
            List of ``n_shares`` Share objects.

        Raises:
            ValueError: If n_shares < threshold.
        """
        if n_shares < self.config.threshold:
            raise ValueError(
                f"Need at least {self.config.threshold} shares, got {n_shares}"
            )

        secret = self._float_to_field(value)

        # Random polynomial coefficients: [secret, r_1, r_2, ..., r_{t-1}]
        coefficients = [secret]
        for _ in range(self.config.threshold - 1):
            coefficients.append(secrets.randbelow(self.config.prime))

        shares: list[Share] = []
        for i in range(1, n_shares + 1):
            y = self._evaluate_polynomial(coefficients, i)
            shares.append(
                Share(
                    participant_id=participant_id,
                    share_index=i,
                    value=y,
                )
            )

        return shares

    def reconstruct_secret(self, shares: Sequence[Share]) -> float:
        """Reconstruct a single secret from its shares using Lagrange interpolation.

        Given t or more shares (x_i, y_i), reconstructs:

            secret = sum_i y_i * L_i(0)

        where L_i(0) = prod_{j != i} (0 - x_j) / (x_i - x_j)

        Args:
            shares: At least ``threshold`` shares.

        Returns:
            The reconstructed floating-point value.

        Raises:
            ValueError: If fewer than ``threshold`` shares provided.
        """
        if len(shares) < self.config.threshold:
            raise ValueError(
                f"Need at least {self.config.threshold} shares, got {len(shares)}"
            )

        # Use exactly threshold shares
        selected = list(shares[: self.config.threshold])
        xs = [s.share_index for s in selected]
        ys = [s.value for s in selected]

        secret = 0
        for i in range(len(xs)):
            # Compute Lagrange basis polynomial L_i(0)
            numerator = 1
            denominator = 1
            for j in range(len(xs)):
                if i != j:
                    numerator = self._mod(numerator * (0 - xs[j]))
                    denominator = self._mod(denominator * (xs[i] - xs[j]))

            lagrange = self._mod(numerator * self._mod_inverse(denominator))
            secret = self._mod(secret + ys[i] * lagrange)

        return self._field_to_float(secret)

    def reconstruct_sum(
        self,
        all_shares: Sequence[Sequence[Share]],
        n_participants: int,
    ) -> float:
        """Reconstruct the sum of secrets from collected shares.

        In the additive aggregation protocol, each participant creates
        shares and one share per participant is collected.  The sum of
        secrets equals the sum of reconstructed individual secrets.

        For efficiency, we can sum shares at the same index across
        participants and then reconstruct once.

        Args:
            all_shares: List of share-lists, one per participant.
            n_participants: Expected number of participants.

        Returns:
            Sum of all participants' original scores.
        """
        if len(all_shares) < self.config.threshold:
            raise ValueError(
                f"Need shares from at least {self.config.threshold} participants"
            )

        # Sum shares at corresponding indices
        max_shares = max(len(s) for s in all_shares)
        summed_shares: list[Share] = []

        for idx in range(min(self.config.threshold, max_shares)):
            summed_value = 0
            share_index = None
            for participant_shares in all_shares:
                if idx < len(participant_shares):
                    share = participant_shares[idx]
                    summed_value = self._mod(summed_value + share.value)
                    share_index = share.share_index

            if share_index is not None:
                summed_shares.append(
                    Share(
                        participant_id="aggregated",
                        share_index=share_index,
                        value=summed_value,
                    )
                )

        return self.reconstruct_secret(summed_shares)

    def verify_shares(self, shares: Sequence[Share], expected_value: float) -> bool:
        """Verify that shares correctly reconstruct to the expected value.

        Args:
            shares: The shares to verify.
            expected_value: Expected reconstructed value.

        Returns:
            True if reconstruction matches within floating-point tolerance.
        """
        reconstructed = self.reconstruct_secret(shares)
        return abs(reconstructed - expected_value) < 1e-6

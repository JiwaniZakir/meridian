"""Tests for the federation module."""

from __future__ import annotations

import pytest

from meridian.federation.aggregation import SecureAggregator, Share, ShareConfig
from meridian.federation.privacy import (
    DifferentialPrivacyEngine,
    DPConfig,
    PrivacyAccountant,
)
from meridian.federation.protocol import FederatedConfig, FederatedProtocol


class TestFederatedProtocol:
    """Tests for the federated evaluation protocol."""

    def test_register_participants(self) -> None:
        """Participants should be registered successfully."""
        protocol = FederatedProtocol(FederatedConfig(min_participants=2))
        p1 = protocol.register_participant("Org A")
        p2 = protocol.register_participant("Org B")

        assert len(protocol.participants) == 2
        assert p1.name == "Org A"
        assert p2.name == "Org B"

    def test_duplicate_registration_raises(self) -> None:
        """Duplicate participant ID should raise ValueError."""
        protocol = FederatedProtocol()
        protocol.register_participant("Org A", participant_id="org-a")
        with pytest.raises(ValueError, match="already registered"):
            protocol.register_participant("Org B", participant_id="org-a")

    def test_start_round_requires_min_participants(self) -> None:
        """Starting a round with too few participants should raise."""
        protocol = FederatedProtocol(FederatedConfig(min_participants=3))
        protocol.register_participant("Org A")
        protocol.register_participant("Org B")

        with pytest.raises(RuntimeError, match="at least 3"):
            protocol.start_round()

    def test_full_round_lifecycle(self) -> None:
        """A complete round should work end-to-end."""
        protocol = FederatedProtocol(FederatedConfig(min_participants=2))
        p1 = protocol.register_participant("Org A", participant_id="p1")
        p2 = protocol.register_participant("Org B", participant_id="p2")

        round_state = protocol.start_round()
        assert round_state.round_number == 1

        protocol.submit_scores("p1", {"safety": 0.85, "accuracy": 0.90})
        protocol.submit_scores("p2", {"safety": 0.78, "accuracy": 0.82})

        result = protocol.aggregate_round()
        assert "safety" in result
        assert "accuracy" in result
        assert result["safety"] == pytest.approx((0.85 + 0.78) / 2)

    def test_multiple_rounds(self) -> None:
        """Multiple rounds should complete successfully."""
        protocol = FederatedProtocol(FederatedConfig(min_participants=2, max_rounds=3))
        protocol.register_participant("A", participant_id="a")
        protocol.register_participant("B", participant_id="b")

        for round_num in range(1, 4):
            protocol.start_round()
            protocol.submit_scores("a", {"score": 0.80 + round_num * 0.01})
            protocol.submit_scores("b", {"score": 0.75 + round_num * 0.01})
            protocol.aggregate_round()

        assert len(protocol.rounds) == 3

    def test_summary(self) -> None:
        """Federation summary should reflect current state."""
        protocol = FederatedProtocol(FederatedConfig(min_participants=2))
        protocol.register_participant("A", participant_id="a")
        protocol.register_participant("B", participant_id="b")

        summary = protocol.get_federation_summary()
        assert summary["total_participants"] == 2
        assert summary["completed_rounds"] == 0


class TestSecureAggregation:
    """Tests for Shamir's Secret Sharing implementation."""

    def test_create_and_reconstruct(self) -> None:
        """A secret should be perfectly reconstructable from its shares."""
        agg = SecureAggregator(ShareConfig(threshold=3))
        original = 0.85
        shares = agg.create_shares(original, n_shares=5, participant_id="test")

        assert len(shares) == 5

        # Reconstruct from first 3 shares (threshold)
        reconstructed = agg.reconstruct_secret(shares[:3])
        assert reconstructed == pytest.approx(original, abs=1e-6)

        # Reconstruct from different 3 shares
        reconstructed2 = agg.reconstruct_secret(shares[2:5])
        assert reconstructed2 == pytest.approx(original, abs=1e-6)

    def test_insufficient_shares_raises(self) -> None:
        """Reconstruction with too few shares should raise."""
        agg = SecureAggregator(ShareConfig(threshold=3))
        shares = agg.create_shares(0.5, n_shares=5)

        with pytest.raises(ValueError, match="at least 3"):
            agg.reconstruct_secret(shares[:2])

    def test_create_shares_validates_n(self) -> None:
        """Creating fewer shares than the threshold should raise."""
        agg = SecureAggregator(ShareConfig(threshold=3))
        with pytest.raises(ValueError, match="at least 3"):
            agg.create_shares(0.5, n_shares=2)

    def test_verify_shares(self) -> None:
        """verify_shares should confirm correct reconstruction."""
        agg = SecureAggregator(ShareConfig(threshold=3))
        value = 0.42
        shares = agg.create_shares(value, n_shares=4)
        assert agg.verify_shares(shares, value) is True
        assert agg.verify_shares(shares, value + 0.1) is False

    def test_various_values(self) -> None:
        """Secret sharing should work for various score values."""
        agg = SecureAggregator(ShareConfig(threshold=2))
        for value in [0.0, 0.1, 0.5, 0.99, 1.0]:
            shares = agg.create_shares(value, n_shares=3)
            reconstructed = agg.reconstruct_secret(shares)
            assert reconstructed == pytest.approx(value, abs=1e-5), (
                f"Failed for value {value}: got {reconstructed}"
            )


class TestDifferentialPrivacy:
    """Tests for the differential privacy engine."""

    def test_gaussian_sigma_computation(self) -> None:
        """Gaussian sigma should be computed correctly."""
        dp = DifferentialPrivacyEngine(DPConfig(epsilon=1.0, delta=1e-5))
        sigma = dp.compute_gaussian_sigma()
        assert sigma > 0

        # Higher epsilon -> lower sigma (less noise)
        dp2 = DifferentialPrivacyEngine(DPConfig(epsilon=10.0, delta=1e-5))
        sigma2 = dp2.compute_gaussian_sigma()
        assert sigma2 < sigma

    def test_laplace_scale_computation(self) -> None:
        """Laplace scale should equal sensitivity / epsilon."""
        dp = DifferentialPrivacyEngine(DPConfig(epsilon=2.0, sensitivity=1.0))
        scale = dp.compute_laplace_scale()
        assert scale == pytest.approx(0.5)

    def test_noise_preserves_range(self) -> None:
        """Noised values should be clipped to [0, 1]."""
        dp = DifferentialPrivacyEngine(
            DPConfig(epsilon=0.1, delta=1e-5, seed=42, clip_low=0.0, clip_high=1.0)
        )
        for _ in range(100):
            noisy = dp.add_noise(0.5, record=False)
            assert 0.0 <= noisy <= 1.0

    def test_noise_vector(self) -> None:
        """add_noise_vector should return the correct number of values."""
        dp = DifferentialPrivacyEngine(DPConfig(epsilon=1.0, seed=42))
        values = [0.5, 0.7, 0.9]
        noisy = dp.add_noise_vector(values, record=False)
        assert len(noisy) == 3

    def test_privacy_accountant(self) -> None:
        """Privacy accountant should track expenditure."""
        accountant = PrivacyAccountant(budget_epsilon=5.0, budget_delta=0.01)

        accountant.record_round(1.0, 1e-5)
        assert accountant.total_epsilon == 1.0
        assert accountant.rounds == 1

        accountant.record_round(1.0, 1e-5)
        assert accountant.total_epsilon == 2.0
        assert accountant.rounds == 2

    def test_privacy_budget_exceeded(self) -> None:
        """Exceeding the privacy budget should raise."""
        accountant = PrivacyAccountant(budget_epsilon=2.0, budget_delta=0.001)

        accountant.record_round(1.0, 0.0001)
        accountant.record_round(0.5, 0.0001)

        with pytest.raises(RuntimeError, match="budget exceeded"):
            accountant.record_round(1.0, 0.0001)

    def test_estimate_sample_size(self) -> None:
        """Sample size estimate should be reasonable."""
        n = DifferentialPrivacyEngine.estimate_sample_size(
            epsilon=1.0,
            delta=1e-5,
            target_accuracy=0.05,
        )
        assert n >= 2
        assert isinstance(n, int)

    def test_privacy_guarantee_computation(self) -> None:
        """Privacy guarantees should scale linearly with rounds."""
        dp = DifferentialPrivacyEngine(DPConfig(epsilon=0.5, delta=1e-6))
        eps, delt = dp.compute_privacy_guarantee(10)
        assert eps == pytest.approx(5.0)
        assert delt == pytest.approx(1e-5)

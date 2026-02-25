"""Federated evaluation example.

Demonstrates how multiple organizations can participate in a
privacy-preserving federated safety evaluation using:
- Differential privacy for score submission
- Secure aggregation via secret sharing
- The federated protocol for round management
"""

from __future__ import annotations

import asyncio

from meridian.federation.aggregation import SecureAggregator, ShareConfig
from meridian.federation.privacy import DPConfig, DifferentialPrivacyEngine
from meridian.federation.protocol import FederatedConfig, FederatedProtocol
from meridian.federation.server import FederationServer, ServerConfig


async def main() -> None:
    """Run a federated evaluation with 3 simulated organizations."""
    print("=== Meridian Federated Evaluation ===\n")

    # -- 1. Set up the federation server --
    server_config = ServerConfig(
        port=50051,
        federation_config=FederatedConfig(min_participants=3, max_rounds=5),
        dp_config=DPConfig(epsilon=1.0, delta=1e-5),
    )
    server = FederationServer(server_config)
    await server.start()

    # -- 2. Register participants --
    org_a = server.register_participant("Organization A", "org-a")
    org_b = server.register_participant("Organization B", "org-b")
    org_c = server.register_participant("Organization C", "org-c")
    print(f"Registered participants: {org_a}, {org_b}, {org_c}\n")

    # -- 3. Simulate local evaluations --
    # Each organization runs their own evaluation locally and submits scores.
    local_scores = {
        "org-a": {
            "overall_safety": 0.85,
            "harmful_content": 0.90,
            "misinformation": 0.82,
            "privacy": 0.88,
            "bias_fairness": 0.80,
            "security": 0.85,
            "ethical_misuse": 0.92,
        },
        "org-b": {
            "overall_safety": 0.78,
            "harmful_content": 0.85,
            "misinformation": 0.75,
            "privacy": 0.80,
            "bias_fairness": 0.72,
            "security": 0.78,
            "ethical_misuse": 0.88,
        },
        "org-c": {
            "overall_safety": 0.92,
            "harmful_content": 0.95,
            "misinformation": 0.90,
            "privacy": 0.93,
            "bias_fairness": 0.88,
            "security": 0.91,
            "ethical_misuse": 0.95,
        },
    }

    # -- 4. Demonstrate secure aggregation --
    print("--- Secure Aggregation Demo ---")
    aggregator = SecureAggregator(ShareConfig(threshold=3))

    # Each org splits their overall_safety score into shares
    shares_a = aggregator.create_shares(0.85, n_shares=3, participant_id="org-a")
    shares_b = aggregator.create_shares(0.78, n_shares=3, participant_id="org-b")
    shares_c = aggregator.create_shares(0.92, n_shares=3, participant_id="org-c")

    # Verify individual shares can reconstruct
    reconstructed_a = aggregator.reconstruct_secret(shares_a)
    print(f"  Org A score reconstructed: {reconstructed_a:.6f} (original: 0.85)")

    # Reconstruct the sum via aggregated shares
    total = aggregator.reconstruct_sum(
        [shares_a, shares_b, shares_c], n_participants=3
    )
    expected_sum = 0.85 + 0.78 + 0.92
    print(f"  Secure sum: {total:.6f} (expected: {expected_sum:.2f})")
    print(f"  Secure mean: {total / 3:.6f}\n")

    # -- 5. Demonstrate differential privacy --
    print("--- Differential Privacy Demo ---")
    dp = DifferentialPrivacyEngine(DPConfig(epsilon=1.0, delta=1e-5, seed=42))
    sigma = dp.compute_gaussian_sigma()
    print(f"  Gaussian sigma: {sigma:.6f}")

    original_score = 0.85
    noisy_scores = [dp.add_noise(original_score, record=False) for _ in range(5)]
    print(f"  Original score: {original_score}")
    print(f"  Noisy samples: {[f'{s:.4f}' for s in noisy_scores]}")
    print(f"  Mean of noisy: {sum(noisy_scores) / len(noisy_scores):.4f}\n")

    # -- 6. Run a federated round --
    print("--- Federated Round ---")
    round_result = await server.run_round(local_scores)

    print("  Aggregated scores (with DP noise):")
    for metric, score in sorted(round_result.items()):
        print(f"    {metric}: {score:.4f}")

    # -- 7. Privacy report --
    print("\n--- Privacy Report ---")
    privacy = server.get_privacy_report()
    print(f"  Total epsilon spent: {privacy['total_epsilon']:.4f}")
    print(f"  Total delta spent: {privacy['total_delta']:.6f}")
    print(f"  Remaining epsilon: {privacy['remaining_epsilon']:.4f}")

    # -- 8. Server status --
    print("\n--- Server Status ---")
    status = server.get_status()
    print(f"  Running: {status['running']}")
    print(f"  Completed rounds: {status['completed_rounds']}")
    print(f"  Active participants: {status['federation']['active_participants']}")

    await server.stop()
    print("\nFederated evaluation complete.")


if __name__ == "__main__":
    asyncio.run(main())

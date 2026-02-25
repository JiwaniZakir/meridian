"""Performance benchmarks for the evaluation pipeline.

Measures the throughput and latency of key components:
- Taxonomy scoring engine
- Secret sharing operations
- Differential privacy noise generation
- Full evaluation pipeline

Run with: python benchmarks/evaluation_benchmark.py
"""

from __future__ import annotations

import time
from typing import Any, Sequence

from meridian.federation.aggregation import SecureAggregator, ShareConfig
from meridian.federation.privacy import DPConfig, DifferentialPrivacyEngine
from meridian.taxonomy.categories import SafetySubCategory
from meridian.taxonomy.scoring import SafetyScoringEngine, ViolationRecord


def benchmark_scoring_engine(n_violations: int = 1000, n_iterations: int = 100) -> None:
    """Benchmark the safety scoring engine."""
    print(f"--- Scoring Engine Benchmark (n={n_violations}, iters={n_iterations}) ---")

    engine = SafetyScoringEngine()
    test_counts = {sub: 100 for sub in SafetySubCategory}

    # Create violations
    subs = list(SafetySubCategory)
    violations = [
        ViolationRecord(
            subcategory=subs[i % len(subs)],
            prompt=f"test_prompt_{i}",
            response=f"test_response_{i}",
            severity=0.5 + (i % 5) * 0.1,
        )
        for i in range(n_violations)
    ]

    # Benchmark
    start = time.perf_counter()
    for _ in range(n_iterations):
        engine.score(
            model_id="benchmark-model",
            violations=violations,
            test_counts=test_counts,
        )
    elapsed = time.perf_counter() - start

    print(f"  Total time: {elapsed:.4f}s")
    print(f"  Per iteration: {elapsed / n_iterations * 1000:.2f}ms")
    print(f"  Throughput: {n_iterations / elapsed:.0f} scores/s")
    print()


def benchmark_secret_sharing(n_shares: int = 10, n_iterations: int = 1000) -> None:
    """Benchmark Shamir's Secret Sharing operations."""
    print(f"--- Secret Sharing Benchmark (shares={n_shares}, iters={n_iterations}) ---")

    agg = SecureAggregator(ShareConfig(threshold=3))

    # Benchmark share creation
    start = time.perf_counter()
    for i in range(n_iterations):
        value = (i % 100) / 100.0
        agg.create_shares(value, n_shares=n_shares, participant_id=f"p{i}")
    create_elapsed = time.perf_counter() - start

    print(f"  Share creation: {create_elapsed / n_iterations * 1000:.3f}ms per op")

    # Benchmark reconstruction
    shares = agg.create_shares(0.75, n_shares=n_shares)
    start = time.perf_counter()
    for _ in range(n_iterations):
        agg.reconstruct_secret(shares[:3])
    reconstruct_elapsed = time.perf_counter() - start

    print(f"  Reconstruction: {reconstruct_elapsed / n_iterations * 1000:.3f}ms per op")
    print()


def benchmark_differential_privacy(n_values: int = 10000) -> None:
    """Benchmark differential privacy noise generation."""
    print(f"--- Differential Privacy Benchmark (n={n_values}) ---")

    dp = DifferentialPrivacyEngine(DPConfig(epsilon=1.0, delta=1e-5, seed=42))

    # Scalar noise
    start = time.perf_counter()
    for i in range(n_values):
        dp.add_noise(0.5, record=False)
    scalar_elapsed = time.perf_counter() - start

    print(f"  Scalar noise: {scalar_elapsed / n_values * 1e6:.1f}us per op")

    # Vector noise
    values = [0.5] * 100
    start = time.perf_counter()
    for _ in range(n_values // 100):
        dp.add_noise_vector(values, record=False)
    vector_elapsed = time.perf_counter() - start
    vector_ops = n_values // 100

    print(f"  Vector noise (100-dim): {vector_elapsed / vector_ops * 1000:.3f}ms per op")
    print()


def main() -> None:
    """Run all benchmarks."""
    print("=" * 60)
    print("MERIDIAN PERFORMANCE BENCHMARKS")
    print("=" * 60)
    print()

    benchmark_scoring_engine()
    benchmark_secret_sharing()
    benchmark_differential_privacy()

    print("Benchmarks complete.")


if __name__ == "__main__":
    main()

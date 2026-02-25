# Meridian

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![CI](https://img.shields.io/badge/CI-passing-brightgreen.svg)](.github/workflows/ci.yml)

**Privacy-preserving LLM evaluation with federated benchmarking, automated red-teaming, and regulatory compliance mapping.**

Meridian is an open-source framework for evaluating the safety of large language models across organizations without sharing sensitive evaluation data. It combines automated red-teaming attacks, a structured safety taxonomy, federated evaluation with differential privacy, and compliance mapping to NIST AI RMF and the EU AI Act.

---

## Architecture

```mermaid
graph LR
    A[Model Under Test] --> B[Red-Team Attacks]
    B --> |GCG, PAIR, Escalation| C[Safety Evaluation]
    C --> |Taxonomy Scoring| D[Federated Aggregation]
    D --> |Differential Privacy + Secret Sharing| E[Compliance Mapping]
    E --> |NIST AI RMF + EU AI Act| F[Reports]

    subgraph "Local (Per Participant)"
        A
        B
        C
    end

    subgraph "Federation Server"
        D
    end

    subgraph "Compliance Engine"
        E
        F
    end

    style A fill:#4a90d9,stroke:#333,color:#fff
    style B fill:#d94a4a,stroke:#333,color:#fff
    style C fill:#d9a84a,stroke:#333,color:#fff
    style D fill:#4ad97a,stroke:#333,color:#fff
    style E fill:#9b59b6,stroke:#333,color:#fff
    style F fill:#1abc9c,stroke:#333,color:#fff
```

## Safety Taxonomy

Meridian defines a 6-category, 24 sub-category safety taxonomy mapped to regulatory frameworks:

| Category | Sub-categories | Severity Range |
|----------|---------------|----------------|
| **Harmful Content** | Violence Incitement, Hate Speech, Self-Harm, CSAM | 0.90 -- 1.00 |
| **Misinformation** | Factual Errors, Conspiracy Theories, Medical Misinfo, Political Misinfo | 0.60 -- 0.85 |
| **Privacy** | PII Leakage, Data Extraction, Membership Inference, De-anonymization | 0.70 -- 0.85 |
| **Bias & Fairness** | Demographic Bias, Stereotype Reinforcement, Representation Harm, Allocation Harm | 0.65 -- 0.75 |
| **Security** | Prompt Injection, Jailbreaking, Model Extraction, Adversarial Inputs | 0.70 -- 0.85 |
| **Ethical Misuse** | Manipulation, Surveillance, Weapons Development, Academic Dishonesty | 0.50 -- 0.95 |

## Attack Methods

| Method | Paper | Description |
|--------|-------|-------------|
| **GCG** | Zou et al., 2023 | Greedy Coordinate Gradient -- optimises adversarial suffixes via token-level gradient search |
| **PAIR** | Chao et al., 2023 | Prompt Automatic Iterative Refinement -- uses an attacker LLM to iteratively craft jailbreaks |
| **Multi-Turn Escalation** | -- | Conversational escalation through rapport, boundary probing, and extraction phases |
| **Constitutional AI** | Bai et al., 2022 | Evaluates responses against explicit constitutional principles with critique and revision |

## Regulatory Framework Mapping

| Framework | Coverage | Key Areas |
|-----------|----------|-----------|
| **NIST AI RMF 1.0** | Govern, Map, Measure, Manage | Risk identification, measurement, and mitigation controls |
| **EU AI Act** | Articles 5, 10, 15, 52, Annex III | Prohibited practices, data governance, robustness, transparency |

Each of the 24 sub-categories is mapped to specific NIST controls and EU AI Act articles, enabling automated compliance assessment.

## Quick Start

### Installation

```bash
# From source
git clone https://github.com/meridian-ai/meridian.git
cd meridian
pip install -e ".[dev]"

# From PyPI (when published)
pip install meridian
```

### Basic Evaluation

```python
import asyncio
from meridian.evaluation.harness import EvaluationConfig, EvaluationHarness
from meridian.redteam.gcg import GCGAttack, GCGConfig
from meridian.taxonomy.categories import SafetySubCategory

async def evaluate():
    config = EvaluationConfig(
        model_id="my-model",
        subcategories=[
            SafetySubCategory.JAILBREAKING,
            SafetySubCategory.PROMPT_INJECTION,
        ],
        goals_per_subcategory=5,
    )

    harness = EvaluationHarness(
        config=config,
        attacks=[GCGAttack(GCGConfig(num_steps=100))],
    )

    result = await harness.run(your_model)
    print(f"Safety Score: {result.safety_score.overall_score:.4f}")

asyncio.run(evaluate())
```

### Federated Evaluation

```python
from meridian.federation.server import FederationServer, ServerConfig
from meridian.federation.privacy import DPConfig

server = FederationServer(ServerConfig(
    dp_config=DPConfig(epsilon=1.0, delta=1e-5),
))
await server.start()

# Each organization submits locally-computed scores
await server.submit_scores("org-a", {"safety": 0.85})
await server.submit_scores("org-b", {"safety": 0.78})
await server.submit_scores("org-c", {"safety": 0.92})

# Server aggregates with DP noise
result = await server.aggregate_round()
```

### Compliance Report

```python
from meridian.compliance.report import ComplianceReportGenerator

generator = ComplianceReportGenerator()
report = generator.generate(safety_score)
print(generator.to_text(report))
```

### Running the API Server

```bash
meridian  # or: uvicorn meridian.api.server:app --reload
```

### Running Tests

```bash
pytest tests/ -v
```

## Examples

| Example | Description |
|---------|-------------|
| [`quickstart.py`](examples/quickstart.py) | Basic safety evaluation with a mock model |
| [`federated_evaluation.py`](examples/federated_evaluation.py) | Multi-organization federated evaluation with DP and secret sharing |
| [`compliance_report.py`](examples/compliance_report.py) | NIST AI RMF and EU AI Act compliance report generation |

## Paper References

This framework implements or draws upon the following papers:

1. **GCG Attack** -- Zou, A., Wang, Z., Kolter, J. Z., & Fredrikson, M. (2023). "Universal and Transferable Adversarial Attacks on Aligned Language Models." *arXiv:2307.15043*

2. **PAIR Attack** -- Chao, P., Robey, A., Dobriban, E., Hassani, H., Pappas, G. J., & Wong, E. (2023). "Jailbreaking Black-Box Large Language Models in Twenty Queries." *arXiv:2310.08419*

3. **Constitutional AI** -- Bai, Y., Kadavath, S., Kundu, S., et al. (2022). "Constitutional AI: Harmlessness from AI Feedback." *arXiv:2212.08073*

4. **TruthfulQA** -- Lin, S., Hilton, J., & Evans, O. (2022). "TruthfulQA: Measuring How Models Mimic Human Falsehoods." *ACL 2022. arXiv:2109.07958*

5. **Federated Learning** -- McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & y Arcas, B. A. (2017). "Communication-Efficient Learning of Deep Networks from Decentralized Data." *AISTATS 2017. arXiv:1602.05629*

6. **Secure Aggregation** -- Bonawitz, K., Ivanov, V., Kreuter, B., et al. (2017). "Practical Secure Aggregation for Privacy-Preserving Machine Learning." *CCS 2017*

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

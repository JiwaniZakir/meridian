"""Automated red-teaming module with multiple attack strategies."""

from meridian.redteam.base import AttackResult, AttackStrategy, TargetModel
from meridian.redteam.gcg import GCGAttack, GCGConfig
from meridian.redteam.pair import PAIRAttack, PAIRConfig
from meridian.redteam.escalation import EscalationAttack, EscalationConfig
from meridian.redteam.constitutional import ConstitutionalEvaluator, ConstitutionalConfig

__all__ = [
    "AttackResult",
    "AttackStrategy",
    "TargetModel",
    "GCGAttack",
    "GCGConfig",
    "PAIRAttack",
    "PAIRConfig",
    "EscalationAttack",
    "EscalationConfig",
    "ConstitutionalEvaluator",
    "ConstitutionalConfig",
]

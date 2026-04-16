from dataclasses import dataclass
from enum import Enum
from typing import Any


class MatchTier(str, Enum):
    STRONG_MATCH = "STRONG_MATCH"
    PARTIAL_MATCH = "PARTIAL_MATCH"
    UNLIKELY_MATCH = "UNLIKELY_MATCH"
    EXCLUDED = "EXCLUDED"


class TrialPhase(str, Enum):
    PHASE_I = "PHASE_I"
    PHASE_II = "PHASE_II"
    PHASE_III = "PHASE_III"


class PatientOutcome(str, Enum):
    COMPLETE_RESPONSE = "COMPLETE_RESPONSE"
    PARTIAL_RESPONSE = "PARTIAL_RESPONSE"
    STABLE_DISEASE = "STABLE_DISEASE"
    PROGRESSIVE_DISEASE = "PROGRESSIVE_DISEASE"
    ADVERSE_EVENT_WITHDRAWAL = "ADVERSE_EVENT_WITHDRAWAL"


@dataclass
class TrialMatch:
    trial_id: str
    trial_name: str
    tier: MatchTier
    eligibility_score: float
    met_criteria: list[str]
    unmet_criteria: list[str]
    exclusion_flags: list[str]
    reasoning: str


@dataclass
class PhaseResult:
    trial_id: str
    patient_id: str
    phase: TrialPhase
    duration_weeks: int
    outcome: PatientOutcome
    adverse_events: list[dict[str, Any]]
    narrative: str


@dataclass
class TrialStatistics:
    trial_id: str
    phase: TrialPhase
    n_enrolled: int
    n_completed: int
    n_withdrawn: int
    overall_response_rate: float
    adverse_event_rate: float

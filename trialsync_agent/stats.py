from statistics import mean

from trialsync_agent.models import PhaseResult, PatientOutcome, TrialPhase, TrialStatistics


def compute_phase_statistics(trial_id: str, phase: TrialPhase, results: list[PhaseResult]) -> TrialStatistics:
    if not results:
        return TrialStatistics(
            trial_id=trial_id,
            phase=phase,
            n_enrolled=0,
            n_completed=0,
            n_withdrawn=0,
            overall_response_rate=0.0,
            adverse_event_rate=0.0,
        )

    n_enrolled = len(results)
    n_withdrawn = sum(1 for r in results if r.outcome == PatientOutcome.ADVERSE_EVENT_WITHDRAWAL)
    n_completed = n_enrolled - n_withdrawn
    responders = sum(
        1
        for r in results
        if r.outcome in {PatientOutcome.COMPLETE_RESPONSE, PatientOutcome.PARTIAL_RESPONSE}
    )
    adverse_rates = [len(r.adverse_events) > 0 for r in results]

    return TrialStatistics(
        trial_id=trial_id,
        phase=phase,
        n_enrolled=n_enrolled,
        n_completed=n_completed,
        n_withdrawn=n_withdrawn,
        overall_response_rate=round(responders / n_enrolled, 4),
        adverse_event_rate=round(mean(1.0 if x else 0.0 for x in adverse_rates), 4),
    )

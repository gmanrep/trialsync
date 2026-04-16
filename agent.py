import os
from pathlib import Path

from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent
from dotenv import load_dotenv


def _load_env_candidates() -> None:
    here = Path(__file__).resolve().parent
    workspace_root = here.parents[3]
    candidates = [
        here / ".env",
        workspace_root / ".env",
    ]
    for env_path in candidates:
        if env_path.exists():
            load_dotenv(env_path, override=False)


_load_env_candidates()

from trialsync_agent.prompts import (
    ACTIVE_TRIAL_SEARCH_AGENT_PROMPT,
    HISTORICAL_RESEARCH_AGENT_PROMPT,
    MATCH_SCORE_AGENT_PROMPT,
    PATIENT_EXTRACT_AGENT_PROMPT,
    REGISTRY_AGENT_PROMPT,
    STATS_ENGINE_AGENT_PROMPT,
    SUBMISSION_AGENT_PROMPT,
    TRIAL_EXTRACT_AGENT_PROMPT,
    TRIAL_SIM_AGENT_PROMPT,
    TRIALSYNC_ORCHESTRATOR_PROMPT,
)
from trialsync_agent.tools import (
    active_trial_search_tool,
    historical_research_tool,
    match_score_tool,
    patient_extract_tool,
    public_health_lookup,
    registry_tool,
    run_trialsync_batch,
    run_trialsync_for_patient,
    run_trialsync_sop_batch,
    run_trialsync_sop_for_patient,
    stats_engine_tool,
    submission_tool,
    think_tool,
    trial_extract_tool,
    trial_sim_tool,
    validate_patient_input,
    validate_trialsync_request,
    web_search_active_trials,
)

model_name = os.getenv("TRIALSYNC_MODEL", "openai:gpt-4.1")

model = init_chat_model(
    model=model_name,
    temperature=0.0,
)

patient_extract_agent = {
    "name": "patient-extract-agent",
    "description": "Extracts patient context from mixed CSV/PDF Box files.",
    "system_prompt": PATIENT_EXTRACT_AGENT_PROMPT,
    "tools": [patient_extract_tool, think_tool],
}

trial_extract_agent = {
    "name": "trial-extract-agent",
    "description": "Extracts trial protocol and policy context for matching.",
    "system_prompt": TRIAL_EXTRACT_AGENT_PROMPT,
    "tools": [trial_extract_tool, think_tool],
}

historical_research_agent = {
    "name": "historical-research-agent",
    "description": "Builds historical evidence context for trial decisions.",
    "system_prompt": HISTORICAL_RESEARCH_AGENT_PROMPT,
    "tools": [historical_research_tool, public_health_lookup, think_tool],
}

active_trial_search_agent = {
    "name": "active-trial-search-agent",
    "description": "Finds active/recruiting trial candidates.",
    "system_prompt": ACTIVE_TRIAL_SEARCH_AGENT_PROMPT,
    "tools": [active_trial_search_tool, web_search_active_trials, think_tool],
}

match_score_agent = {
    "name": "match-score-agent",
    "description": "Scores eligibility and tier assignment.",
    "system_prompt": MATCH_SCORE_AGENT_PROMPT,
    "tools": [match_score_tool, think_tool],
}

trial_sim_agent = {
    "name": "trial-sim-agent",
    "description": "Simulates outcomes across trial phases.",
    "system_prompt": TRIAL_SIM_AGENT_PROMPT,
    "tools": [trial_sim_tool, think_tool],
}

stats_engine_agent = {
    "name": "stats-engine-agent",
    "description": "Computes trial statistics from simulated outcomes.",
    "system_prompt": STATS_ENGINE_AGENT_PROMPT,
    "tools": [stats_engine_tool, think_tool],
}

registry_agent = {
    "name": "registry-agent",
    "description": "Generates registry and patient outcome updates.",
    "system_prompt": REGISTRY_AGENT_PROMPT,
    "tools": [registry_tool, think_tool],
}

submission_agent = {
    "name": "submission-agent",
    "description": "Generates regulatory submission output.",
    "system_prompt": SUBMISSION_AGENT_PROMPT,
    "tools": [submission_tool, think_tool],
}

agent = create_deep_agent(
    model=model,
    tools=[
        run_trialsync_sop_for_patient,
        run_trialsync_sop_batch,
        validate_patient_input,
        validate_trialsync_request,
        think_tool,
    ],
    subagents=[
        patient_extract_agent,
        trial_extract_agent,
        historical_research_agent,
        active_trial_search_agent,
        match_score_agent,
        trial_sim_agent,
        stats_engine_agent,
        registry_agent,
        submission_agent,
    ],
    system_prompt=TRIALSYNC_ORCHESTRATOR_PROMPT,
)

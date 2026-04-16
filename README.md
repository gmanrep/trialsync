# TrialSync DeepAgents Example

Headless autonomous clinical trial enrollment demo built on DeepAgents, aligned to the CAS workflow.

For a value-focused overview with a more visual narrative, see README_GLOW.md.

## What this example does

- Runs matching for each patient and generates match reports.
- Produces enrollment decisions (enroll vs do-not-enroll) only.
- Uses rare-disease ground truth datasets for patients, policies, and trials.
- Supports mixed Box input files (CSV and PDF).
- Writes generated artifacts locally for manual review.

## Storage and RAG recommendation

This example uses Box because it is quick to stand up and offers a free trial,
which makes it a practical starting point for demos and early validation.

For production deployments, consider moving to a more robust and user-friendly
RAG stack with stronger indexing controls, retrieval tuning, and operational
observability that matches your team's scale and reliability needs.

## Setup

1. Change directory:

```bash
cd examples/trialsync
```

2. Install dependencies:

```bash
uv sync
```

3. Configure environment:

```bash
cp .env.example .env
```

Fill in Box CCG + OpenAI keys in .env.

Model configuration:
- Default model is `openai:gpt-4.1`
- Override with `TRIALSYNC_MODEL` in `.env`

4. Ensure Box folder skeleton exists:

- Clinical_Trials/
- Clinical_Trials/Patients/
- Clinical_Trials/Trials/
- Clinical_Trials/Policies/
- Clinical_Trials/Registry/

This example resolves folder IDs from Box at runtime. If an agents_memories/trialsync_box_connection.json report exists, it will use those bootstrap IDs first.

Optional one-command bootstrap for this example:

```bash
uv run bootstrap_trialsync_box.py
```

Bootstrap plus sample CSV seeds:

```bash
uv run bootstrap_trialsync_box.py --seed-samples
```

Ground truth datasets used for seeded demo data:
- ground_truth/patients_intake_ground_truth.csv
- ground_truth/trials_catalog_ground_truth.csv
- ground_truth/matching_policy_ground_truth.csv
- ground_truth/enrollment_truth_ground_truth.csv

Required patient input CSV files in each Box patient folder (same names):
- patient_data.csv
- rare_disease_profile.csv
- eligibility_labs.csv
- prior_therapy_timeline.csv
- contraindications_flags.csv

Alternative consolidated input mode (also supported):
- Place one per-patient bundle CSV named `<Patient_Folder_Name>.csv` in `Clinical_Trials/consolidated/`
- Place `global.csv` in `Clinical_Trials/global/` (or `Clinical_Trials/consolidated/`)
- Per-patient bundle rows must include `source_csv` values matching:
	`patient_data.csv`, `rare_disease_profile.csv`, `eligibility_labs.csv`,
	`prior_therapy_timeline.csv`, `contraindications_flags.csv`

Primary demo consolidated mode:
- Place `patients_all.csv` in `Clinical_Trials/consolidated/`
- Place `global.csv` in `Clinical_Trials/global/` (or `Clinical_Trials/consolidated/`)
- SOP reads both via Box API and reconstructs per-patient inputs from `patients_all.csv`

## Run

```bash
uv run demo_trial.py
```

Custom patient list:

```bash
uv run demo_trial.py --patients "Maria Santos,James Park,Aisha Okafor"
```

Run output includes an execution trace with phase transitions and local-write events.

Per patient run, TrialSync writes:
- pipeline_complete.csv
- audit_artifacts.csv
- execution_trace.csv

Batch run output writes:
- agents_memories/batch_runs/batch_summary.csv

## Produced artifacts

Patient local run folder:
- match_report.csv
- trial_enrollment_record.csv
- run_<run_id>.csv

## Stakeholder Dry Run

```bash
uv run bootstrap_trialsync_box.py --seed-samples
uv run demo_trial.py --patients "Maria Santos,James Park,Aisha Okafor"
```

Checklist:
- Patient local folder has match_report.csv and trial_enrollment_record.csv
- Patient local folder has pipeline_complete.csv, execution_trace.csv, and audit_artifacts.csv
- batch_runs/batch_summary.csv exists for multi-patient runs

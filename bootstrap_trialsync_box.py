import argparse
import json
import csv
from pathlib import Path

from dotenv import load_dotenv
from box_ai_agents_toolkit import get_ccg_client
from box_sdk_gen import BoxClient, CreateFolderParent, UploadFileAttributes, UploadFileAttributesParentField


def load_env_candidates() -> None:
    here = Path(__file__).resolve().parent
    workspace_root = here.parents[3]
    candidates = [
        here / ".env",
        workspace_root / ".env",
    ]
    for env_path in candidates:
        if env_path.exists():
            load_dotenv(env_path, override=False)


def ensure_folder(client: BoxClient, name: str, parent_id: str) -> str:
    try:
        folder = client.folders.create_folder(name=name, parent=CreateFolderParent(id=parent_id))
        return folder.id
    except Exception as exc:
        message = str(exc)
        if "item_name_in_use" not in message:
            raise
        # Fall back to listing and locating the existing folder.
        items = client.folders.get_folder_items(folder_id=parent_id).entries
        for item in items:
            if getattr(item, "type", "") == "folder" and getattr(item, "name", "") == name:
                return item.id
        raise


def upload_text_csv(client: BoxClient, folder_id: str, filename: str, content: str) -> str:
    local_path = Path("./agents_memories") / filename
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(content, encoding="utf-8")

    attributes = UploadFileAttributes(
        name=filename,
        parent=UploadFileAttributesParentField(id=folder_id),
    )
    with open(local_path, "rb") as fh:
        uploaded = client.uploads.upload_file(attributes=attributes, file=fh)
    if not uploaded.entries:
        raise RuntimeError(f"Upload failed for {filename}")
    return uploaded.entries[0].id


def _ground_truth_root() -> Path:
    return Path(__file__).resolve().parent / "ground_truth"


def _read_csv_rows(filename: str) -> list[dict[str, str]]:
    path = _ground_truth_root() / filename
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def bootstrap(seed_samples: bool) -> dict[str, str]:
    load_env_candidates()
    client = get_ccg_client()

    root_id = ensure_folder(client, "Clinical_Trials", "0")
    patients_id = ensure_folder(client, "Patients", root_id)
    trials_id = ensure_folder(client, "Trials", root_id)
    policies_id = ensure_folder(client, "Policies", root_id)
    registry_id = ensure_folder(client, "Registry", root_id)

    patient_rows = _read_csv_rows("patients_intake_ground_truth.csv")
    trial_rows = _read_csv_rows("trials_catalog_ground_truth.csv")
    policy_rows = _read_csv_rows("matching_policy_ground_truth.csv")

    patient_folders: dict[str, str] = {}
    for row in patient_rows:
        patient_name = str(row.get("patient_name", "")).strip()
        if not patient_name:
            continue
        patient_folders[patient_name] = ensure_folder(client, patient_name.replace(" ", "_"), patients_id)

    trial_folders: dict[str, str] = {}
    for row in trial_rows:
        trial_id = str(row.get("trial_id", "")).strip()
        if not trial_id:
            continue
        trial_folders[trial_id] = ensure_folder(client, trial_id, trials_id)

    if seed_samples:
        for row in patient_rows:
            patient_name = str(row.get("patient_name", "")).strip()
            if not patient_name or patient_name not in patient_folders:
                continue
            content = (
                "patient_name,primary_diagnosis,ecog_score,biomarkers,comorbidities\n"
                + f"{patient_name},{row.get('primary_diagnosis','')},{row.get('ecog_score','')},{row.get('biomarkers','')},{row.get('comorbidities','')}\n"
            )
            upload_text_csv(client, patient_folders[patient_name], "patient_data.csv", content)

        for row in trial_rows:
            trial_id = str(row.get("trial_id", "")).strip()
            if not trial_id or trial_id not in trial_folders:
                continue
            content = (
                "trial_id,trial_name,phase,condition,status,biomarker_hint\n"
                + f"{trial_id},{row.get('trial_name','')},{row.get('phase','')},{row.get('condition','')},{row.get('status','')},{row.get('biomarker_hint','')}\n"
            )
            upload_text_csv(client, trial_folders[trial_id], "protocol.csv", content)

        if policy_rows:
            lines = ["tier,min_score,enrollment_decision,notes\n"]
            for row in policy_rows:
                lines.append(
                    f"{row.get('tier','')},{row.get('min_score','')},{row.get('enrollment_decision','')},{row.get('notes','')}\n"
                )
            upload_text_csv(client, policies_id, "matching_policy.csv", "".join(lines))

        if trial_rows:
            lines = ["trial_id,current_enrollment,target_enrollment\n"]
            for row in trial_rows:
                lines.append(f"{row.get('trial_id','')},0,50\n")
            upload_text_csv(client, registry_id, "trial_demographics.csv", "".join(lines))

    cache = {
        "Clinical_Trials": root_id,
        "Clinical_Trials/Patients": patients_id,
        "Clinical_Trials/Trials": trials_id,
        "Clinical_Trials/Policies": policies_id,
        "Clinical_Trials/Registry": registry_id,
    }
    out = Path("./agents_memories/trialsync_box_connection.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"bootstrap_folders": cache}, indent=2), encoding="utf-8")
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap TrialSync Box folders and optional sample CSV files")
    parser.add_argument("--seed-samples", action="store_true", help="Upload small sample CSV files")
    args = parser.parse_args()

    cache = bootstrap(seed_samples=args.seed_samples)
    print("TrialSync bootstrap complete.")
    for key, value in cache.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

# --- set these first ---
export MLFLOW_TRACKING_URI="http://10.11.9.80:5000"          # source MLflow
export MLFLOW_S3_ENDPOINT_URL="http://10.11.9.80:9000"       # source MinIO
export AWS_ACCESS_KEY_ID="minio_access_key"
export AWS_SECRET_ACCESS_KEY="minio_secret_key"

export EXP_NAME="PowerShell_Malicious_Detection_Combined"          # experiment to download
export OUT_DIR="$HOME/Schreibtisch/Reps/Personal/Powershell_classifier/${EXP_NAME}_$(date +%Y%m%d_%H%M%S)"

python - <<'PY'
import os, json
from pathlib import Path
from mlflow.tracking import MlflowClient

exp_name = os.environ["EXP_NAME"]
out_dir = Path(os.environ["OUT_DIR"])
out_dir.mkdir(parents=True, exist_ok=True)

client = MlflowClient()
exp = client.get_experiment_by_name(exp_name)
if exp is None:
    print(f"Experiment not found: {exp_name}")
    print("Available:")
    for e in client.search_experiments():
        print(" -", e.name)
    raise SystemExit(1)

print(f"Downloading experiment: {exp.name} (id={exp.experiment_id})")
runs = client.search_runs([exp.experiment_id], max_results=50000)
print(f"Runs found: {len(runs)}")

for i, run in enumerate(runs, 1):
    rid = run.info.run_id
    run_dir = out_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save metadata
    (run_dir / "params.json").write_text(json.dumps(run.data.params, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(run.data.metrics, indent=2))
    (run_dir / "tags.json").write_text(json.dumps(run.data.tags, indent=2))

    # Download all artifacts for this run
    art_dir = run_dir / "artifacts"
    art_dir.mkdir(exist_ok=True)
    try:
        client.download_artifacts(rid, "", str(art_dir))
    except Exception:
        # fallback: download top-level artifacts one by one
        for a in client.list_artifacts(rid):
            client.download_artifacts(rid, a.path, str(art_dir))

    print(f"[{i}/{len(runs)}] downloaded run {rid}")

print(f"Done. Saved to: {out_dir}")
PY
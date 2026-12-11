"""Copy Member 5's DistilBERT runs from mlflow_member5.db into mlflow.db."""
from mlflow import MlflowClient

NAME = "Document_Classification_DistilBERT"
old = MlflowClient("sqlite:///mlflow_member5.db")
new = MlflowClient("sqlite:///mlflow.db")

if new.get_experiment_by_name(NAME):
    raise SystemExit("Already imported.")
target = new.create_experiment(NAME)

for run in old.search_runs([old.get_experiment_by_name(NAME).experiment_id]):
    tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")}
    tags["imported_from"] = f"mlflow_member5.db run {run.info.run_id}"
    copy = new.create_run(target, start_time=run.info.start_time, tags=tags, run_name=run.info.run_name)
    for key, value in run.data.params.items():
        new.log_param(copy.info.run_id, key, value)
    for key in run.data.metrics:
        for m in old.get_metric_history(run.info.run_id, key):
            new.log_metric(copy.info.run_id, key, m.value, m.timestamp, m.step)
    new.set_terminated(copy.info.run_id, run.info.status, run.info.end_time)
print("Imported.")
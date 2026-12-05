"""Weekly retraining. Also triggered early by drift_daily (conf={"force": true}).

prepare_workspace -> export_merge -> enough_feedback? -> train -> dvc_push -> evaluate_promote
    -> promoted? -> update_reference, trigger_deploy

Runs in its own copy of the repo (WORK), never in the mounted repo, so it cannot overwrite your
data/ or .dvc/config.local. The copy holds the git-tracked files (code, dvc.yaml, dvc.lock, params).

Data versioning: the run sets feedback.snapshot in params.yaml, so `dvc repro` re-exports the
feedback table and rebuilds train_final.csv; `dvc push` stores that exact data on DagsHub and the
MLflow run is tagged with its md5 (train_data_md5). The project's own gates decide promotion
(app/eval.py): a new version becomes 'champion' only if it passes the gates AND beats the champion.
After a promotion, trigger_deploy asks GitHub to run cd.yml, which ships the new champion.
"""
import os
import sys
from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

REPO = os.environ.get("PG_REPO", "/opt/airflow/repo")
WORK = os.environ.get("PG_WORK", "/opt/airflow/work")
DVC_CACHE = os.environ.get("PG_DVC_CACHE", "/opt/airflow/dvc-cache")  # persists between runs
PY = os.environ.get("PG_PY", "/home/airflow/pg-venv/bin/python")
VBIN = os.path.dirname(PY)
sys.path.insert(0, REPO)
from ops.config import load_config

CFG = load_config()
IN_WORK = f"set -e; export PATH={VBIN}:$PATH; cd {WORK}; "  # stage cmds call `python`/`dvc` from the venv
PROMOTE_FLAG = "--promote" if CFG["retrain"].get("promote") else ""

SET_SNAPSHOT = (
    f"{PY} -c \"import datetime, yaml; p = 'params.yaml'; d = yaml.safe_load(open(p)); "
    "d['feedback']['snapshot'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'); "
    "yaml.safe_dump(d, open(p, 'w'), sort_keys=False)\""
)


def _enough_feedback(ti, dag_run, **_) -> bool:
    n = int(ti.xcom_pull(task_ids="export_merge") or 0)
    force = bool((dag_run.conf or {}).get("force"))
    need = CFG["retrain"]["min_feedback_rows"]
    print(f"feedback rows merged={n}, required={need}, forced={force}")
    return force or n >= need


with DAG(
    dag_id="retrain_weekly",
    description="Retrain on new labelled feedback; promote only if the new model beats the champion.",
    schedule=CFG["retrain"]["schedule"],
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["promptguard", "retrain"],
) as dag:
    # Fresh copy of the tracked files; DagsHub credentials go into the copy's .dvc/config.local.
    prepare_workspace = BashOperator(
        task_id="prepare_workspace",
        bash_command=(
            f"set -e; rm -rf {WORK}; mkdir -p {WORK} {DVC_CACHE}; cd {REPO}; "
            f"git -c safe.directory='*' ls-files -z | tar --null -T - -cf - | tar -xf - -C {WORK}; "
            f"cd {WORK}; git init -q; "
            f"{VBIN}/dvc remote modify --local origin auth basic; "
            f"{VBIN}/dvc remote modify --local origin user \"$DAGSHUB_USER\"; "
            f"{VBIN}/dvc remote modify --local origin password \"$DAGSHUB_TOKEN\"; "
            f"{VBIN}/dvc cache dir --local {DVC_CACHE}; "
            f"{VBIN}/dvc pull"
        ),
    )
    # Last line = number of feedback rows merged into the training set (read by enough_feedback).
    export_merge = BashOperator(
        task_id="export_merge",
        bash_command=IN_WORK + SET_SNAPSHOT + "; dvc repro merge_feedback; "
        f"{PY} -c \"import json; print(json.load(open('data/processed/merge_report.json'))['added_or_updated'])\"",
    )
    enough_feedback = ShortCircuitOperator(task_id="enough_feedback", python_callable=_enough_feedback)

    train = BashOperator(task_id="train", bash_command=IN_WORK + "dvc repro train")  # validate + train
    dvc_push = BashOperator(task_id="dvc_push", bash_command=IN_WORK + "dvc push")

    # eval.py exits 1 when the gates fail. That is a normal outcome ("keep the old model"), not a
    # broken DAG, so exit code 1 is turned into a message; any other failure still fails the task.
    evaluate_promote = BashOperator(
        task_id="evaluate_promote",
        bash_command=f"export PATH={VBIN}:$PATH; cd {WORK}; " + f"""
        out=$({PY} app/eval.py --model latest {PROMOTE_FLAG} 2>&1); rc=$?
        echo "$out"
        if [ $rc -ne 0 ] && [ $rc -ne 1 ]; then exit $rc; fi
        if echo "$out" | grep -q "^Promoted"; then echo PROMOTED; else echo NOT_PROMOTED; fi
        """,
    )
    promoted = ShortCircuitOperator(
        task_id="promoted",
        python_callable=lambda ti, **_: ti.xcom_pull(task_ids="evaluate_promote") == "PROMOTED",
    )
    # drift_daily runs in the mounted repo, so the new reference is copied back there.
    update_reference = BashOperator(
        task_id="update_reference",
        bash_command=IN_WORK + f"{PY} -m ops.scripts.build_reference --model champion; "
        f"mkdir -p {REPO}/reports; cp reports/drift_reference.csv {REPO}/reports/drift_reference.csv",
    )
    # repository_dispatch -> cd.yml rebuilds the image with the new champion and redeploys it.
    trigger_deploy = BashOperator(
        task_id="trigger_deploy",
        bash_command=(
            "if [ -z \"$GH_DISPATCH_TOKEN\" ] || [ -z \"$GITHUB_REPOSITORY\" ]; then "
            "echo 'GH_DISPATCH_TOKEN/GITHUB_REPOSITORY not set: skipping redeploy'; exit 0; fi; "
            "curl -fsS -X POST -H \"Authorization: Bearer $GH_DISPATCH_TOKEN\" "
            "-H 'Accept: application/vnd.github+json' "
            "\"https://api.github.com/repos/$GITHUB_REPOSITORY/dispatches\" "
            "-d '{\"event_type\": \"model-promoted\"}' && echo 'Redeploy requested'"
        ),
    )

    (prepare_workspace >> export_merge >> enough_feedback >> train >> dvc_push
     >> evaluate_promote >> promoted >> [update_reference, trigger_deploy])

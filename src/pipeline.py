import sys, argparse, pandas as pd, numpy as np, mlflow, mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_breast_cancer, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

MLFLOW_URI = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient(tracking_uri=MLFLOW_URI)

def ingest_data(dataset_name):
    if dataset_name == "disease":
        data = load_breast_cancer()
        X, y = pd.DataFrame(data.data, columns=data.feature_names), data.target
    else:
        boston = fetch_openml(name="boston", version=1, as_frame=True, parser="liac-arff")
        X = boston.data.astype(float)
        y = (boston.target.astype(float) > boston.target.astype(float).median()).astype(int)
    return train_test_split(X, y, test_size=0.2, random_state=42)

def run_dev():
    mlflow.set_experiment("MLOps_Dev_Experiment")
    best_acc, best_run_id, best_model_name = 0, None, ""
    for dataset in ["disease", "boston"]:
        X_train, X_test, y_train, y_test = ingest_data(dataset)
        models = {"RandomForest": RandomForestClassifier(n_estimators=50, random_state=42), "LogisticRegression": LogisticRegression(max_iter=1000)}
        for m_name, model in models.items():
            run_label = f"{dataset}_{m_name}"
            with mlflow.start_run(run_name=run_label) as run:
                model.fit(X_train, y_train)
                acc = accuracy_score(y_test, model.predict(X_test))
                mlflow.log_params({"dataset": dataset, "model_type": m_name})
                mlflow.log_metric("accuracy", acc)
                mlflow.sklearn.log_model(model, "model", skops_trusted_types=["sklearn.tree._tree.Tree"])
                if acc > best_acc:
                    best_acc, best_run_id, best_model_name = acc, run.info.run_id, run_label
    print(f"Best Dev Model: {best_model_name} ({best_acc:.4f})")
    if best_acc < 0.75: sys.exit(1)
    reg = mlflow.register_model(f"runs:/{best_run_id}/model", "ProductionCandidateModel")
    client.set_registered_model_alias("ProductionCandidateModel", "Challenger", reg.version)

def run_preprod():
    mlflow.set_experiment("MLOps_PreProd_Experiment")
    challenger = client.get_model_version_by_alias("ProductionCandidateModel", "Challenger")
    model = mlflow.sklearn.load_model("models:/ProductionCandidateModel@Challenger")
    client.set_registered_model_alias("ProductionCandidateModel", "Challenger-pre-test", challenger.version)
    try:
        _, X_test, _, y_test = ingest_data("disease")
        acc = accuracy_score(y_test, model.predict(X_test))
    except Exception:
        _, X_test, _, y_test = ingest_data("boston")
        acc = accuracy_score(y_test, model.predict(X_test))
    with mlflow.start_run(run_name="PreProd_Validation"):
        mlflow.log_metric("preprod_accuracy", acc)
    if acc < 0.75: sys.exit(1)
    client.set_registered_model_alias("ProductionCandidateModel", "Challenger-post-test", challenger.version)

def run_prod():
    mlflow.set_experiment("MLOps_Prod_Experiment")
    post_test = client.get_model_version_by_alias("ProductionCandidateModel", "Challenger-post-test")
    with mlflow.start_run(run_name="Prod_Promotion"):
        mlflow.log_param("promoted_version", post_test.version)
    client.set_registered_model_alias("ProductionCandidateModel", "Champion", post_test.version)
    print(f"Promoted v{post_test.version} to Champion!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["dev", "preprod", "prod"])
    args = parser.parse_args()
    {"dev": run_dev, "preprod": run_preprod, "prod": run_prod}[args.stage]()

"""Entraînement d'un modèle de churn avec suivi MLflow."""
import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "clients_clean.csv"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "churn-telecom"
MODEL_NAME = "churn-model"

COLS_NUM = ["anciennete_mois", "charges_mensuelles", "data_go_mois", "nb_appels_service_client"]
COLS_CAT = ["contrat", "forfait", "region"]
CIBLE = "churn"


def configurer_mlflow():
    """Base SQLite mlflow.db + expérience avec un dossier d'artefacts fixe."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def construire_pipeline(model, C=1.0, n_estimators=100, max_depth=None):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), COLS_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COLS_CAT),
    ])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
    elif model == "rf":
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                     random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Modèle inconnu : {model}")
    return Pipeline([("preprocess", preprocess), ("model", clf)])


def entrainer(data=DATA_PATH, model="logreg", C=1.0, n_estimators=100, max_depth=None):
    """Entraîne, évalue et enregistre un run MLflow. Retourne un résumé du run."""
    configurer_mlflow()
    df = pd.read_csv(data)
    X = df[COLS_NUM + COLS_CAT]
    y = df[CIBLE]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = construire_pipeline(model, C, n_estimators, max_depth)
    nom_run = f"logreg_C{C}" if model == "logreg" else f"rf_{n_estimators}_depth{max_depth}"

    with mlflow.start_run(run_name=nom_run) as run:
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test)
        metriques = {
            "auc": roc_auc_score(y_test, proba),
            "f1": f1_score(y_test, pred),
            "accuracy": accuracy_score(y_test, pred),
        }

        params = {"model": model, "data": str(data), "test_size": 0.2}
        if model == "logreg":
            params["C"] = C
        else:
            params.update({"n_estimators": n_estimators, "max_depth": max_depth})
        mlflow.log_params(params)
        mlflow.log_metrics(metriques)

        signature = infer_signature(X_train, pipe.predict_proba(X_train)[:, 1])
        mlflow.sklearn.log_model(
            pipe, artifact_path="model", signature=signature,
            input_example=X_train.head(3), registered_model_name=MODEL_NAME)

    print(f"Run {run.info.run_id} ({nom_run}) : " +
          ", ".join(f"{k}={v:.4f}" for k, v in metriques.items()))
    return {"run_id": run.info.run_id, "nom": nom_run, **metriques}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=None)
    args = parser.parse_args()
    entrainer(args.data, args.model, args.C, args.n_estimators, args.max_depth)

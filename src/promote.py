"""Registre MLflow : promotion du meilleur modèle et export du champion."""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.train import MODEL_NAME, configurer_mlflow

ROOT = Path(__file__).resolve().parents[1]
EXPORT_PATH = ROOT / "model" / "model.joblib"
INFO_PATH = ROOT / "model" / "model_info.json"
ALIAS = "champion"


def promouvoir_meilleur():
    """Donne l'alias 'champion' à la version de churn-model qui a la meilleure AUC."""
    configurer_mlflow()
    client = MlflowClient()
    meilleure, meilleure_auc = None, -1.0
    for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
        auc = client.get_run(version.run_id).data.metrics.get("auc")
        print(f"Version {version.version} : AUC = {auc}")
        if auc is not None and auc > meilleure_auc:
            meilleure, meilleure_auc = version, auc
    if meilleure is None:
        raise RuntimeError("Aucune version avec une AUC dans le registre")
    client.set_registered_model_alias(MODEL_NAME, ALIAS, meilleure.version)
    print(f"Alias '{ALIAS}' -> version {meilleure.version} (AUC = {meilleure_auc:.4f})")
    return {"version": int(meilleure.version), "auc": meilleure_auc}


def exporter_champion():
    """Charge models:/churn-model@champion et le sauvegarde dans model/model.joblib."""
    configurer_mlflow()
    modele = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, EXPORT_PATH)

    # Métadonnées lues par l'API (version et AUC du champion)
    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    auc = client.get_run(version.run_id).data.metrics.get("auc")
    info = {"nom": MODEL_NAME, "version": str(version.version), "auc": auc}
    INFO_PATH.write_text(json.dumps(info, indent=2))

    print(f"Champion v{version.version} exporté dans {EXPORT_PATH}")
    return str(EXPORT_PATH)


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()

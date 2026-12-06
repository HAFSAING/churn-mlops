"""Consomme le modèle champion du registre MLflow."""
import sys
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import COLS_CAT, COLS_NUM, DATA_PATH, MODEL_NAME, configurer_mlflow  # noqa: E402

if __name__ == "__main__":
    configurer_mlflow()
    modele = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")

    clients = pd.read_csv(DATA_PATH).sample(3, random_state=7)
    clients["proba_churn"] = modele.predict_proba(clients[COLS_NUM + COLS_CAT])[:, 1].round(3)
    print(clients[["client_id", "contrat", "anciennete_mois",
                   "nb_appels_service_client", "churn", "proba_churn"]].to_string(index=False))

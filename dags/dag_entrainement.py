"""DAG MLOps : verifier_donnees -> entrainer_modele x4 (expand) -> porte_qualite -> promouvoir -> exporter."""
import sys
from pathlib import Path

import pendulum
from airflow.decorators import dag, task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "processed" / "clients_clean.csv"
SEUIL_AUC = 0.75

CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,                      # déclenché à la main
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    tags=["mlops", "tp5"],
)
def pipeline_entrainement():

    @task
    def verifier_donnees() -> str:
        import pandas as pd
        from src.schema import valider_donnees

        valider_donnees(pd.read_csv(DATA_PATH))
        print(f"Données valides : {DATA_PATH}")
        return str(DATA_PATH)

    @task
    def entrainer_modele(config: dict, data: str) -> dict:
        from src.train import entrainer
        return entrainer(data=data, **config)

    @task
    def porte_qualite(resultats: list) -> float:
        meilleure = max(r["auc"] for r in resultats)
        for r in resultats:
            print(f"{r['nom']:<20} AUC = {r['auc']:.4f}")
        if meilleure < SEUIL_AUC:
            raise ValueError(f"Meilleure AUC {meilleure:.4f} < seuil {SEUIL_AUC}")
        print(f"Porte qualité franchie : meilleure AUC = {meilleure:.4f}")
        return meilleure

    @task
    def promouvoir() -> dict:
        from src.promote import promouvoir_meilleur
        return promouvoir_meilleur()

    @task
    def exporter() -> str:
        from src.promote import exporter_champion
        return exporter_champion()

    data = verifier_donnees()
    resultats = entrainer_modele.partial(data=data).expand(config=CONFIGS)
    porte_qualite(resultats) >> promouvoir() >> exporter()


pipeline_entrainement()

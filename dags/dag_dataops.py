"""DAG DataOps : extraire -> nettoyer_donnees -> valider_donnees -> publier."""
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pendulum
from airflow.decorators import dag, task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import nettoyer  # noqa: E402
from src.schema import valider_donnees as verifier_contrat  # noqa: E402

RAW_PATH = ROOT / "data" / "raw" / "clients.csv"
INTERIM_PATH = ROOT / "data" / "interim" / "clients_clean.csv"
PUBLISHED_PATH = ROOT / "data" / "processed" / "clients_clean.csv"


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,                      # pas de rattrapage
    default_args={
        "retries": 1,                   # 2 tentatives au total par tâche
        "retry_delay": timedelta(seconds=30),
    },
    tags=["dataops", "tp4"],
)
def pipeline_dataops():

    @task
    def extraire() -> str:
        if not RAW_PATH.exists():
            raise FileNotFoundError(f"Fichier brut introuvable : {RAW_PATH}")
        print(f"Fichier source trouvé : {RAW_PATH}")
        return str(RAW_PATH)

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        df_propre = nettoyer(pd.read_csv(chemin_brut))
        INTERIM_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_propre.to_csv(INTERIM_PATH, index=False)
        print(f"Fichier nettoyé : {INTERIM_PATH} ({len(df_propre)} lignes)")
        return str(INTERIM_PATH)

    @task
    def valider_donnees(chemin_nettoye: str) -> str:
        verifier_contrat(pd.read_csv(chemin_nettoye))
        print("Le fichier nettoyé respecte le contrat Pandera.")
        return chemin_nettoye

    @task
    def publier(chemin_valide: str) -> str:
        PUBLISHED_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chemin_valide, PUBLISHED_PATH)
        print(f"Fichier publié : {PUBLISHED_PATH}")
        return str(PUBLISHED_PATH)

    # Les tâches s'échangent des chemins (str), pas des DataFrames
    publier(valider_donnees(nettoyer_donnees(extraire())))


pipeline_dataops()

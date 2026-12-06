"""Vérifie que tous les DAGs du dossier dags/ se chargent sans erreur."""
from pathlib import Path

import pytest

pytest.importorskip("airflow")          # ignoré si Airflow n'est pas installé
from airflow.models import DagBag       # noqa: E402

DAGS_DIR = Path(__file__).resolve().parents[1] / "dags"


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=str(DAGS_DIR), include_examples=False)


def test_aucune_erreur_d_import(dagbag):
    assert dagbag.import_errors == {}, f"Erreurs d'import : {dagbag.import_errors}"


def test_dags_attendus_presents(dagbag):
    for dag_id in ["dataops_preparation", "mlops_entrainement"]:
        assert dag_id in dagbag.dags, f"DAG manquant : {dag_id}"


def test_chaque_dag_a_des_taches(dagbag):
    for dag_id, dag in dagbag.dags.items():
        assert len(dag.tasks) > 0, f"{dag_id} n'a aucune tâche"

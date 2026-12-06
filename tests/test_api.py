import pytest
from fastapi.testclient import TestClient

from src.app import app

CLIENT_RISQUE = {
    "anciennete_mois": 2, "contrat": "Mensuel", "forfait": "Prepaye", "region": "Nord",
    "charges_mensuelles": 250.0, "data_go_mois": 8.5, "nb_appels_service_client": 5,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:      # le "with" déclenche le chargement du modèle
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["modele_charge"] is True


def test_probabilite_entre_0_et_1(client):
    r = client.post("/predict", json=CLIENT_RISQUE)
    assert r.status_code == 200
    corps = r.json()
    assert 0.0 <= corps["probabilite_churn"] <= 1.0
    assert set(corps) == {"probabilite_churn", "classe", "a_risque", "version_modele"}


def test_client_recent_mensuel_5_appels_a_risque(client):
    r = client.post("/predict", json=CLIENT_RISQUE)
    assert r.json()["classe"] == 1
    assert r.json()["a_risque"] is True


def test_contrat_inconnu_renvoie_422(client):
    r = client.post("/predict", json={**CLIENT_RISQUE, "contrat": "Hebdo"})
    assert r.status_code == 200  # CASSÉ VOLONTAIREMENT

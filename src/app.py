"""API de prédiction du churn (FastAPI)."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "model.joblib"
INFO_PATH = ROOT / "model" / "model_info.json"
SEUIL = 0.5

ETAT = {}


class Client(BaseModel):
    """Entrée validée : mêmes colonnes et mêmes règles que le contrat de données."""
    anciennete_mois: int = Field(..., ge=0, le=120)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Nord", "Centre", "Sud", "Oriental"]
    charges_mensuelles: float = Field(..., gt=0, le=2000)
    data_go_mois: float = Field(..., gt=0, le=500)
    nb_appels_service_client: int = Field(..., ge=0, le=50)

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {"examples": [{
            "anciennete_mois": 2, "contrat": "Mensuel", "forfait": "Prepaye",
            "region": "Nord", "charges_mensuelles": 250.0, "data_go_mois": 8.5,
            "nb_appels_service_client": 5,
        }]},
    }


class Prediction(BaseModel):
    probabilite_churn: float
    classe: int
    a_risque: bool
    version_modele: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Chargement unique du modèle au démarrage
    ETAT["modele"] = joblib.load(MODEL_PATH)
    info = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}
    ETAT["version"] = str(info.get("version", "inconnue"))
    yield
    ETAT.clear()


app = FastAPI(title="API churn télécom", version="1.0", lifespan=lifespan)


def predire(clients: List[Client]) -> List[Prediction]:
    if "modele" not in ETAT:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    X = pd.DataFrame([c.model_dump() for c in clients])
    probas = ETAT["modele"].predict_proba(X)[:, 1]
    return [
        Prediction(probabilite_churn=round(float(p), 4), classe=int(p >= SEUIL),
                   a_risque=bool(p >= SEUIL), version_modele=ETAT["version"])
        for p in probas
    ]


@app.get("/health")
def health():
    return {"status": "ok", "modele_charge": "modele" in ETAT, "version_modele": ETAT.get("version")}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    return predire([client])[0]


@app.post("/predict_batch", response_model=List[Prediction])
def predict_batch(clients: List[Client] = Body(..., min_length=1, max_length=1000)):
    return predire(clients)

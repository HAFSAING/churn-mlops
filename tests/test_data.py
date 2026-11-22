from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.pipeline import nettoyer
from src.schema import valider_donnees

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "clients.csv"


@pytest.fixture(scope="module")
def df_brut():
    return pd.read_csv(RAW_PATH)


def test_donnees_brutes_violent_le_contrat(df_brut):
    with pytest.raises(SchemaErrors):
        valider_donnees(df_brut)


def test_donnees_nettoyees_respectent_le_contrat(df_brut):
    valider_donnees(nettoyer(df_brut))  # ne doit lever aucune exception


def test_taux_de_churn_plausible(df_brut):
    taux = nettoyer(df_brut)["churn"].mean()
    assert 0.10 <= taux <= 0.60

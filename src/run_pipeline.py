"""Préparation autonome des données (utilisée par le stage DVC 'prepare')."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import nettoyer  # noqa: E402
from src.schema import valider_donnees as verifier_contrat  # noqa: E402

RAW_PATH = ROOT / "data" / "raw" / "clients.csv"
OUT_PATH = ROOT / "data" / "processed" / "clients_clean.csv"

if __name__ == "__main__":
    df = pd.read_csv(RAW_PATH)
    df_propre = nettoyer(df)
    verifier_contrat(df_propre)          # échoue avant écriture si le contrat est violé
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_propre.to_csv(OUT_PATH, index=False)
    print(f"Fichier propre validé : {OUT_PATH} ({len(df_propre)} lignes)")

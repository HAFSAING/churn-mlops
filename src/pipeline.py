"""Nettoyage des données clients (fonction pure)."""
import numpy as np
import pandas as pd

COLONNES_POSITIVES = ["charges_mensuelles", "data_go_mois"]          # doivent être > 0
COLONNES_COMPTAGE = ["anciennete_mois", "nb_appels_service_client"]  # >= 0, entiers


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Retourne une copie nettoyée : doublons supprimés, négatifs -> NaN, imputation médiane."""
    propre = df.copy()

    # 1. Suppression des doublons sur l'identifiant (on garde la 1re occurrence)
    propre = propre.drop_duplicates(subset="client_id", keep="first")

    for colonne in COLONNES_POSITIVES + COLONNES_COMPTAGE:
        propre[colonne] = pd.to_numeric(propre[colonne], errors="coerce")

        # 2. Valeurs invalides -> manquantes
        if colonne in COLONNES_POSITIVES:
            propre.loc[propre[colonne] <= 0, colonne] = np.nan
        else:
            propre.loc[propre[colonne] < 0, colonne] = np.nan

        # 3. Imputation par la médiane
        mediane = propre[colonne].median()
        if pd.isna(mediane):
            raise ValueError(f"Impossible d'imputer la colonne {colonne}")
        propre[colonne] = propre[colonne].fillna(mediane)

    for colonne in COLONNES_COMPTAGE:
        propre[colonne] = np.rint(propre[colonne]).astype("int64")

    return propre.reset_index(drop=True)

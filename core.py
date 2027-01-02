"""Fonctions communes (sans Streamlit) : préparation des données, métriques, dérive."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

BASE = Path(__file__).resolve().parent
DOSSIER_MODELES = BASE / "models"      # modèles .joblib et métadonnées .json
DOSSIER_LOGS = BASE / "logs"           # journal d'audit du simulateur

# Variables du modèle
NUM = ["surface_m2", "nb_pieces", "distance_centre_km", "prix_relatif"]
CAT = ["ville", "type_bien", "etat_bien", "groupe_ou_forage", "acces_route_bitumee"]

# Modalité de référence de chaque variable qualitative (les Odds Ratios se lisent par rapport à elle)
REF = {"ville": "Brazzaville", "type_bien": "Appartement", "etat_bien": "Bon_etat",
       "groupe_ou_forage": "Non", "acces_route_bitumee": "Non"}

# Colonnes que l'utilisateur doit renseigner pour obtenir une prédiction
ENTREES = CAT + ["surface_m2", "nb_pieces", "distance_centre_km", "loyer_mensuel_kfcfa"]


def trouver_csv():
    """Cherche le fichier de données nettoyé."""
    for chemin in [BASE / "data" / "processed" / "immobilier_nettoye.csv",
                   BASE / "immobilier_propre.csv",
                   Path.cwd() / "immobilier_propre.csv"]:
        if chemin.exists():
            return chemin
    raise FileNotFoundError("Place immobilier_propre.csv dans le dossier data/ de l'application.")


def preparer(df, meta):
    """Ajoute loyer_m2 et prix_relatif, avec les médianes calculées à l'entraînement."""
    d = df.copy()
    d["loyer_m2"] = d["loyer_mensuel_kfcfa"] / d["surface_m2"]
    cle = d["type_bien"].astype(str) + "|" + d["ville"].astype(str)
    mediane = cle.map(meta["medianes_loyer_m2"]).fillna(meta["mediane_loyer_m2_globale"])
    d["prix_relatif"] = d["loyer_m2"] / mediane
    d["nb_pieces"] = d["nb_pieces"].fillna(meta["mediane_nb_pieces"])
    return d


def matrice(d, meta):
    """Transforme les données préparées en matrice du modèle (variables 0/1 pour les modalités)."""
    X = d[NUM].copy()
    for var in CAT:
        for modalite in meta["categories"][var][1:]:        # [0] = référence, supprimée
            X[f"{var}_{modalite}"] = (d[var] == modalite).astype(float)
    return X[meta["features"]]


def metriques(y, proba, seuil=0.5):
    """Les cinq métriques de l'énoncé pour un seuil donné."""
    pred = (np.asarray(proba) >= seuil).astype(int)
    return {"ROC AUC": roc_auc_score(y, proba),
            "Accuracy": accuracy_score(y, pred),
            "F1-score": f1_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "Precision": precision_score(y, pred, zero_division=0)}


# ---------------------------------------------------------------- dérive
def _psi(p_ref, p_cur, eps=1e-4):
    p_ref, p_cur = np.clip(p_ref, eps, None), np.clip(p_cur, eps, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def psi_numerique(ref, cur, n_classes=10):
    """Population Stability Index d'une variable numérique (classes = déciles de la référence)."""
    ref = np.asarray(ref, float); ref = ref[~np.isnan(ref)]
    cur = np.asarray(cur, float); cur = cur[~np.isnan(cur)]
    bornes = np.unique(np.quantile(ref, np.linspace(0, 1, n_classes + 1)))
    bornes[0], bornes[-1] = -np.inf, np.inf
    return _psi(np.histogram(ref, bornes)[0] / len(ref), np.histogram(cur, bornes)[0] / len(cur))


def psi_categorielle(ref, cur):
    """PSI d'une variable qualitative (une classe par modalité)."""
    modalites = sorted(set(ref.dropna()) | set(cur.dropna()))
    p_ref = ref.value_counts(normalize=True).reindex(modalites, fill_value=0).values
    p_cur = cur.value_counts(normalize=True).reindex(modalites, fill_value=0).values
    return _psi(p_ref, p_cur)


def niveau_psi(v):
    """Règle usuelle : < 0,1 stable, 0,1 à 0,25 dérive modérée, > 0,25 forte dérive."""
    return "Stable" if v < 0.10 else ("Modérée" if v < 0.25 else "Forte")

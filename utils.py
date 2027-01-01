"""Chargements mis en cache pour l'application Streamlit."""
import json

import joblib
import pandas as pd
import streamlit as st

from core import DOSSIER_MODELES, matrice, preparer, trouver_csv


@st.cache_resource(show_spinner=False)
def charger_artefacts():
    """Charge les modèles et métadonnées sauvegardés. Entraîne une seule fois s'ils n'existent pas."""
    if not (DOSSIER_MODELES / "metadata.json").exists():
        from train_models import entrainer_et_sauvegarder
        with st.spinner("Premier lancement : entraînement des modèles (quelques minutes)…"):
            entrainer_et_sauvegarder()
    return {
        "logit": joblib.load(DOSSIER_MODELES / "logit.joblib"),
        "xgb": joblib.load(DOSSIER_MODELES / "xgboost.joblib"),
        "meta": json.loads((DOSSIER_MODELES / "metadata.json").read_text(encoding="utf-8")),
        "test": joblib.load(DOSSIER_MODELES / "test_scores.joblib"),
        "ref": joblib.load(DOSSIER_MODELES / "reference_sample.joblib"),
    }


@st.cache_data(show_spinner="Lecture du fichier de données…")
def charger_donnees():
    """Fichier complet avec location_rapide, loyer_m2 et prix_relatif."""
    meta = charger_artefacts()["meta"]
    df = pd.read_csv(trouver_csv())
    df["location_rapide"] = (df["delai_location_jours"] < 30).astype(int)
    return preparer(df, meta)


def predire(entrees):
    """Probabilités de location rapide (Logit, XGBoost) pour des biens décrits par ENTREES."""
    art = charger_artefacts()
    d = preparer(entrees, art["meta"])
    X = matrice(d, art["meta"])
    return art["logit"].predict_proba(X)[:, 1], art["xgb"].predict_proba(X)[:, 1], d

"""Entraîne la régression logistique et XGBoost, puis sauvegarde modèles (.joblib) et métadonnées (.json).

Lancement manuel : python train_models.py
L'application l'appelle aussi automatiquement au premier lancement si les fichiers n'existent pas.
"""
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from core import (CAT, DOSSIER_MODELES, ENTREES, NUM, REF, matrice, metriques,
                  preparer, trouver_csv)


def entrainer_et_sauvegarder(csv=None):
    csv = csv or trouver_csv()
    df = pd.read_csv(csv)

    # Cible : 1 = loué en moins de 30 jours, 0 = 30 jours ou plus
    df["location_rapide"] = (df["delai_location_jours"] < 30).astype(int)

    # Découpage stratifié 75 % / 25 %
    train, test = train_test_split(df, test_size=0.25, stratify=df["location_rapide"], random_state=42)

    # ---- Métadonnées de préparation (calculées sur l'entraînement uniquement)
    loyer_m2 = train["loyer_mensuel_kfcfa"] / train["surface_m2"]
    medianes = loyer_m2.groupby([train["type_bien"], train["ville"]]).median()
    categories = {v: [REF[v]] + sorted(m for m in train[v].dropna().unique() if m != REF[v]) for v in CAT}
    meta = {
        "version": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_total": int(len(df)), "n_train": int(len(train)), "n_test": int(len(test)),
        "taux_rapide": float(df["location_rapide"].mean()),
        "medianes_loyer_m2": {f"{t}|{v}": float(x) for (t, v), x in medianes.items()},
        "mediane_loyer_m2_globale": float(loyer_m2.median()),
        "mediane_nb_pieces": float(train["nb_pieces"].median()),
        "categories": categories,
        "features": NUM + [f"{v}_{m}" for v in CAT for m in categories[v][1:]],
    }

    X_train = matrice(preparer(train, meta), meta); y_train = train["location_rapide"]
    X_test = matrice(preparer(test, meta), meta);   y_test = test["location_rapide"]

    # ---- Modèle 1 : régression logistique (variables standardisées pour la convergence)
    logit = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=1000))
    logit.fit(X_train, y_train)

    # Coefficients ramenés aux unités d'origine, puis Odds Ratios = exp(B)
    sc, lr = logit[0], logit[1]
    coef = lr.coef_[0] / sc.scale_
    meta["odds_ratios"] = [{"variable": f, "coef_B": float(c), "odds_ratio": float(np.exp(c))}
                           for f, c in zip(meta["features"], coef)]

    # ---- Modèle 2 : XGBoost
    xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
                        colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=-1)
    xgb.fit(X_train, y_train)
    meta["importances"] = {f: float(i) for f, i in zip(meta["features"], xgb.feature_importances_)}

    # ---- Performances sur le test (seuil 0,5)
    p_logit = logit.predict_proba(X_test)[:, 1]
    p_xgb = xgb.predict_proba(X_test)[:, 1]
    meta["metriques"] = {"Logit": metriques(y_test, p_logit), "XGBoost": metriques(y_test, p_xgb)}

    # ---- Sauvegarde
    DOSSIER_MODELES.mkdir(exist_ok=True)
    joblib.dump(logit, DOSSIER_MODELES / "logit.joblib")
    joblib.dump(xgb, DOSSIER_MODELES / "xgboost.joblib")
    (DOSSIER_MODELES / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Scores du jeu de test (courbes ROC et seuil de décision dans l'application)
    joblib.dump({"y": y_test.values.astype("int8"), "logit": p_logit.astype("float32"),
                 "xgb": p_xgb.astype("float32")}, DOSSIER_MODELES / "test_scores.joblib", compress=3)

    # Échantillon de référence (entrées brutes + prédictions) pour la surveillance de dérive
    ref = train.sample(20000, random_state=1)
    Xr = matrice(preparer(ref, meta), meta)
    ref = ref[ENTREES + ["location_rapide"]].assign(p_logit=logit.predict_proba(Xr)[:, 1],
                                                    p_xgb=xgb.predict_proba(Xr)[:, 1])
    joblib.dump(ref, DOSSIER_MODELES / "reference_sample.joblib", compress=3)
    return meta


if __name__ == "__main__":
    m = entrainer_et_sauvegarder()
    print("Modèles sauvegardés dans models/")
    print(pd.DataFrame(m["metriques"]).round(4))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve

from core import metriques
from utils import charger_artefacts

st.title("Évaluation ROC et seuil de décision")

test = charger_artefacts()["test"]
y = test["y"]
scores = {"Logit": test["logit"], "XGBoost": test["xgb"]}

# ------------------------------------------------------------ courbes ROC
st.header("Courbes ROC")
fig, ax = plt.subplots(figsize=(6, 5))
for nom, p in scores.items():
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, label=f"{nom} (AUC = {roc_auc_score(y, p):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Hasard")
ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs"); ax.legend()
st.pyplot(fig)
st.caption("Plus la courbe s'éloigne de la diagonale, mieux le modèle sépare les biens rapides des biens lents.")

# ------------------------------------------------------------ seuil de décision
st.header("Seuil de décision")
st.markdown("Un bien est prédit **rapide** quand sa probabilité dépasse le seuil. "
            "Baisser le seuil détecte plus de biens rapides (Recall plus élevé) mais augmente les fausses alertes "
            "(Precision plus basse).")

c1, c2 = st.columns(2)
modele = c1.radio("Modèle", list(scores), horizontal=True)
seuil = c2.slider("Seuil de décision", 0.05, 0.95, 0.50, 0.05)

# Métriques des deux modèles au seuil choisi
st.dataframe(pd.DataFrame({nom: metriques(y, p, seuil) for nom, p in scores.items()}).round(4),
             width="stretch")


@st.cache_data
def courbe_seuils(p, y):
    lignes = []
    for s in np.round(np.arange(0.05, 0.96, 0.05), 2):
        m = metriques(y, p, s)
        lignes.append({"Seuil": s, "Accuracy": m["Accuracy"], "Precision": m["Precision"],
                       "Recall": m["Recall"], "F1-score": m["F1-score"]})
    return pd.DataFrame(lignes).set_index("Seuil")


courbe = courbe_seuils(scores[modele], y)
meilleur = courbe["F1-score"].idxmax()
st.line_chart(courbe)
st.info(f"{modele} : le F1-score est maximal au seuil {meilleur:.2f} "
        f"({courbe.loc[meilleur, 'F1-score']:.3f}). L'Accuracy est maximale au seuil "
        f"{courbe['Accuracy'].idxmax():.2f}.")

# ------------------------------------------------------------ matrice de confusion
st.header("Matrice de confusion")
pred = (scores[modele] >= seuil).astype(int)
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=["Lent (0)", "Rapide (1)"]).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title(f"{modele}, seuil {seuil:.2f}")
st.pyplot(fig)

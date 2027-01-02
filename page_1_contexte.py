import pandas as pd
import streamlit as st

from utils import charger_artefacts

art = charger_artefacts()
meta = art["meta"]

st.title("Contexte et comparaison des modèles")

st.markdown(
    """
Cette application étudie la **rapidité de location** de biens immobiliers au Congo
(Brazzaville, Pointe-Noire, Dolisie, Ouesso). Un bien est dit **rapide** s'il est loué en moins de
30 jours (`location_rapide = 1`), **lent** sinon (`0`).

Deux modèles prédisent cette cible à partir des caractéristiques du bien : ville, type, état,
groupe électrogène ou forage, route bitumée, surface, nombre de pièces, distance au centre et
**prix relatif** (loyer au m² comparé à la médiane des biens du même type dans la même ville).
"""
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Biens analysés", f"{meta['n_total']:,}".replace(",", " "))
c2.metric("Locations rapides", f"{meta['taux_rapide'] * 100:.1f} %")
c3.metric("Entraînement / test", f"{meta['n_train']:,} / {meta['n_test']:,}".replace(",", " "))
c4.metric("Version des modèles", meta["version"])

# ------------------------------------------------------------ comparaison
st.header("Comparaison des performances")
st.caption("Mesurées sur le jeu de test (25 % des biens, jamais vus à l'entraînement), seuil de décision à 0,5.")

comparaison = pd.DataFrame(meta["metriques"]).round(4)
st.dataframe(comparaison, width="stretch")
st.bar_chart(comparaison.T)

auc_l, auc_x = comparaison.loc["ROC AUC", "Logit"], comparaison.loc["ROC AUC", "XGBoost"]
st.info(f"XGBoost obtient un ROC AUC de {auc_x:.3f} contre {auc_l:.3f} pour la régression logistique, "
        f"soit un écart de {auc_x - auc_l:+.3f}. Le gain du boosting est modeste : la régression logistique "
        "reste compétitive et plus facile à interpréter.")

# ------------------------------------------------------------ odds ratios
st.header("Régression logistique : Odds Ratios")
st.markdown("Un Odds Ratio (OR = exp(B)) supérieur à 1 augmente les chances d'une location rapide, "
            "inférieur à 1 les diminue. Pour une variable qualitative, la comparaison se fait avec la "
            "modalité de référence (par exemple *Bon_etat* pour l'état du bien).")
orr = pd.DataFrame(meta["odds_ratios"]).set_index("variable").round(3)
st.dataframe(orr.sort_values("odds_ratio", ascending=False), width="stretch")
st.caption("Le prix relatif s'exprime pour +1 point entier (un bien deux fois plus cher que son marché). "
           "Pour +10 % : OR = exp(B × 0,1).")

# ------------------------------------------------------------ importance
st.header("XGBoost : importance des variables")
imp = pd.Series(meta["importances"]).sort_values(ascending=False).head(10)
st.bar_chart(imp)

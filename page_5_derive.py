import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from core import CAT, DOSSIER_LOGS, ENTREES, niveau_psi, preparer, psi_categorielle, psi_numerique
from utils import charger_artefacts, charger_donnees, predire

st.title("Surveillance de dérive")
st.markdown("On compare les données **courantes** à l'échantillon de **référence** (20 000 biens de "
            "l'entraînement). La **dérive des données** (data drift) porte sur les variables d'entrée, "
            "la **dérive des prédictions** (prediction drift) sur les probabilités prédites. "
            "Indicateur : le PSI (< 0,10 stable, 0,10 à 0,25 modérée, > 0,25 forte).")

art = charger_artefacts()
meta = art["meta"]
ref_brut = art["ref"]
ref = preparer(ref_brut[ENTREES], meta)
VARS_NUM = ["surface_m2", "nb_pieces", "distance_centre_km", "loyer_mensuel_kfcfa", "prix_relatif"]

# ------------------------------------------------------------ source des données courantes
source = st.radio("Données courantes", ["Échantillon simulé avec dérive", "Journal d'audit du simulateur",
                                        "Fichier CSV importé"], horizontal=True)
courant = None

if source == "Échantillon simulé avec dérive":
    c1, c2, c3 = st.columns(3)
    hausse = c1.slider("Hausse des loyers (%)", 0, 100, 0, 5)
    decalage = c2.slider("Distance au centre : décalage (km)", 0.0, 10.0, 0.0, 0.5)
    part_renover = c3.slider("Biens passés « À rénover » (%)", 0, 50, 0, 5)
    ech = charger_donnees().sample(5000, random_state=7)[ENTREES].copy()
    ech["loyer_mensuel_kfcfa"] *= 1 + hausse / 100
    ech["distance_centre_km"] += decalage
    masque = np.random.RandomState(3).rand(len(ech)) < part_renover / 100
    ech.loc[masque, "etat_bien"] = "A_renover"
    courant = ech
    st.caption("Avec tous les curseurs à zéro, l'échantillon suit la même distribution que la référence.")

elif source == "Journal d'audit du simulateur":
    fichier = DOSSIER_LOGS / "audit_log.csv"
    if fichier.exists():
        courant = pd.read_csv(fichier)[ENTREES]
    else:
        st.info("Le journal est vide. Utilise d'abord le simulateur.")

else:
    import_csv = st.file_uploader("CSV avec les colonnes : " + ", ".join(ENTREES), type="csv")
    if import_csv is not None:
        brut = pd.read_csv(import_csv)
        manquantes = [c for c in ENTREES if c not in brut.columns]
        if manquantes:
            st.error("Colonnes manquantes : " + ", ".join(manquantes))
        else:
            courant = brut[ENTREES]

if courant is None:
    st.stop()
if len(courant) < 30:
    st.warning(f"Seulement {len(courant)} ligne(s) : il en faut au moins 30 pour une comparaison fiable.")
    st.stop()

# ------------------------------------------------------------ dérive des données
cur_logit, cur_xgb, cur = predire(courant)

st.header("Dérive des données (data drift)")
lignes = []
for v in VARS_NUM:
    psi = psi_numerique(ref[v], cur[v])
    p_ks = stats.ks_2samp(ref[v].dropna(), cur[v].dropna()).pvalue       # test de Kolmogorov-Smirnov
    lignes.append([v, "Numérique", psi, niveau_psi(psi), p_ks])
for v in CAT:
    psi = psi_categorielle(ref[v], cur[v])
    modalites = sorted(set(ref[v].dropna()) | set(cur[v].dropna()))
    tab = np.array([ref[v].value_counts().reindex(modalites, fill_value=0),
                    cur[v].value_counts().reindex(modalites, fill_value=0)])
    p_chi = stats.chi2_contingency(tab[:, tab.sum(axis=0) > 0])[1]       # test du Chi-deux
    lignes.append([v, "Qualitative", psi, niveau_psi(psi), p_chi])
derive = pd.DataFrame(lignes, columns=["Variable", "Type", "PSI", "Niveau", "p-value du test"]).set_index("Variable")
st.dataframe(derive.round(4), width="stretch")

pire = derive["PSI"].max()
if pire >= 0.25:
    st.error(f"Dérive forte détectée (PSI max = {pire:.2f} sur {derive['PSI'].idxmax()}). "
             "Les modèles risquent d'être moins fiables : envisage un réentraînement.")
elif pire >= 0.10:
    st.warning(f"Dérive modérée (PSI max = {pire:.2f} sur {derive['PSI'].idxmax()}). À surveiller.")
else:
    st.success("Aucune dérive notable sur les variables d'entrée.")

var = st.selectbox("Comparer la distribution d'une variable", list(derive.index))
if var in CAT:
    prop = pd.DataFrame({"Référence": ref[var].value_counts(normalize=True),
                         "Courant": cur[var].value_counts(normalize=True)}).fillna(0)
    st.bar_chart(prop)
else:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    haut = np.nanquantile(ref[var], 0.99)
    bornes = np.linspace(np.nanmin(ref[var]), haut, 40)
    ax.hist(ref[var].clip(upper=haut), bins=bornes, density=True, alpha=0.5, label="Référence")
    ax.hist(cur[var].clip(upper=haut), bins=bornes, density=True, alpha=0.5, label="Courant")
    ax.set_xlabel(var); ax.set_ylabel("Densité"); ax.legend()
    st.pyplot(fig)

# ------------------------------------------------------------ dérive des prédictions
st.header("Dérive des prédictions (prediction drift)")
seuil = st.slider("Seuil de décision", 0.05, 0.95, 0.50, 0.05, key="seuil_derive")

lignes = []
for nom, p_ref, p_cur in [("XGBoost", ref_brut["p_xgb"].values, cur_xgb),
                          ("Logit", ref_brut["p_logit"].values, cur_logit)]:
    psi = psi_numerique(p_ref, p_cur)
    lignes.append([nom, p_ref.mean(), p_cur.mean(), (p_ref >= seuil).mean(), (p_cur >= seuil).mean(),
                   psi, niveau_psi(psi), stats.ks_2samp(p_ref, p_cur).pvalue])
pred = pd.DataFrame(lignes, columns=["Modèle", "Proba moyenne (réf.)", "Proba moyenne (courant)",
                                     "Part prédite rapide (réf.)", "Part prédite rapide (courant)",
                                     "PSI", "Niveau", "p-value KS"]).set_index("Modèle")
st.dataframe(pred.round(4), width="stretch")

if pred["PSI"].max() >= 0.25:
    st.error("Les prédictions ont fortement changé par rapport à la référence.")
elif pred["PSI"].max() >= 0.10:
    st.warning("Les prédictions ont modérément changé par rapport à la référence.")
else:
    st.success("Les prédictions sont stables.")

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(ref_brut["p_xgb"], bins=40, range=(0, 1), density=True, alpha=0.5, label="Référence")
ax.hist(cur_xgb, bins=40, range=(0, 1), density=True, alpha=0.5, label="Courant")
ax.axvline(seuil, color="grey", ls="--", lw=1)
ax.set_xlabel("Probabilité prédite de location rapide (XGBoost)"); ax.set_ylabel("Densité"); ax.legend()
st.pyplot(fig)

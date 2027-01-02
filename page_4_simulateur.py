from datetime import datetime

import pandas as pd
import streamlit as st

from core import DOSSIER_LOGS, ENTREES
from utils import charger_artefacts, predire

st.title("Simulateur de bien et journal d'audit")

art = charger_artefacts()
meta = art["meta"]
cats = meta["categories"]
FICHIER_LOG = DOSSIER_LOGS / "audit_log.csv"

# ------------------------------------------------------------ paramètres de décision
st.sidebar.subheader("Décision")
modele = st.sidebar.radio("Modèle utilisé pour la décision", ["XGBoost", "Logit"])
seuil = st.sidebar.slider("Seuil de décision", 0.05, 0.95, 0.50, 0.05)

# ------------------------------------------------------------ formulaire
st.header("Décrire le bien")
with st.form("simulateur"):
    c1, c2, c3 = st.columns(3)
    ville = c1.selectbox("Ville", cats["ville"])
    type_bien = c2.selectbox("Type de bien", cats["type_bien"])
    etat = c3.selectbox("État du bien", cats["etat_bien"])
    groupe = c1.selectbox("Groupe électrogène ou forage", cats["groupe_ou_forage"])
    route = c2.selectbox("Accès route bitumée", cats["acces_route_bitumee"])
    surface = c3.number_input("Surface (m²)", 5.0, 2000.0, 75.0, 5.0)
    pieces = c1.number_input("Nombre de pièces", 1, 20, 3)
    distance = c2.number_input("Distance au centre (km)", 0.0, 100.0, 5.0, 0.5)
    loyer = c3.number_input("Loyer mensuel (kFCFA)", 1.0, 10000.0, 300.0, 10.0)
    envoyer = st.form_submit_button("Estimer la probabilité")

if envoyer:
    bien = pd.DataFrame([{"ville": ville, "type_bien": type_bien, "etat_bien": etat,
                          "groupe_ou_forage": groupe, "acces_route_bitumee": route,
                          "surface_m2": surface, "nb_pieces": pieces,
                          "distance_centre_km": distance, "loyer_mensuel_kfcfa": loyer}])[ENTREES]
    p_logit, p_xgb, prep = predire(bien)
    p_logit, p_xgb = float(p_logit[0]), float(p_xgb[0])
    proba = p_xgb if modele == "XGBoost" else p_logit
    decision = "Rapide" if proba >= seuil else "Lent"
    prix_rel = float(prep["prix_relatif"].iloc[0])

    st.header("Résultat")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Probabilité (XGBoost)", f"{p_xgb * 100:.1f} %")
    r2.metric("Probabilité (Logit)", f"{p_logit * 100:.1f} %")
    r3.metric("Loyer comparé au marché", f"{(prix_rel - 1) * 100:+.0f} %",
              help="Loyer au m² par rapport à la médiane des biens du même type dans la même ville.")
    r4.metric(f"Décision ({modele}, seuil {seuil:.2f})", decision)
    if decision == "Rapide":
        st.success("Ce bien devrait se louer en moins de 30 jours.")
    else:
        st.warning("Ce bien risque de se louer en 30 jours ou plus.")

    # ---- journal d'audit : une ligne par simulation
    ligne = bien.assign(prix_relatif=prix_rel, proba_logit=p_logit, proba_xgboost=p_xgb,
                        modele_decision=modele, seuil=seuil, decision=decision,
                        version_modeles=meta["version"])
    ligne.insert(0, "horodatage", datetime.now().isoformat(timespec="seconds"))
    DOSSIER_LOGS.mkdir(exist_ok=True)
    ligne.to_csv(FICHIER_LOG, mode="a", header=not FICHIER_LOG.exists(), index=False)

# ------------------------------------------------------------ journal d'audit
st.header("Journal d'audit")
if FICHIER_LOG.exists():
    journal = pd.read_csv(FICHIER_LOG)
    st.write(f"{len(journal)} simulation(s) enregistrée(s) dans `logs/audit_log.csv`.")
    st.dataframe(journal.iloc[::-1], width="stretch")
    st.download_button("Télécharger le journal (CSV)", journal.to_csv(index=False).encode("utf-8"),
                       "audit_log.csv", "text/csv")
else:
    st.info("Aucune simulation enregistrée. Remplis le formulaire puis clique sur « Estimer la probabilité ».")

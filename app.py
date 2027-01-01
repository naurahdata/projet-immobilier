"""Point d'entrée : streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Location rapide : analyse et prédiction", layout="wide")

pages = [
    st.Page("page_1_contexte.py", title="Contexte et comparaison des modèles", default=True),
    st.Page("page_2_exploration.py", title="Exploration, carte, ACP et ACM"),
    st.Page("page_3_evaluation.py", title="Évaluation ROC et seuil de décision"),
    st.Page("page_4_simulateur.py", title="Simulateur de bien et journal d'audit"),
    st.Page("page_5_derive.py", title="Surveillance de dérive"),
]
st.navigation(pages).run()

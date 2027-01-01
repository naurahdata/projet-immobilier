import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from core import CAT
from utils import charger_donnees

st.title("Exploration, carte, ACP et ACM")

df = charger_donnees()
VARS_NUM = ["surface_m2", "nb_pieces", "distance_centre_km", "loyer_mensuel_kfcfa", "loyer_m2", "prix_relatif"]

tab_expl, tab_carte, tab_acp, tab_acm = st.tabs(["Exploration", "Carte", "ACP", "ACM"])


# ------------------------------------------------------------ exploration
with tab_expl:
    st.subheader("Variable qualitative : part de locations rapides")
    var = st.selectbox("Variable", CAT)
    taux = (df.groupby(var)["location_rapide"].agg(["mean", "size"])
              .rename(columns={"mean": "Part de rapides", "size": "Nombre de biens"}))
    st.bar_chart(taux["Part de rapides"])
    st.dataframe(taux.round(3), width="stretch")

    st.subheader("Variable quantitative : biens rapides et lents")
    num = st.selectbox("Variable numérique", VARS_NUM)
    haut = df[num].quantile(0.99)                       # on coupe les 1 % de valeurs les plus hautes
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for val, nom, couleur in [(0, "Lent", "#d62728"), (1, "Rapide", "#2ca02c")]:
        ax.hist(df.loc[(df["location_rapide"] == val) & (df[num] <= haut), num],
                bins=40, density=True, alpha=0.5, label=nom, color=couleur)
    ax.set_xlabel(num); ax.set_ylabel("Densité"); ax.legend()
    st.pyplot(fig)
    st.caption(f"Médiane des biens rapides : {df.loc[df.location_rapide == 1, num].median():.2f}. "
               f"Médiane des biens lents : {df.loc[df.location_rapide == 0, num].median():.2f}.")


# ------------------------------------------------------------ carte st.map
with tab_carte:
    st.subheader("Carte des logements")
    c1, c2 = st.columns(2)
    villes = sorted(df["ville"].unique())
    choix_villes = c1.multiselect("Ville", villes, default=villes)
    statut = c2.selectbox("Statut location_rapide",
                          ["Tous", "1 - Rapide (< 30 jours)", "0 - Lent (>= 30 jours)"])

    carte = df[df["ville"].isin(choix_villes)]
    if statut.startswith("1"):
        carte = carte[carte["location_rapide"] == 1]
    elif statut.startswith("0"):
        carte = carte[carte["location_rapide"] == 0]

    st.write(f"{len(carte):,} logements correspondent aux filtres".replace(",", " "))
    if carte.empty:
        st.warning("Aucun logement ne correspond aux filtres choisis.")
    else:
        # st.map utilise les colonnes latitude et longitude ; échantillon de 20 000 points pour rester fluide
        st.map(carte[["latitude", "longitude"]].sample(min(len(carte), 20000), random_state=42))
        st.caption("La carte affiche au plus 20 000 logements tirés au hasard.")


# ------------------------------------------------------------ ACP
@st.cache_data(show_spinner="Calcul de l'ACP…")
def calcul_acp():
    ech = df.sample(50000, random_state=42)
    X = StandardScaler().fit_transform(ech[VARS_NUM])          # centrer-réduire
    pca = PCA().fit(X)
    corr = pca.components_.T * np.sqrt(pca.explained_variance_)  # corrélations variables-axes
    scores = pd.DataFrame(pca.transform(X)[:, :2], columns=["F1", "F2"])
    scores["statut"] = np.where(ech["location_rapide"].values == 1, "Rapide", "Lent")
    return {"vp": pca.explained_variance_, "pct": pca.explained_variance_ratio_ * 100,
            "corr": pd.DataFrame(corr[:, :3], index=VARS_NUM, columns=["F1", "F2", "F3"]),
            "scores": scores.sample(4000, random_state=1),
            "r_cible": [np.corrcoef(pca.transform(X)[:, k], ech["location_rapide"])[0, 1] for k in range(3)]}


with tab_acp:
    st.subheader("ACP sur les variables quantitatives")
    acp = calcul_acp()
    c1, c2 = st.columns(2)
    c1.markdown("**Valeurs propres** (garder celles supérieures à 1, critère de Kaiser)")
    c1.dataframe(pd.DataFrame({"Valeur propre": acp["vp"], "% variance": acp["pct"],
                               "% cumulé": np.cumsum(acp["pct"])},
                              index=[f"F{i + 1}" for i in range(len(acp["vp"]))]).round(2))
    c2.markdown("**Corrélations variables-axes**")
    c2.dataframe(acp["corr"].round(2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    t = np.linspace(0, 2 * np.pi, 200)
    axes[0].plot(np.cos(t), np.sin(t), color="grey")
    for nom, (x, y) in acp["corr"][["F1", "F2"]].iterrows():
        axes[0].arrow(0, 0, x, y, head_width=0.03, color="steelblue")
        axes[0].text(x * 1.08, y * 1.08, nom, fontsize=8)
    axes[0].set_xlabel(f"F1 ({acp['pct'][0]:.1f} %)"); axes[0].set_ylabel(f"F2 ({acp['pct'][1]:.1f} %)")
    axes[0].set_title("Cercle des corrélations"); axes[0].set_aspect("equal")
    for nom, couleur in [("Lent", "#d62728"), ("Rapide", "#2ca02c")]:
        s = acp["scores"][acp["scores"]["statut"] == nom]
        axes[1].scatter(s["F1"], s["F2"], s=4, alpha=0.4, c=couleur, label=nom)
    axes[1].set_xlabel("F1"); axes[1].set_ylabel("F2"); axes[1].legend()
    axes[1].set_title("Projection des biens (échantillon)")
    plt.tight_layout(); st.pyplot(fig)
    st.caption("Corrélation des axes F1, F2, F3 avec location_rapide : "
               + ", ".join(f"{r:.2f}" for r in acp["r_cible"]) + ".")


# ------------------------------------------------------------ ACM
@st.cache_data(show_spinner="Calcul de l'ACM…")
def calcul_acm():
    import prince
    ech = df.sample(30000, random_state=42).copy()
    ech["statut"] = np.where(ech["location_rapide"] == 1, "Rapide", "Lent")
    cols = CAT + ["statut"]
    mca = prince.MCA(n_components=4, n_iter=5, one_hot=True, random_state=42).fit(ech[cols])
    coord = mca.column_coordinates(ech[cols]).iloc[:, :2]
    coord.columns = ["Axe 1", "Axe 2"]
    contrib = (mca.column_contributions_[0] * 100).rename("Contribution à l'axe 1 (%)")
    return coord, contrib


with tab_acm:
    st.subheader("ACM sur les variables qualitatives")
    st.caption("Le statut (rapide ou lent) est ajouté pour voir avec quelles modalités la location rapide est associée.")
    try:
        coord, contrib = calcul_acm()
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for nom in coord.index:
            x, y = coord.loc[nom, "Axe 1"], coord.loc[nom, "Axe 2"]
            if nom.startswith("statut"):
                axes[0].scatter(x, y, s=110, marker="D", c="#2ca02c" if nom.endswith("Rapide") else "#d62728")
            else:
                axes[0].scatter(x, y, s=35, c="steelblue")
            axes[0].text(x + 0.02, y + 0.02, nom.replace("__", " = "), fontsize=7)
        axes[0].axhline(0, color="grey", lw=0.5); axes[0].axvline(0, color="grey", lw=0.5)
        axes[0].set_xlabel("Axe 1"); axes[0].set_ylabel("Axe 2"); axes[0].set_title("Carte des modalités")
        c1 = contrib.sort_values()
        c1.index = [i.replace("__", " = ") for i in c1.index]
        axes[1].barh(c1.index, c1.values, color="steelblue")
        axes[1].set_xlabel("Contribution à l'axe 1 (%)"); axes[1].set_title("Modalités qui structurent l'axe 1")
        plt.tight_layout(); st.pyplot(fig)
    except ImportError:
        st.warning("La bibliothèque prince n'est pas installée. Lance : pip install prince")

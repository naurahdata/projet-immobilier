"""
POINT 4 — CARTOGRAPHIE, ACP ET ACM
Prérequis : exécuter 01_audit_nettoyage.py.
Commande : python 03_cartographie_acp_acm.py

Le script crée une carte HTML (Folium) et les sorties ACP/ACM.
Dans l'application Streamlit finale, la carte pourra être reprise avec st.map().
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.linalg import svd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "immobilier_nettoye.csv"
OUT = ROOT / "outputs" / "point4"
OUT.mkdir(parents=True, exist_ok=True)

NUMERIC_ACP = [
    "latitude", "longitude", "surface_m2", "nb_pieces",
    "distance_centre_km", "loyer_mensuel_kfcfa", "loyer_m2_kfcfa"
]
CATEGORICAL_ACM = [
    "ville", "type_bien", "etat_bien", "groupe_ou_forage",
    "acces_route_bitumee"
]

def cartography(df):
    # Vérification de la présence des colonnes géographiques
    needed = {"latitude", "longitude"}

    if not needed.issubset(df.columns):
        print("Carte ignorée : latitude/longitude absentes.")
        return

    # Extraction des coordonnées
    geo = df.dropna(subset=["latitude", "longitude"]).copy()

    # Conversion des coordonnées en valeurs numériques
    geo["latitude"] = pd.to_numeric(
        geo["latitude"], errors="coerce"
    )

    geo["longitude"] = pd.to_numeric(
        geo["longitude"], errors="coerce"
    )

    # Suppression des coordonnées manquantes ou non numériques
    geo = geo.dropna(subset=["latitude", "longitude"])

    # Vérification des limites géographiques
    geo = geo[
        geo["latitude"].between(-90, 90) &
        geo["longitude"].between(-180, 180)
    ]

    # Export des données cartographiques
    geo.to_csv(
        OUT / "donnees_carte.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Vérification avant la création de la carte
    if geo.empty:
        print("Aucune coordonnée géographique valide.")
        print("Carte non créée.")
        return

    try:
        import folium

        # Calcul du centre de la carte
        center = [
            geo["latitude"].mean(),
            geo["longitude"].mean()
        ]

        # Création de la carte
        m = folium.Map(
        location=center,
        zoom_start=11,
        tiles=None
    )

        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri",
            name="Esri World Street Map"
        ).add_to(m)
        # Ajout des logements sur la carte
        for _, row in geo.sample(n=min(5000, len(geo)), random_state=42).iterrows():
            label = (
                f"Bien : {row.get('id_bien', 'non renseigné')}<br>"
                f"Ville : {row.get('ville', 'non renseignée')}<br>"
                f"Type : {row.get('type_bien', 'non renseigné')}<br>"
                f"Location rapide : {row.get('location_rapide', 'non renseignée')}"
            )

            folium.CircleMarker(
                location=[
                    row["latitude"],
                    row["longitude"]
                ],
                radius=4,
                popup=label,
                fill=True
            ).add_to(m)

        # Enregistrement de la carte
        m.save(OUT / "carte_logements.html")

        print(
            "Carte Folium créée :",
            OUT / "carte_logements.html"
        )

    except ImportError:
        print("Folium absent. Installez-le avec : uv add folium")
        print("Le fichier donnees_carte.csv reste disponible.")
    
def run_pca(df):
    cols = [c for c in NUMERIC_ACP if c in df.columns]
    if len(cols) < 2:
        print("ACP ignorée : moins de deux variables quantitatives disponibles.")
        return
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA()
    scores = pca.fit_transform(X_scaled)
    n = min(2, scores.shape[1])
    pd.DataFrame(scores[:, :n], columns=[f"Dim{i+1}" for i in range(n)]).to_csv(
        OUT / "coordonnees_individus_acp.csv", index=False, encoding="utf-8-sig"
    )
    variance = pd.DataFrame({
        "dimension": np.arange(1, len(pca.explained_variance_ratio_) + 1),
        "variance_expliquee": pca.explained_variance_ratio_,
        "variance_cumulee": np.cumsum(pca.explained_variance_ratio_)
    })
    variance.to_csv(OUT / "variance_acp.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pca.components_.T, index=cols,
                 columns=[f"PC{i+1}" for i in range(len(cols))]).to_csv(
        OUT / "coordonnees_variables_acp.csv", encoding="utf-8-sig"
    )

    plt.figure(figsize=(7, 5))
    plt.plot(variance["dimension"], variance["variance_cumulee"], marker="o")
    plt.xlabel("Nombre de composantes")
    plt.ylabel("Variance cumulée expliquée")
    plt.title("ACP — variance cumulée")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT / "eboulis_acp.png", dpi=160)
    plt.close()

    if n >= 2:
        plt.figure(figsize=(7, 5))
        plt.scatter(scores[:, 0], scores[:, 1], alpha=0.55)
        plt.xlabel("Composante principale 1")
        plt.ylabel("Composante principale 2")
        plt.title("Projection des logements — ACP")
        plt.tight_layout()
        plt.savefig(OUT / "individus_acp.png", dpi=160)
        plt.close()
    print("ACP terminée. Variance des premières composantes :",
          pca.explained_variance_ratio_[:min(5, len(cols))].round(4))

def run_mca(df):
    cols = [c for c in CATEGORICAL_ACM if c in df.columns]
    if len(cols) < 2:
        print("ACM ignorée : moins de deux variables qualitatives disponibles.")
        return
    cat = df[cols].astype("string").fillna("Non_renseigne")
    # Tableau disjonctif complet
    Z = pd.get_dummies(cat, dtype=float)
    # Analyse des correspondances sur le tableau disjonctif (MCA)
    N = Z.to_numpy(dtype=float)
    grand_total = N.sum()
    P = N / grand_total
    row_mass = P.sum(axis=1)
    col_mass = P.sum(axis=0)
    expected = np.outer(row_mass, col_mass)
    denom = np.sqrt(np.outer(row_mass, col_mass))
    S = np.divide(P - expected, denom, out=np.zeros_like(P), where=denom > 0)
    U, singular, VT = svd(S, full_matrices=False)
    eigen = singular ** 2
    dims = min(2, len(singular))
    row_coords = np.divide(
        U[:, :dims] * singular[:dims],
        np.sqrt(row_mass[:, None]),
        out=np.zeros((N.shape[0], dims)),
        where=np.sqrt(row_mass[:, None]) > 0
    )
    col_coords = np.divide(
        VT[:dims, :].T * singular[:dims],
        np.sqrt(col_mass[:, None]),
        out=np.zeros((N.shape[1], dims)),
        where=np.sqrt(col_mass[:, None]) > 0
    )
    pd.DataFrame(row_coords, columns=[f"Dim{i+1}" for i in range(dims)]).to_csv(
        OUT / "coordonnees_individus_acm.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(col_coords, index=Z.columns,
                 columns=[f"Dim{i+1}" for i in range(dims)]).to_csv(
        OUT / "coordonnees_modalites_acm.csv", encoding="utf-8-sig"
    )
    pd.DataFrame({
        "dimension": np.arange(1, len(eigen) + 1),
        "valeur_propre": eigen,
        "inertie_relative_pct": eigen / eigen.sum() * 100,
        "inertie_cumulee_pct": np.cumsum(eigen) / eigen.sum() * 100
    }).to_csv(OUT / "inertie_acm.csv", index=False, encoding="utf-8-sig")

    if dims >= 2:
        plt.figure(figsize=(8, 6))
        plt.scatter(col_coords[:, 0], col_coords[:, 1], alpha=0.8)
        for i, label in enumerate(Z.columns):
            plt.annotate(str(label), (col_coords[i, 0], col_coords[i, 1]), fontsize=7)
        plt.axhline(0, linewidth=0.7)
        plt.axvline(0, linewidth=0.7)
        plt.xlabel("Dimension 1")
        plt.ylabel("Dimension 2")
        plt.title("ACM — projection des modalités")
        plt.tight_layout()
        plt.savefig(OUT / "modalites_acm.png", dpi=160)
        plt.close()
    print("ACM terminée. Les coordonnées et inerties sont enregistrées.")

def main():
    if not DATA.exists():
        raise FileNotFoundError("Lancez d'abord 01_audit_nettoyage.py.")
    df = pd.read_csv(DATA)
    print("\n--- VERIFICATION DES DONNEES ---")
    print("Fichier utilisé :", DATA)
    print("Dimensions :", df.shape)
    print("Colonnes :", df.columns.tolist())
    print("Aperçu des données :")
    print(df.head())
    cartography(df)
    run_pca(df)
    run_mca(df)
    print(f"\nToutes les sorties du point 4 sont dans : {OUT}")

if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

st.set_page_config(page_title="Airbnb Price Predictor", page_icon="🏠", layout="wide")

@st.cache_data
def load_data():
    return pd.read_parquet("airbnb_clean.parquet")

@st.cache_resource
def load_model(df_ml):
    features_num = [
        "accommodates", "bedrooms", "beds", "bathrooms",
        "distance_centre_km", "nb_equipements",
        "host_is_superhost", "host_listings_count",
        "minimum_nights", "availability_365",
        "number_of_reviews", "reviews_per_month",
        "review_scores_rating", "review_scores_cleanliness", "review_scores_location",
        "instant_bookable"
    ]
    features_cat = ["ville", "room_type"]

    X = df_ml[features_num + features_cat]
    y = np.log1p(df_ml["price"])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), features_num),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), features_cat)
        ]
    )

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=8, random_state=42, n_jobs=-1))
    ])
    pipe.fit(X, y)
    return pipe

df = load_data()
model = load_model(df)

st.title("🏠 Prédicteur de Prix Airbnb (IA - XGBoost)")
st.markdown("Estimation intelligente du prix par nuit pour **Bordeaux, Lyon, Paris et Pays Basque**.")

# Sidebar : paramètres du logement
st.sidebar.header("Paramètres du logement")
ville = st.sidebar.selectbox("Ville", sorted(df["ville"].unique()))
room_type = st.sidebar.selectbox("Type de logement", sorted(df["room_type"].unique()))
accommodates = st.sidebar.slider("Nombre de voyageurs", 1, 16, 4)
bedrooms = st.sidebar.slider("Chambres", 0, 10, 2)
beds = st.sidebar.slider("Lits", 1, 16, 2)
bathrooms = st.sidebar.slider("Salles de bain", 1.0, 5.0, 1.0, step=0.5)
distance_centre_km = st.sidebar.slider("Distance au centre-ville (km)", 0.1, 20.0, 2.5, step=0.1)
nb_equipements = st.sidebar.slider("Nombre d'équipements", 1, 80, 25)
host_is_superhost = 1 if st.sidebar.checkbox("Hôte Superhost") else 0
instant_bookable = 1 if st.sidebar.checkbox("Réservation instantanée") else 0
review_scores_rating = st.sidebar.slider("Note globale (/5)", 1.0, 5.0, 4.7, step=0.1)

if st.sidebar.button("Estimer le prix 🚀", type="primary"):
    input_data = pd.DataFrame([{
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "beds": beds,
        "bathrooms": bathrooms,
        "distance_centre_km": distance_centre_km,
        "nb_equipements": nb_equipements,
        "host_is_superhost": host_is_superhost,
        "host_listings_count": 1,
        "minimum_nights": 2,
        "availability_365": 180,
        "number_of_reviews": 20,
        "reviews_per_month": 1.0,
        "review_scores_rating": review_scores_rating,
        "review_scores_cleanliness": review_scores_rating,
        "review_scores_location": review_scores_rating,
        "instant_bookable": instant_bookable,
        "ville": ville,
        "room_type": room_type
    }])
    
    pred_log = model.predict(input_data)[0]
    pred_price = np.expm1(pred_log)
    st.success(f"### 💰 Prix estimé : **{pred_price:.2f} € / nuit**")

# Graphiques interactifs
st.subheader("Analyse comparative des marchés")
col1, col2 = st.columns(2)
with col1:
    fig_box = px.box(df, x="ville", y="price", color="ville", title="Distribution des prix par ville (€)")
    st.plotly_chart(fig_box, use_container_width=True)
with col2:
    avg_price = df.groupby(["ville", "room_type"])["price"].median().reset_index()
    fig_bar = px.bar(avg_price, x="ville", y="price", color="room_type", barmode="group", title="Prix médian par ville et type de logement (€)")
    st.plotly_chart(fig_bar, use_container_width=True)

# --- CARTE INTERACTIVE ---
st.subheader("🗺️ Carte interactive des logements par prix")

df_map = df[df["ville"] == ville].copy()

# Limitation à 3000 points pour garder l'app rapide
if len(df_map) > 3000:
    df_map = df_map.sample(3000, random_state=42)

fig_map = px.scatter_map(
    df_map,
    lat="latitude",
    lon="longitude",
    color="price",
    size="accommodates",
    color_continuous_scale="Turbo",
    range_color=[df_map["price"].quantile(0.05), df_map["price"].quantile(0.95)],
    hover_data=["room_type", "bedrooms", "review_scores_rating", "price"],
    center={"lat": df_map["latitude"].mean(), "lon": df_map["longitude"].mean()},
    zoom=11,
    height=550,
    map_style="carto-positron",
    title=f"Répartition géographique et prix Airbnb — {ville}"
)
st.plotly_chart(fig_map, use_container_width=True)

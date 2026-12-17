import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# --- CONFIGURATION PAGE ---
st.set_page_config(
    page_title="Airbnb Price Predictor AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (DESIGN SAAS PRO) ---
st.markdown("""
<style>
    /* Background & Typography */
    .main {
        background-color: #F7F7F9;
    }
    /* Title styling */
    .hero-box {
        background: linear-gradient(135deg, #FF385C 0%, #E00B41 100%);
        padding: 25px 30px;
        border-radius: 16px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 8px 20px rgba(255, 56, 92, 0.2);
    }
    .hero-box h1 {
        color: white !important;
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
    }
    .hero-box p {
        color: #FFE4E9;
        font-size: 1.05rem;
        margin-top: 8px;
        margin-bottom: 0;
    }
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #EAEAEA;
        padding: 15px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.03);
    }
    /* Result Card */
    .price-card {
        background: #FFFFFF;
        border-left: 6px solid #FF385C;
        padding: 20px 25px;
        border-radius: 12px;
        box-shadow: 0 6px 16px rgba(0,0,0,0.06);
        margin-bottom: 20px;
    }
    .price-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: #FF385C;
        margin: 0;
    }
    .price-sub {
        color: #666666;
        font-size: 0.95rem;
        margin-top: 5px;
    }
    /* Button styling */
    div.stButton > button:first-child {
        background-color: #FF385C;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #E00B41;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# --- CHARGEMENT DES DONNÉES & MODÈLE ---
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

# --- HERO HEADER ---
st.markdown("""
<div class="hero-box">
    <h1>🏠 Airbnb Price Predictor AI</h1>
    <p>Plateforme intelligente d'estimation de prix et d'analyse géospatiale • Propulsée par XGBoost</p>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("## ⚙️ Paramètres du logement")
    ville = st.selectbox("📍 Ville", sorted(df["ville"].unique()))
    room_type = st.selectbox("🛏️ Type de logement", sorted(df["room_type"].unique()))
    
    st.markdown("---")
    st.markdown("### 📐 Capacité & Emplacement")
    accommodates = st.slider("Voyageurs", 1, 16, 4)
    bedrooms = st.slider("Chambres", 0, 10, 2)
    beds = st.slider("Lits", 1, 16, 2)
    bathrooms = st.number_input("Salles de bain", 0.5, 10.0, 1.0, step=0.5)
    distance_centre_km = st.slider("Distance au centre (km)", 0.0, 20.0, 2.5, step=0.1)
    
    st.markdown("---")
    st.markdown("### ✨ Confort & Réputation")
    nb_equipements = st.slider("Nombre d'équipements", 1, 80, 25)
    review_scores_rating = st.slider("Note globale (/5)", 1.0, 5.0, 4.7, step=0.05)
    host_is_superhost = int(st.toggle("⭐ Hôte Superhost", value=True))
    instant_bookable = int(st.toggle("⚡ Réservation instantanée", value=False))
    
    st.markdown("---")
    predict_btn = st.button("Estimer le prix 🚀")

# --- FILTRE VILLE & KPI CARDS ---
df_city = df[df["ville"] == ville].copy()
col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

with col_kpi1:
    st.metric(label=f"Prix médian ({ville})", value=f"{df_city['price'].median():.0f} € / nuit")
with col_kpi2:
    st.metric(label="Annonces analysées", value=f"{len(df_city):,}".replace(",", " "))
with col_kpi3:
    superhost_pct = (df_city["host_is_superhost"].mean() * 100) if "host_is_superhost" in df_city.columns else 0
    st.metric(label="Taux de Superhosts", value=f"{superhost_pct:.1f} %")
with col_kpi4:
    avg_rating = df_city["review_scores_rating"].mean() if "review_scores_rating" in df_city.columns else 0
    st.metric(label="Note moyenne", value=f"{avg_rating:.2f} / 5")

st.markdown("<br>", unsafe_allow_html=True)

# --- TABS (NAVIGATION PRO) ---
tab1, tab2, tab3 = st.tabs(["🎯 Estimation & Carte", "📊 Analyse comparative", "🧠 Modèle IA"])

with tab1:
    # Affichage du résultat de prédiction
    if predict_btn or "last_pred" not in st.session_state:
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
        st.session_state["last_pred"] = pred_price

    pred_price = st.session_state["last_pred"]
    low_p, high_p = pred_price * 0.88, pred_price * 1.12
    city_median = df_city[df_city["room_type"] == room_type]["price"].median()
    diff_pct = ((pred_price - city_median) / city_median) * 100 if city_median > 0 else 0
    position_txt = f"+{diff_pct:.1f}% au-dessus" if diff_pct >= 0 else f"{diff_pct:.1f}% en-dessous"

    st.markdown(f"""
    <div class="price-card">
        <div style="font-size: 0.9rem; font-weight: 600; color: #888; text-transform: uppercase;">Estimation XGBoost • {ville} ({room_type})</div>
        <div class="price-value">{pred_price:.2f} € <span style="font-size: 1.2rem; font-weight: 500; color: #444;">/ nuit</span></div>
        <div class="price-sub">
            Fourchette conseillée : <b>{low_p:.0f} € – {high_p:.0f} €</b> &nbsp;|&nbsp; Positionnement marché : <b>{position_txt} de la médiane ({city_median:.0f} €)</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Carte Interactive
    st.subheader(f"🗺️ Répartition géographique des prix — {ville}")
    df_map = df_city.sample(min(3000, len(df_city)), random_state=42)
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
        height=520,
        map_style="carto-positron"
    )
    fig_map.update_layout(margin={"r":0,"t":10,"l":0,"b":0})
    st.plotly_chart(fig_map, use_container_width=True)

with tab2:
    st.subheader("📊 Comparaison des marchés immobiliers")
    col1, col2 = st.columns(2)
    with col1:
        fig_box = px.box(
            df, x="ville", y="price", color="ville",
            title="Distribution des prix par ville (€)",
            template="plotly_white"
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)
    with col2:
        avg_price = df.groupby(["ville", "room_type"])["price"].median().reset_index()
        fig_bar = px.bar(
            avg_price, x="ville", y="price", color="room_type",
            barmode="group", title="Prix médian par ville et type (€)",
            template="plotly_white"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with tab3:
    st.subheader("🧠 Architecture du Pipeline Machine Learning")
    st.markdown("""
    * **Modèle :** `XGBRegressor` (Gradient Boosting optimisé)
    * **Prétraitement :** `SimpleImputer` (médiane / mode) + `StandardScaler` (numérique) + `OneHotEncoder` (catégoriel)
    * **Cible :** Transformation logarithmique (`np.log1p(price)`) pour réduire l'impact des valeurs extrêmes
    * **Variables clés :** Capacité, localisation (`distance_centre_km`), équipements, réputation hôte et type de logement
    """)

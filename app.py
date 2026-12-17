import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# --- CONFIGURATION PAGE ---
st.set_page_config(
    page_title="Airbnb Price Predictor AI • Pro",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (DESIGN SAAS PRO) ---
st.markdown("""
<style>
    .main { background-color: #F8F9FA; }
    .hero-box {
        background: linear-gradient(135deg, #FF385C 0%, #BD1E59 100%);
        padding: 28px 32px;
        border-radius: 18px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px rgba(255, 56, 92, 0.22);
    }
    .hero-box h1 { color: white !important; margin: 0; font-size: 2.3rem; font-weight: 800; }
    .hero-box p { color: #FFE4E9; font-size: 1.05rem; margin-top: 8px; margin-bottom: 0; }
    .badge {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 12px;
        margin-right: 6px;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #EAECEF;
        padding: 16px 20px;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.03);
    }
    .price-card {
        background: #FFFFFF;
        border-left: 7px solid #FF385C;
        padding: 22px 26px;
        border-radius: 14px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.06);
        margin-bottom: 20px;
    }
    .price-value { font-size: 2.7rem; font-weight: 800; color: #FF385C; margin: 0; }
    .price-sub { color: #555; font-size: 0.96rem; margin-top: 6px; }
    .tip-card {
        background: #FFFFFF;
        border: 1px solid #E8F5E9;
        border-left: 5px solid #00A699;
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    }
    .tip-gain { color: #00A699; font-weight: 800; font-size: 1.15rem; }
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #FF385C 0%, #E00B41 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
        font-weight: 700;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# --- CHARGEMENT DES DONNÉES & MODÈLE ---
@st.cache_data
def load_data():
    return pd.read_parquet("airbnb_clean.parquet")

FEATURES_NUM = [
    "accommodates", "bedrooms", "beds", "bathrooms",
    "distance_centre_km", "nb_equipements",
    "host_is_superhost", "host_listings_count",
    "minimum_nights", "availability_365",
    "number_of_reviews", "reviews_per_month",
    "review_scores_rating", "review_scores_cleanliness", "review_scores_location",
    "instant_bookable"
]
FEATURES_CAT = ["ville", "room_type"]

@st.cache_resource
def load_model(df_ml):
    X = df_ml[FEATURES_NUM + FEATURES_CAT]
    y = np.log1p(df_ml["price"])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), FEATURES_NUM),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), FEATURES_CAT)
        ]
    )

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=8, random_state=42, n_jobs=-1))
    ])
    pipe.fit(X, y)
    return pipe

def predict_one(pipe, data_dict):
    return float(np.expm1(pipe.predict(pd.DataFrame([data_dict]))[0]))

df = load_data()
model = load_model(df)

# --- HERO HEADER ---
st.markdown("""
<div class="hero-box">
    <h1>🏠 Airbnb Price Predictor AI</h1>
    <p>Plateforme intelligente de tarification dynamique, d'analyse géospatiale et d'aide à la décision pour hôtes</p>
    <span class="badge">⚡ XGBoost Engine</span>
    <span class="badge">🗺️ Cartographie Live</span>
    <span class="badge">💡 Simulateur What-If</span>
    <span class="badge">🇫🇷 4 Marchés Français</span>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("## ⚙️ Configuration du bien")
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
    host_is_superhost = int(st.toggle("⭐ Hôte Superhost", value=False))
    instant_bookable = int(st.toggle("⚡ Réservation instantanée", value=False))

    st.markdown("---")
    predict_btn = st.button("Actualiser l'estimation 🚀")

# --- DONNÉES DE BASE POUR PRÉDICTION ---
base_input = {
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
}

pred_price = predict_one(model, base_input)
df_city = df[df["ville"] == ville].copy()

# --- KPI CARDS ---
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Prix médian ({ville})", f"{df_city['price'].median():.0f} € / nuit")
c2.metric("Annonces analysées", f"{len(df_city):,}".replace(",", " "))
superhost_pct = (df_city["host_is_superhost"].mean() * 100) if "host_is_superhost" in df_city.columns else 0
c3.metric("Taux de Superhosts", f"{superhost_pct:.1f} %")
avg_rating = df_city["review_scores_rating"].mean() if "review_scores_rating" in df_city.columns else 0
c4.metric("Note moyenne", f"{avg_rating:.2f} / 5")

st.markdown("<br>", unsafe_allow_html=True)

# --- NAVIGATION PAR ONGLETS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Estimation & Carte",
    "💡 Conseils & Rentabilité",
    "📊 Analyse de marché",
    "🧠 Modèle IA"
])

# === TAB 1 : ESTIMATION, CARTE & BENCHMARK ===
with tab1:
    low_p, high_p = pred_price * 0.88, pred_price * 1.12
    city_type_df = df_city[df_city["room_type"] == room_type]
    city_median = city_type_df["price"].median() if len(city_type_df) > 0 else df_city["price"].median()
    diff_pct = ((pred_price - city_median) / city_median) * 100 if city_median > 0 else 0
    pos_txt = f"+{diff_pct:.1f}% au-dessus" if diff_pct >= 0 else f"{diff_pct:.1f}% en-dessous"

    col_res, col_dl = st.columns([4, 1])
    with col_res:
        st.markdown(f"""
        <div class="price-card">
            <div style="font-size: 0.88rem; font-weight: 700; color: #888; text-transform: uppercase;">
                Estimation XGBoost • {ville} ({room_type})
            </div>
            <div class="price-value">{pred_price:.2f} € <span style="font-size: 1.2rem; font-weight: 500; color: #444;">/ nuit</span></div>
            <div class="price-sub">
                Fourchette conseillée : <b>{low_p:.0f} € – {high_p:.0f} €</b> &nbsp;|&nbsp;
                Positionnement marché : <b>{pos_txt} de la médiane ({city_median:.0f} €)</b>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_dl:
        report_df = pd.DataFrame([{**base_input, "prix_estime_eur": round(pred_price, 2), "fourchette_basse": round(low_p, 2), "fourchette_haute": round(high_p, 2)}])
        st.download_button(
            "📥 Export CSV",
            report_df.to_csv(index=False).encode("utf-8"),
            file_name=f"estimation_airbnb_{ville}.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.subheader(f"🗺️ Carte interactive des prix — {ville}")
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
        height=500,
        map_style="carto-positron"
    )
    fig_map.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0})
    st.plotly_chart(fig_map, use_container_width=True)

    st.subheader("🔎 Logements similaires sur le marché (Benchmark réel)")
    sim_df = city_type_df.copy()
    if len(sim_df) > 0:
        sim_df["diff_cap"] = (sim_df["accommodates"] - accommodates).abs()
        top_sim = sim_df.sort_values(["diff_cap", "price"]).head(6)[
            ["ville", "room_type", "accommodates", "bedrooms", "distance_centre_km", "review_scores_rating", "price"]
        ].rename(columns={
            "ville": "Ville", "room_type": "Type", "accommodates": "Voyageurs",
            "bedrooms": "Chambres", "distance_centre_km": "Dist. centre (km)",
            "review_scores_rating": "Note (/5)", "price": "Prix réel (€)"
        })
        st.dataframe(top_sim, use_container_width=True, hide_index=True)

# === TAB 2 : RECOMMANDATIONS WHAT-IF & RENTABILITÉ ===
with tab2:
    col_tips, col_rev = st.columns([1.2, 1])

    with col_tips:
        st.subheader("💡 Comment augmenter votre prix ? (Simulation What-If)")
        st.caption("Impact estimé en temps réel par le modèle XGBoost sur votre configuration actuelle.")

        scenarios = []
        if host_is_superhost == 0:
            p = predict_one(model, {**base_input, "host_is_superhost": 1})
            scenarios.append(("⭐ Devenir Superhost", "Améliore la confiance et le taux de conversion.", p - pred_price))
        if instant_bookable == 0:
            p = predict_one(model, {**base_input, "instant_bookable": 1})
            scenarios.append(("⚡ Activer la réservation instantanée", "Augmente la visibilité dans l'algorithme Airbnb.", p - pred_price))
        if nb_equipements < 65:
            new_eq = min(80, nb_equipements + 15)
            p = predict_one(model, {**base_input, "nb_equipements": new_eq})
            scenarios.append((f"🛠️ Ajouter +15 équipements ({nb_equipements} → {new_eq})", "Ex: Climatisation, Wi-Fi fibre, machine à café, espace travail.", p - pred_price))
        if review_scores_rating < 4.9:
            new_note = min(5.0, round(review_scores_rating + 0.25, 2))
            p = predict_one(model, {**base_input, "review_scores_rating": new_note, "review_scores_cleanliness": new_note, "review_scores_location": new_note})
            scenarios.append((f"🏆 Améliorer la note ({review_scores_rating:.2f} → {new_note:.2f}/5)", "Miser sur la propreté et la réactivité avec les voyageurs.", p - pred_price))

        scenarios.sort(key=lambda x: x[2], reverse=True)
        for title, desc, delta in scenarios:
            sign = "+" if delta >= 0 else ""
            monthly_gain = delta * 21  # base 70% occupation
            st.markdown(f"""
            <div class="tip-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-weight:700; font-size:1.02rem; color:#222;">{title}</div>
                        <div style="font-size:0.88rem; color:#666;">{desc}</div>
                    </div>
                    <div style="text-align:right;">
                        <div class="tip-gain">{sign}{delta:.2f} € / nuit</div>
                        <div style="font-size:0.8rem; color:#888;">~{sign}{monthly_gain:.0f} € / mois (à 70%)</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_rev:
        st.subheader("💰 Simulateur de Revenus")
        occ = st.slider("Taux d'occupation estimé (%)", 20, 95, 70, step=5)
        nights_month = 30 * (occ / 100)
        rev_month = pred_price * nights_month
        rev_year = rev_month * 12

        r1, r2 = st.columns(2)
        r1.metric("Revenu mensuel", f"{rev_month:,.0f} €".replace(",", " "))
        r2.metric("Revenu annuel", f"{rev_year:,.0f} €".replace(",", " "))

        proj_df = pd.DataFrame({
            "Scénario": ["Prudent (50%)", f"Cible ({occ}%)", "Optimiste (85%)"],
            "Revenu annuel (€)": [pred_price * 365 * 0.50, rev_year, pred_price * 365 * 0.85]
        })
        fig_proj = px.bar(
            proj_df, x="Scénario", y="Revenu annuel (€)",
            color="Scénario", text_auto=".0f",
            title="Projection annuelle selon l'occupation",
            template="plotly_white",
            color_discrete_sequence=["#94A3B8", "#FF385C", "#00A699"]
        )
        fig_proj.update_layout(showlegend=False)
        st.plotly_chart(fig_proj, use_container_width=True)

# === TAB 3 : ANALYSE DE MARCHÉ ===
with tab3:
    st.subheader("📊 Comparaison des 4 marchés français")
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

# === TAB 4 : MODÈLE IA & FEATURE IMPORTANCE ===
with tab4:
    st.subheader("🧠 Architecture & Importance des Variables (XGBoost)")
    col_m1, col_m2 = st.columns([1, 1.4])
    with col_m1:
        st.markdown("""
        * **Algorithme :** `XGBRegressor` (200 arbres, `learning_rate=0.05`, `max_depth=8`)
        * **Prétraitement :** `SimpleImputer` + `StandardScaler` + `OneHotEncoder`
        * **Cible :** `np.log1p(price)` pour stabiliser la variance sur les biens de luxe
        * **Déploiement :** Entraînement en mémoire via `@st.cache_resource` sur Streamlit Cloud
        """)
    with col_m2:
        try:
            ohe = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
            cat_names = list(ohe.get_feature_names_out(FEATURES_CAT))
            all_names = FEATURES_NUM + cat_names
            importances = model.named_steps["model"].feature_importances_
            imp_df = pd.DataFrame({"Feature": all_names, "Importance": importances}).sort_values("Importance", ascending=False).head(12)
            fig_imp = px.bar(
                imp_df.sort_values("Importance"),
                x="Importance", y="Feature", orientation="h",
                title="Top 12 des variables les plus influentes",
                template="plotly_white",
                color="Importance", color_continuous_scale="Reds"
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception:
            st.info("Graphique d'importance des variables non disponible.")

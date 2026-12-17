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

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="AirStay Analytics • Pricing AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DESIGN SYSTEM CSS (STYLE NEXT.JS / SAAS) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Fond global très propre */
    .stApp {
        background-color: #F4F6F9;
    }

    /* Cacher le header et footer par défaut de Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Sidebar épurée */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5E7EB;
    }

    /* Top Navbar */
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #0F172A;
        padding: 18px 28px;
        border-radius: 16px;
        margin-bottom: 22px;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
    }
    .topbar-title {
        color: #FFFFFF;
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .topbar-title span {
        color: #FF385C;
    }
    .topbar-sub {
        color: #94A3B8;
        font-size: 0.88rem;
        margin-top: 2px;
    }
    .status-pill {
        background: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* KPI Cards modernes */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(15, 23, 42, 0.06);
    }
    .kpi-label {
        color: #64748B;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-val {
        color: #0F172A;
        font-size: 1.75rem;
        font-weight: 800;
        margin-top: 4px;
        letter-spacing: -0.5px;
    }
    .kpi-badge {
        display: inline-block;
        margin-top: 6px;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
        background: #F1F5F9;
        color: #475569;
    }
    .kpi-badge.green { background: #ECFDF5; color: #059669; }
    .kpi-badge.red { background: #FFF1F2; color: #E11D48; }

    /* Hero Estimation Card */
    .est-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #FFF5F7 100%);
        border: 1px solid #FECDD3;
        border-left: 6px solid #FF385C;
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 4px 16px rgba(255, 56, 92, 0.08);
    }
    .est-price {
        font-size: 2.8rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -1px;
        line-height: 1.1;
    }
    .est-price span {
        color: #FF385C;
    }

    /* Section Card wrapper */
    .section-box {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.02);
    }

    /* Tabs en mode "Pills" */
    div[data-baseweb="tab-list"] {
        gap: 8px;
        background: #FFFFFF;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #E5E7EB;
        margin-bottom: 18px;
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        color: #475569 !important;
        border: none !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #0F172A !important;
        color: #FFFFFF !important;
    }

    /* Tip Cards */
    .tip-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-left: 5px solid #00A699;
        padding: 15px 18px;
        border-radius: 12px;
        margin-bottom: 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
</style>
""", unsafe_allow_html=True)

# --- CHARGEMENT & MODÈLE ---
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

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), FEATURES_NUM),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), FEATURES_CAT)
    ])

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=8, random_state=42, n_jobs=-1))
    ])
    pipe.fit(X, y)
    return pipe

def predict_one(pipe, data_dict):
    return float(np.expm1(pipe.predict(pd.DataFrame([data_dict]))[0]))

df = load_data()
model = load_model(df)

# --- SIDEBAR ÉPURÉE ---
with st.sidebar:
    st.markdown("### 🏠 **AirStay** <span style='color:#FF385C;'>AI</span>", unsafe_allow_html=True)
    st.caption("Simulateur de tarification intelligente")
    st.markdown("---")

    ville = st.selectbox("📍 Marché / Ville", sorted(df["ville"].unique()))
    room_type = st.selectbox("🛏️ Type de bien", sorted(df["room_type"].unique()))

    with st.expander("📐 Capacité & Emplacement", expanded=True):
        accommodates = st.slider("Voyageurs", 1, 16, 4)
        bedrooms = st.slider("Chambres", 0, 10, 2)
        beds = st.slider("Lits", 1, 16, 2)
        bathrooms = st.number_input("Salles de bain", 0.5, 10.0, 1.0, step=0.5)
        distance_centre_km = st.slider("Distance centre (km)", 0.0, 20.0, 2.5, step=0.1)

    with st.expander("✨ Confort & Réputation", expanded=True):
        nb_equipements = st.slider("Équipements", 1, 80, 25)
        review_scores_rating = st.slider("Note globale (/5)", 1.0, 5.0, 4.7, step=0.05)
        host_is_superhost = int(st.toggle("⭐ Hôte Superhost", value=False))
        instant_bookable = int(st.toggle("⚡ Réservation instantanée", value=False))

    st.markdown("---")
    st.caption("Données : `airbnb_clean.parquet` • Modèle : **XGBoost**")

# --- CALCULS ---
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
city_type_df = df_city[df_city["room_type"] == room_type]
city_median = city_type_df["price"].median() if len(city_type_df) > 0 else df_city["price"].median()
diff_pct = ((pred_price - city_median) / city_median) * 100 if city_median > 0 else 0

# --- TOP NAVBAR ---
st.markdown(f"""
<div class="topbar">
    <div>
        <div class="topbar-title">AirStay <span>Analytics</span></div>
        <div class="topbar-sub">Intelligence tarifaire & cartographie prédictive • {ville}</div>
    </div>
    <div class="status-pill">● XGBoost Engine Live</div>
</div>
""", unsafe_allow_html=True)

# --- KPI STRIP ---
k1, k2, k3, k4 = st.columns(4)
superhost_pct = (df_city["host_is_superhost"].mean() * 100) if "host_is_superhost" in df_city.columns else 0
avg_rating = df_city["review_scores_rating"].mean() if "review_scores_rating" in df_city.columns else 0
badge_cls = "green" if diff_pct >= 0 else "red"
badge_txt = f"{'+' if diff_pct >= 0 else ''}{diff_pct:.1f}% vs médiane"

with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Prix Estimé (IA)</div>
        <div class="kpi-val">{pred_price:.0f} €</div>
        <div class="kpi-badge {badge_cls}">{badge_txt}</div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Médiane {ville}</div>
        <div class="kpi-val">{city_median:.0f} €</div>
        <div class="kpi-badge">{room_type}</div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Annonces Analysées</div>
        <div class="kpi-val">{len(df_city):,}</div>
        <div class="kpi-badge">Base active</div>
    </div>
    """.replace(",", " "), unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Taux Superhosts</div>
        <div class="kpi-val">{superhost_pct:.1f}%</div>
        <div class="kpi-badge green">Note moy. {avg_rating:.2f}/5</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

# --- NAVIGATION TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Vue d'ensemble & Carte",
    "💡 Optimisation & Revenus",
    "📊 Étude de Marché",
    "🛋️ Home Staging IA",
    "🧠 Modèle IA"
])

# === TAB 1 ===
with tab1:
    low_p, high_p = pred_price * 0.88, pred_price * 1.12
    c_left, c_right = st.columns([3.5, 1])
    with c_left:
        st.markdown(f"""
        <div class="est-card">
            <div style="font-size:0.78rem; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:0.6px;">
                Recommandation tarifaire optimale • {ville}
            </div>
            <div class="est-price"><span>{pred_price:.2f} €</span> <span style="font-size:1.1rem; font-weight:500; color:#64748B;">/ nuit</span></div>
            <div style="color:#475569; font-size:0.92rem; margin-top:6px;">
                Fourchette compétitive : <b>{low_p:.0f} € – {high_p:.0f} €</b> &nbsp;•&nbsp;
                Profil : <b>{accommodates} voyageurs, {bedrooms} ch., {distance_centre_km} km du centre</b>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c_right:
        report_df = pd.DataFrame([{**base_input, "prix_estime_eur": round(pred_price, 2), "fourchette_basse": round(low_p, 2), "fourchette_haute": round(high_p, 2)}])
        st.download_button(
            "📥 Exporter Rapport CSV",
            report_df.to_csv(index=False).encode("utf-8"),
            file_name=f"airstay_{ville}.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.markdown("<div style='font-weight:700; font-size:1.05rem; color:#0F172A; margin-bottom:8px;'>🗺️ Cartographie interactive des prix</div>", unsafe_allow_html=True)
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
        height=480,
        map_style="carto-positron"
    )
    fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-weight:700; font-size:1.05rem; color:#0F172A; margin-bottom:8px;'>🔎 Comparables réels sur le marché</div>", unsafe_allow_html=True)
    if len(city_type_df) > 0:
        sim_df = city_type_df.copy()
        sim_df["diff"] = (sim_df["accommodates"] - accommodates).abs()
        top_sim = sim_df.sort_values(["diff", "price"]).head(6)[
            ["ville", "room_type", "accommodates", "bedrooms", "distance_centre_km", "review_scores_rating", "price"]
        ].rename(columns={
            "ville": "Ville", "room_type": "Type", "accommodates": "Voyageurs",
            "bedrooms": "Chambres", "distance_centre_km": "Dist. (km)",
            "review_scores_rating": "Note", "price": "Prix (€)"
        })
        st.dataframe(top_sim, use_container_width=True, hide_index=True)

# === TAB 2 ===
with tab2:
    col_t, col_r = st.columns([1.2, 1])
    with col_t:
        st.markdown("#### 💡 Leviers pour augmenter votre tarif")
        scenarios = []
        if host_is_superhost == 0:
            p = predict_one(model, {**base_input, "host_is_superhost": 1})
            scenarios.append(("⭐ Passer Superhost", "Badge de confiance & meilleur classement Airbnb", p - pred_price))
        if instant_bookable == 0:
            p = predict_one(model, {**base_input, "instant_bookable": 1})
            scenarios.append(("⚡ Réservation instantanée", "Conversion plus rapide sur mobile", p - pred_price))
        if nb_equipements < 65:
            new_eq = min(80, nb_equipements + 15)
            p = predict_one(model, {**base_input, "nb_equipements": new_eq})
            scenarios.append((f"🛠️ +15 équipements ({nb_equipements}→{new_eq})", "Clim, Wi-Fi fibre, machine à café, bureau", p - pred_price))
        if review_scores_rating < 4.9:
            new_n = min(5.0, round(review_scores_rating + 0.25, 2))
            p = predict_one(model, {**base_input, "review_scores_rating": new_n, "review_scores_cleanliness": new_n, "review_scores_location": new_n})
            scenarios.append((f"🏆 Améliorer la note ({review_scores_rating:.2f}→{new_n:.2f})", "Propreté irréprochable & accueil", p - pred_price))

        scenarios.sort(key=lambda x: x[2], reverse=True)
        for title, desc, delta in scenarios:
            s = "+" if delta >= 0 else ""
            st.markdown(f"""
            <div class="tip-card">
                <div>
                    <div style="font-weight:700; color:#0F172A;">{title}</div>
                    <div style="font-size:0.84rem; color:#64748B;">{desc}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-weight:800; color:#00A699; font-size:1.1rem;">{s}{delta:.2f} € / nuit</div>
                    <div style="font-size:0.78rem; color:#64748B;">~{s}{delta*21:.0f} € / mois</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_r:
        st.markdown("#### 💰 Projection de Revenus")
        occ = st.slider("Taux d'occupation (%)", 20, 95, 70, step=5)
        rev_m = pred_price * 30 * (occ / 100)
        rev_y = rev_m * 12
        r1, r2 = st.columns(2)
        r1.metric("Mensuel brut", f"{rev_m:,.0f} €".replace(",", " "))
        r2.metric("Annuel brut", f"{rev_y:,.0f} €".replace(",", " "))

        proj_df = pd.DataFrame({
            "Scénario": ["Prudent (50%)", f"Cible ({occ}%)", "Optimiste (85%)"],
            "Revenu (€)": [pred_price * 365 * 0.50, rev_y, pred_price * 365 * 0.85]
        })
        fig_p = px.bar(
            proj_df, x="Scénario", y="Revenu (€)", color="Scénario",
            text_auto=".0f", color_discrete_sequence=["#94A3B8", "#FF385C", "#00A699"]
        )
        fig_p.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300)
        st.plotly_chart(fig_p, use_container_width=True)

# === TAB 3 ===
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        fig_box = px.box(
            df, x="ville", y="price", color="ville",
            title="Distribution des prix par ville (€)",
            color_discrete_sequence=["#FF385C", "#0F172A", "#00A699", "#64748B"]
        )
        fig_box.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_box, use_container_width=True)
    with c2:
        avg_p = df.groupby(["ville", "room_type"])["price"].median().reset_index()
        fig_bar = px.bar(
            avg_p, x="ville", y="price", color="room_type", barmode="group",
            title="Prix médian par ville et type (€)",
            color_discrete_sequence=["#0F172A", "#FF385C", "#00A699", "#94A3B8"]
        )
        fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bar, use_container_width=True)

# === TAB 4 : HOME STAGING IA ===
with tab4:
    st.markdown("### 🛋️ Aménagement Virtuel & Impact Tarifaire (Home Staging IA)")
    st.caption("Importez la photo d'une pièce vide, choisissez un style et estimez la plus-value sur votre loyer.")

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        style_ia = st.selectbox("Style d'aménagement", ["Scandinave Moderne", "Contemporain Luxe", "Minimaliste", "Bohème Chic", "Industriel"])
    with col_cfg2:
        piece_ia = st.selectbox("Type de pièce", ["Salon principal", "Chambre", "Cuisine", "Salle à manger", "Bureau"])
    with col_cfg3:
        gamme_ia = st.selectbox("Qualité du mobilier", ["Standard", "Confort +", "Haut de gamme"])

    uploaded_file = st.file_uploader("📤 Uploader une photo de la pièce vide (JPG / PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        col_av, col_ap = st.columns(2)
        with col_av:
            st.markdown("**Avant : Espace vide**")
            st.image(uploaded_file, use_container_width=True)

        if st.button("Meubler via IA ✨", use_container_width=True):
            # Calcul d'impact XGBoost (simulation +équipements / meilleure note)
            bonus_eq = {"Standard": 8, "Confort +": 15, "Haut de gamme": 22}[gamme_ia]
            new_eq = min(80, nb_equipements + bonus_eq)
            new_note = min(5.0, round(review_scores_rating + 0.15, 2))
            staged_price = predict_one(model, {
                **base_input,
                "nb_equipements": new_eq,
                "review_scores_rating": new_note,
                "review_scores_cleanliness": new_note
            })
            gain_nuit = max(0.0, staged_price - pred_price)
            gain_an = gain_nuit * 365 * 0.70  # base 70% occupation

            with col_ap:
                st.markdown(f"**Après : Meublé Style {style_ia}**")
                if "GEMINI_API_KEY" in st.secrets:
                    try:
                        import requests, base64, io
                        from PIL import Image
                        with st.spinner("Génération de l'aménagement par Gemini IA..."):
                            # Convertir la photo uploadée en base64
                            img_bytes = uploaded_file.getvalue()
                            img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                            mime_type = uploaded_file.type or "image/jpeg"

                            prompt = (
                                f"Edit this exact room photo to perform virtual home staging. "
                                f"Keep the EXACT same walls, windows, floor, ceiling, lighting and perspective. "
                                f"Only add realistic, modern {style_ia.lower()} furniture for a {piece_ia.lower()} "
                                f"({gamme_ia.lower()} quality), rugs, plants and subtle decor. "
                                f"Do NOT change the architecture of the room."
                            )

                            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-exp-image-generation:generateContent?key={st.secrets['GEMINI_API_KEY']}"
                            payload = {
                                "contents": [{
                                    "parts": [
                                        {"text": prompt},
                                        {"inline_data": {"mime_type": mime_type, "data": img_b64}}
                                    ]
                                }],
                                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]}
                            }

                            res = requests.post(url, json=payload, timeout=60)
                            if res.status_code == 200:
                                data = res.json()
                                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                                img_found = False
                                for part in parts:
                                    if "inlineData" in part:
                                        out_b64 = part["inlineData"]["data"]
                                        out_img = Image.open(io.BytesIO(base64.b64decode(out_b64)))
                                        st.image(out_img, use_container_width=True)
                                        img_found = True
                                        break
                                if not img_found:
                                    st.warning("Gemini n'a pas renvoyé d'image. Réessaie avec un autre prompt.")
                            else:
                                st.error(f"Erreur Gemini ({res.status_code}) : {res.text[:250]}")
                    except Exception as e:
                        st.error(f"Erreur : {e}")
                else:
                    st.warning("Ajoute `GEMINI_API_KEY` dans les Secrets Streamlit Cloud.")

            # Carte d'impact tarifaire
            pct_gain = (gain_nuit / pred_price * 100) if pred_price > 0 else 0
            st.markdown(f"""
            <div class="est-card" style="margin-top: 16px; border-left-color: #00A699;">
                <div style="font-size:1.1rem; font-weight:800; color:#0F172A;">
                    Impact estimé : <span style="color:#FF385C;">+{gain_nuit:.2f} € / nuit</span>
                    • Revenu annuel potentiel : <span style="color:#00A699;">+{gain_an:,.0f} € / an</span>
                </div>
                <div style="font-size:0.9rem; color:#475569; margin-top:4px;">
                    Prix estimé meublé : <b>{staged_price:.2f} € / nuit</b> (vs {pred_price:.2f} € vide, +{pct_gain:.1f}%) • <b>+{bonus_eq} équipements détectés</b>
                </div>
            </div>
            """.replace(",", " "), unsafe_allow_html=True)
# === TAB 5 ===
with tab4:
    col_m1, col_m2 = st.columns([1, 1.5])
    with col_m1:
        st.markdown("#### Pipeline Machine Learning")
        st.markdown("""
        * **Modèle :** `XGBRegressor` (200 arbres, `lr=0.05`, `max_depth=8`)
        * **Prétraitement :** `SimpleImputer` + `StandardScaler` + `OneHotEncoder`
        * **Cible :** `np.log1p(price)` (réduction de l'asymétrie des prix)
        * **Architecture :** Entraînement en cache mémoire via `@st.cache_resource`
        """)
    with col_m2:
        try:
            ohe = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
            all_names = FEATURES_NUM + list(ohe.get_feature_names_out(FEATURES_CAT))
            imp_df = pd.DataFrame({
                "Feature": all_names,
                "Importance": model.named_steps["model"].feature_importances_
            }).sort_values("Importance", ascending=False).head(12)
            fig_imp = px.bar(
                imp_df.sort_values("Importance"), x="Importance", y="Feature",
                orientation="h", title="Top 12 des variables influentes",
                color="Importance", color_continuous_scale=["#FECDD3", "#FF385C", "#0F172A"]
            )
            fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception:
            st.info("Graphique d'importance indisponible.")

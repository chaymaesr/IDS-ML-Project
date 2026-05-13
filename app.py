import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

BASE = r"C:\Users\hp\OneDrive\projet securite res"

st.set_page_config(
    page_title="NIDS Intelligent",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_models():
    xgb    = joblib.load(f"{BASE}\\notebooks\\xgboost_ids.pkl")
    iso    = joblib.load(f"{BASE}\\models\\isolation_forest_ids.pkl")
    scaler = joblib.load(f"{BASE}\\models\\scaler.pkl")
    return xgb, iso, scaler

xgb_model, iso_model, scaler = load_models()

CLASSES = ['BENIGN', 'DoS GoldenEye', 'DoS Hulk',
           'DoS Slowhttptest', 'DoS Slowloris', 'Heartbleed']

st.sidebar.title("🛡️ NIDS + ML")
st.sidebar.markdown("**Système de Détection d'Intrusions**")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigation", [
    "🏠 Accueil",
    "📊 Analyse de Fichier",
    "🔍 Détection Anomalies",
    "📈 Drift Monitoring"
])

# ── Page Accueil ────────────────────────────────
if page == "🏠 Accueil":
    st.title("🛡️ Système de Détection d'Intrusions Réseau")
    st.markdown("### Basé sur le Machine Learning")
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Modèle Principal", "XGBoost")
    col2.metric("Accuracy",         "100%")
    col3.metric("F1-Score",         "1.00")
    col4.metric("Classes",          "6 types")
    st.markdown("---")
    st.markdown("""
    **Fonctionnalités du système :**
    - 📊 Analyse de fichiers CSV de trafic réseau
    - 🔍 Détection d'anomalies inconnues (Zero-Day)
    - 📈 Surveillance du Concept Drift
    """)

# ── Page Analyse ────────────────────────────────
elif page == "📊 Analyse de Fichier":
    st.title("📊 Analyse de Trafic Réseau")
    uploaded_file = st.file_uploader(
        "Charger un fichier CSV", type=['csv']
    )
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        st.success(f"✅ {len(df)} flux réseau chargés")

        if ' Label' in df.columns:
            X = df.drop(columns=[' Label'])
        else:
            X = df.select_dtypes(include=np.number)

        X_scaled = scaler.transform(X)
        preds    = xgb_model.predict(X_scaled)
        labels   = [CLASSES[p] for p in preds]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Distribution des prédictions")
            counts = pd.Series(labels).value_counts()
            fig    = px.pie(values=counts.values,
                           names=counts.index)
            st.plotly_chart(fig)
        with col2:
            st.subheader("Statistiques")
            n_attacks = sum(1 for l in labels if l != 'BENIGN')
            n_normal  = sum(1 for l in labels if l == 'BENIGN')
            st.metric("Flux Normaux",  n_normal)
            st.metric("Flux Attaques", n_attacks)

# ── Page Anomalies ──────────────────────────────
elif page == "🔍 Détection Anomalies":
    st.title("🔍 Détection d'Anomalies Zero-Day")
    uploaded_file = st.file_uploader(
        "Charger un fichier CSV", type=['csv']
    )
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

        if ' Label' in df.columns:
            X = df.drop(columns=[' Label'])
        else:
            X = df.select_dtypes(include=np.number)

        X_scaled   = scaler.transform(X)
        iso_preds  = iso_model.predict(X_scaled)
        iso_scores = iso_model.decision_function(X_scaled)
        n_anomalies = (iso_preds == -1).sum()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Flux",      len(df))
        col2.metric("Anomalies",       n_anomalies)
        col3.metric("Taux d'Anomalie",
                   f"{n_anomalies/len(df)*100:.2f}%")

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(iso_scores[iso_preds ==  1], bins=50,
                alpha=0.6, label='Normal',   color='green')
        ax.hist(iso_scores[iso_preds == -1], bins=50,
                alpha=0.6, label='Anomalie', color='red')
        ax.axvline(x=0, color='black',
                   linestyle='--', label='Seuil')
        ax.legend()
        ax.set_title("Distribution des Scores d'Anomalie")
        st.pyplot(fig)

# ── Page Drift ──────────────────────────────────
elif page == "📈 Drift Monitoring":
    st.title("📈 Surveillance du Concept Drift")

    X_train = joblib.load(f"{BASE}\\data\\X_train.pkl")
    X_test  = joblib.load(f"{BASE}\\data\\X_test.pkl")

    drift_scores = []
    for i in range(X_train.shape[1]):
        drift = abs(np.mean(X_train[:, i]) -
                    np.mean(X_test[:, i]))
        drift_scores.append(drift)

    drift_df = pd.DataFrame({
        'Feature'     : [f"F{i}" for i in range(len(drift_scores))],
        'Drift_Score' : drift_scores
    }).sort_values('Drift_Score', ascending=False).head(20)

    n_drift = sum(1 for d in drift_scores if d > 0.1)
    pct     = n_drift / len(drift_scores) * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Features Analysées", len(drift_scores))
    col2.metric("Features en Drift",  n_drift)
    col3.metric("Taux de Drift",      f"{pct:.1f}%")

    if pct > 30:
        st.error("🔴 DRIFT CRITIQUE — Réentraînement recommandé")
    elif pct > 15:
        st.warning("🟡 DRIFT MODÉRÉ — Surveillance recommandée")
    else:
        st.success("🟢 Modèle stable — Pas de drift critique")

    fig = px.bar(drift_df, x='Feature', y='Drift_Score',
                 title="Top 20 Features — Score de Drift",
                 color='Drift_Score',
                 color_continuous_scale='RdYlGn_r')
    st.plotly_chart(fig)


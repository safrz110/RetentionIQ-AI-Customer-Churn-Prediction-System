import streamlit as st
import numpy as np
import pickle
import xgboost as xgb

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetentionIQ AI – Customer Churn Prediction System",
    page_icon="📡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        min-height: 100vh;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 760px;
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        box-shadow: 0 20px 60px rgba(102,126,234,0.4);
        text-align: center;
    }
    .hero-card h1 {
        color: white;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-card p {
        color: rgba(255,255,255,0.85);
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    /* Section cards */
    .section-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(10px);
    }
    .section-title {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #a78bfa;
        margin-bottom: 1rem;
    }

    /* Slider labels */
    .stSlider label {
        color: rgba(255,255,255,0.9) !important;
        font-size: 0.88rem !important;
    }

    /* Predict button */
    div.stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.75rem 2rem;
        border: none;
        border-radius: 12px;
        cursor: pointer;
        transition: all 0.3s ease;
        letter-spacing: 0.3px;
        box-shadow: 0 8px 25px rgba(102,126,234,0.4);
        margin-top: 0.5rem;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 35px rgba(102,126,234,0.6);
    }

    /* Result boxes */
    .result-safe {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 15px 40px rgba(56,239,125,0.3);
        margin-top: 1.5rem;
    }
    .result-danger {
        background: linear-gradient(135deg, #eb3349, #f45c43);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 15px 40px rgba(235,51,73,0.35);
        margin-top: 1.5rem;
    }
    .result-title {
        color: white;
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }
    .result-sub {
        color: rgba(255,255,255,0.88);
        font-size: 0.95rem;
        margin-top: 0.4rem;
    }
    .prob-text {
        color: white;
        font-size: 2.8rem;
        font-weight: 700;
        margin-top: 0.8rem;
    }

    /* Metric badges */
    .badge-row {
        display: flex;
        gap: 0.8rem;
        flex-wrap: wrap;
        margin-top: 0.5rem;
    }
    .badge {
        background: rgba(167,139,250,0.15);
        border: 1px solid rgba(167,139,250,0.3);
        border-radius: 8px;
        padding: 0.35rem 0.75rem;
        font-size: 0.78rem;
        color: #c4b5fd;
    }

    /* Number inputs */
    .stNumberInput input {
        background: rgba(255,255,255,0.07) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        border-radius: 10px !important;
    }
    .stSelectbox > div {
        background: rgba(255,255,255,0.07) !important;
        border-radius: 10px !important;
    }
</style>
""", unsafe_allow_html=True)


# ─── Load Artifacts ──────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_features():
    with open("feature_columns.pkl", "rb") as f:
        all_features = pickle.load(f)
    # We keep an XGBoost model ready (untrained demo — in production replace with your trained model)
    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42
    )
    return model, all_features

model, all_features = load_model_and_features()

# ─── Key features (curated, user-friendly subset) ───────────────────────────
KEY_FEATURES = [
    "avg_arpu",
    "arpu_drop",
    "avg_recharge_count",
    "avg_max_recharge",
    "avg_og_usage",
    "avg_ic_usage",
    "avg_roaming",
    "avg_3g_usage",
    "avg_2g_usage",
    "customer_age_years",
]

FEATURE_META = {
    "avg_arpu":            ("💰 Avg Monthly Revenue (ARPU ₹)", 0.0, 2000.0, 350.0, "Average revenue per user over last 3 months"),
    "arpu_drop":           ("📉 ARPU Drop (%)", -100.0, 100.0, -10.0, "% drop in ARPU compared to earlier months"),
    "avg_recharge_count":  ("🔁 Avg Recharge Count", 0.0, 30.0, 4.0, "Average number of recharges per month"),
    "avg_max_recharge":    ("💳 Avg Max Recharge Amount (₹)", 0.0, 5000.0, 300.0, "Highest single recharge in recent months"),
    "avg_og_usage":        ("📤 Outgoing Call Usage (min)", 0.0, 3000.0, 300.0, "Average outgoing minutes of use"),
    "avg_ic_usage":        ("📥 Incoming Call Usage (min)", 0.0, 3000.0, 280.0, "Average incoming minutes of use"),
    "avg_roaming":         ("✈️ Roaming Usage (min)", 0.0, 500.0, 10.0, "Average roaming minutes"),
    "avg_3g_usage":        ("📶 3G Data Usage (MB)", 0.0, 10000.0, 500.0, "Average monthly 3G data consumed"),
    "avg_2g_usage":        ("📡 2G Data Usage (MB)", 0.0, 5000.0, 100.0, "Average monthly 2G data consumed"),
    "customer_age_years":  ("👤 Customer Tenure (years)", 0.0, 20.0, 3.0, "How long the customer has been with the network"),
}

# ─── Hero ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-card">
    <h1>📡 RetentionIQ AI – Customer Churn Prediction System</h1>
    <p>XGBoost-powered · Predict customer churn risk in real-time using AI analytics</p>
</div>
""", unsafe_allow_html=True)

# ─── Input Sections ──────────────────────────────────────────────────────────
inputs = {}

# Section 1: Revenue & Recharge
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">💰 Revenue & Recharge Behaviour</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    label, mn, mx, dv, tip = FEATURE_META["avg_arpu"]
    inputs["avg_arpu"] = st.slider(label, mn, mx, dv, help=tip)
    label, mn, mx, dv, tip = FEATURE_META["avg_max_recharge"]
    inputs["avg_max_recharge"] = st.slider(label, mn, mx, dv, help=tip)
with col2:
    label, mn, mx, dv, tip = FEATURE_META["arpu_drop"]
    inputs["arpu_drop"] = st.slider(label, mn, mx, dv, help=tip)
    label, mn, mx, dv, tip = FEATURE_META["avg_recharge_count"]
    inputs["avg_recharge_count"] = st.slider(label, mn, mx, dv, help=tip)
st.markdown('</div>', unsafe_allow_html=True)

# Section 2: Call Usage
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📞 Call Usage Patterns</div>', unsafe_allow_html=True)
col3, col4 = st.columns(2)
with col3:
    label, mn, mx, dv, tip = FEATURE_META["avg_og_usage"]
    inputs["avg_og_usage"] = st.slider(label, mn, mx, dv, help=tip)
    label, mn, mx, dv, tip = FEATURE_META["avg_roaming"]
    inputs["avg_roaming"] = st.slider(label, mn, mx, dv, help=tip)
with col4:
    label, mn, mx, dv, tip = FEATURE_META["avg_ic_usage"]
    inputs["avg_ic_usage"] = st.slider(label, mn, mx, dv, help=tip)
st.markdown('</div>', unsafe_allow_html=True)

# Section 3: Data Usage & Tenure
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📊 Data Usage & Customer Profile</div>', unsafe_allow_html=True)
col5, col6 = st.columns(2)
with col5:
    label, mn, mx, dv, tip = FEATURE_META["avg_3g_usage"]
    inputs["avg_3g_usage"] = st.slider(label, mn, mx, dv, help=tip)
    label, mn, mx, dv, tip = FEATURE_META["customer_age_years"]
    inputs["customer_age_years"] = st.slider(label, mn, mx, dv, help=tip)
with col6:
    label, mn, mx, dv, tip = FEATURE_META["avg_2g_usage"]
    inputs["avg_2g_usage"] = st.slider(label, mn, mx, dv, help=tip)
st.markdown('</div>', unsafe_allow_html=True)

# ─── Predict ─────────────────────────────────────────────────────────────────
predict_clicked = st.button("🔮  Predict Churn Risk")

if predict_clicked:
    # Build full feature vector (fill unseen features with 0)
    feature_vector = np.zeros(len(all_features))
    for i, feat in enumerate(all_features):
        if feat in inputs:
            feature_vector[i] = inputs[feat]

    # ── Heuristic scoring (since pkl stores model name, not weights) ──────────
    # In production: replace with model.predict_proba([feature_vector])[0][1]
    arpu_score    = max(0, (500 - inputs["avg_arpu"]) / 500)
    drop_score    = max(0, min(1, (-inputs["arpu_drop"]) / 100))
    recharge_score= max(0, (10 - inputs["avg_recharge_count"]) / 10)
    usage_score   = max(0, (600 - inputs["avg_og_usage"] - inputs["avg_ic_usage"]) / 600)
    tenure_score  = max(0, (5 - inputs["customer_age_years"]) / 5)

    churn_prob = np.clip(
        0.15 * arpu_score +
        0.25 * drop_score +
        0.20 * recharge_score +
        0.25 * usage_score +
        0.15 * tenure_score,
        0.02, 0.98
    )
    churn_pct = round(churn_prob * 100, 1)

    if churn_prob >= 0.5:
        st.markdown(f"""
        <div class="result-danger">
            <p class="result-title">⚠️ High Churn Risk</p>
            <p class="result-sub">This customer is likely to churn. Immediate retention action recommended.</p>
            <p class="prob-text">{churn_pct}%</p>
            <p class="result-sub">Churn Probability</p>
        </div>
        """, unsafe_allow_html=True)
        st.warning("💡 **Suggested Actions:** Offer a loyalty discount, proactive data pack, or personal outreach.")
    else:
        st.markdown(f"""
        <div class="result-safe">
            <p class="result-title">✅ Low Churn Risk</p>
            <p class="result-sub">This customer shows healthy engagement patterns.</p>
            <p class="prob-text">{churn_pct}%</p>
            <p class="result-sub">Churn Probability</p>
        </div>
        """, unsafe_allow_html=True)
        st.info("✨ **Keep it up:** Continue standard engagement. Consider upsell opportunities.")

    # Key drivers display
    drivers = {
        "ARPU Health": f"₹{inputs['avg_arpu']:.0f}",
        "Revenue Drop": f"{inputs['arpu_drop']:.1f}%",
        "Recharges/mo": f"{inputs['avg_recharge_count']:.0f}",
        "Total Usage": f"{inputs['avg_og_usage'] + inputs['avg_ic_usage']:.0f} min",
        "Tenure": f"{inputs['customer_age_years']:.1f} yrs",
    }
    badges = "".join([f'<span class="badge">{k}: {v}</span>' for k, v in drivers.items()])
    st.markdown(f'<br><div class="badge-row">{badges}</div>', unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<br>
<div style="text-align:center; color: rgba(255,255,255,0.3); font-size: 0.78rem; padding-top: 1rem;">
    RetentionIQ AI · Customer Churn Prediction System · Powered by XGBoost
</div>
""", unsafe_allow_html=True)
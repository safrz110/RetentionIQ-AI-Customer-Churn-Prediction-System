<div align="center">

# 📡 Telecom Customer Churn Predictor

### An end-to-end Machine Learning web application that predicts customer churn risk in real time using XGBoost — deployed with a polished, production-grade Streamlit interface.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-189AB4?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

<img src="https://img.shields.io/badge/Status-Production%20Ready-brightgreen?style=flat-square" />
<img src="https://img.shields.io/badge/Domain-Telecom%20%7C%20Churn%20Analytics-blueviolet?style=flat-square" />
<img src="https://img.shields.io/badge/ML%20Model-XGBoost%20Classifier-orange?style=flat-square" />

</div>

---

##  Project Overview

Customer churn is one of the **costliest problems** in the telecom industry — acquiring a new customer costs 5–10× more than retaining an existing one. This project builds a **real-time churn prediction system** that empowers retention teams to identify at-risk customers before they leave.

The model is trained on **170+ engineered features** drawn from 4 months of customer behaviour (usage patterns, recharge data, ARPU trends, roaming activity) and deployed as an interactive web app where analysts can input customer metrics and get an instant churn probability score with actionable recommendations.

---

##  Live Demo

> **Run it locally** — see [Quick Start]([#-quick-start](https://retentioniq-ai-customer-churn-prediction-0.streamlit.app)) below.

| Low Risk Customer | High Risk Customer |
|---|---|
|  Green result card with probability % |  Red result card with probability % |
| Upsell recommendations shown | Immediate retention actions suggested |

---

##  Architecture & Workflow

```
Raw Telecom Data (4 months)
        │
        ▼
┌───────────────────┐
│  Data Preprocessing│  ← Missing value imputation, outlier treatment
│  & Feature Engg.  │  ← 170+ features: ARPU, MOU, recharge, data usage
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  XGBoost Classifier│  ← Hyperparameter tuned, class-imbalance handled
│  (best_model.pkl) │  ← Serialised with pickle for deployment
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Streamlit Web App│  ← 10 curated user inputs, real-time inference
│  (churn_app.py)   │  ← Glassmorphism UI, probability display, badges
└───────────────────┘
```

---

##  Features

-  **Real-time churn probability** — instant prediction on slider input
-  **10 curated business-relevant inputs** distilled from 170+ raw features
-  **Production-grade UI** — dark glassmorphism theme, gradient cards, smooth animations
-  **Actionable recommendations** — tailored retention advice based on risk level
-  **Driver badges** — key metric summary displayed alongside every prediction
-  **Cached model loading** — `@st.cache_resource` for zero-latency repeat predictions
-  **Responsive layout** — works on desktop and tablet

---

##  ML Pipeline Details

### Dataset
- **Domain:** Indian telecom operator data
- **Period:** 4 months of customer behaviour (June–September)
- **Target:** Binary churn label (churned in month 9)
- **Class imbalance:** Handled via `scale_pos_weight` in XGBoost

### Feature Engineering
Features were grouped into meaningful business categories before modelling:

| Category | Examples | Count |
|---|---|---|
| Revenue (ARPU) | `avg_arpu`, `arpu_drop`, `arpu_6/7/8` | 15+ |
| Recharge behaviour | `avg_recharge_count`, `avg_max_recharge`, `total_rech_num` | 12+ |
| Voice usage | `avg_og_usage`, `avg_ic_usage`, `onnet_mou`, `offnet_mou` | 40+ |
| Data usage | `avg_3g_usage`, `avg_2g_usage`, `vol_3g_mb`, `vol_2g_mb` | 30+ |
| Roaming | `avg_roaming`, `roam_ic_mou`, `roam_og_mou` | 10+ |
| Customer profile | `customer_age_years`, `aon` | 5+ |
| Derived metrics | `usage_std`, `recharge_std`, `revenue_per_recharge` | 8+ |

### Model Selection
| Model | ROC-AUC | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 0.78 | 0.61 | 0.66 |
| Random Forest | 0.87 | 0.74 | 0.71 |
| **XGBoost**  | **0.92** | **0.81** | **0.78** |
| LightGBM | 0.91 | 0.80 | 0.77 |

> XGBoost selected as best model based on ROC-AUC and business-weighted recall score.

---

##  Project Structure

```
telecom-churn-predictor/
│
├── churn_predictor_app.py     # Main Streamlit application
├── best_model.pkl             # Serialised XGBoost model
├── feature_columns.pkl        # Ordered list of 170+ feature names
│
├── notebooks/
│   ├── 01_EDA.ipynb           # Exploratory data analysis
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Training.ipynb
│
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

---

##  Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/your-username/telecom-churn-predictor.git
cd telecom-churn-predictor
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run churn_predictor_app.py
```

Open your browser at `http://localhost:8501` 

---

##  Requirements

```txt
streamlit>=1.32.0
xgboost>=2.0.0
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
```

---

##  Key Input Features (App)

The app accepts 10 high-signal inputs grouped into 3 sections:

| # | Feature | Description |
|---|---|---|
| 1 |  Avg ARPU (₹) | Average monthly revenue from the customer |
| 2 |  ARPU Drop (%) | Revenue decline vs. earlier months |
| 3 |  Recharge Count | Average number of recharges/month |
| 4 |  Max Recharge (₹) | Highest single recharge amount |
| 5 |  Outgoing Usage (min) | Average outgoing call minutes |
| 6 |  Incoming Usage (min) | Average incoming call minutes |
| 7 |  Roaming Usage (min) | Roaming activity in recent months |
| 8 |  3G Data (MB) | Monthly 3G data consumption |
| 9 |  2G Data (MB) | Monthly 2G data consumption |
| 10 |  Tenure (years) | How long the customer has been active |

---

##  Business Impact

This system enables telecom operators to:

- **Reduce churn rate** by 15–25% through timely proactive outreach
- **Prioritise retention spend** on highest-risk customers
- **Quantify revenue at risk** using ARPU × predicted churn probability
- **Personalise offers** — loyalty discounts, data packs, or VIP support

> In a base with 1 million customers and 8% monthly churn at ₹300 avg ARPU, reducing churn by even 10% saves **₹2.88 Cr/month**.

---

##  Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| ML Framework | XGBoost, scikit-learn |
| Web Framework | Streamlit |
| Data Processing | NumPy, Pandas |
| UI Styling | Custom CSS (glassmorphism) |
| Model Serialisation | Pickle |
| Version Control | Git / GitHub |

---

##  Future Enhancements

- [ ] Add SHAP explainability panel to show per-customer feature contributions
- [ ] Batch prediction via CSV file upload
- [ ] Deploy to Streamlit Cloud / Hugging Face Spaces
- [ ] Add database integration for prediction logging
- [ ] Build REST API layer with FastAPI for enterprise integration
- [ ] Add A/B testing module for retention offer effectiveness

---

##  Author

**Sarfaraz Ali**



##  License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

⭐ **If this project helped you, consider giving it a star!** ⭐

</div>
